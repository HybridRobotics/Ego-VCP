import isaaclab.sim as sim_utils
import isaacsim.core.utils.torch as torch_utils  # type: ignore
import numpy as np
import torch
from isaaclab.assets.articulation import Articulation
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import EventManager, RewardManager, CurriculumManager
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.scene import InteractiveScene
from isaaclab.scene import InteractiveSceneCfg
from ego_vcp.terrains.ray_caster_cfg import RayCasterCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.sim import PhysxCfg, SimulationContext
from isaaclab.terrains.terrain_importer_cfg import TerrainImporterCfg
from isaaclab.utils.buffers import CircularBuffer, DelayBuffer
from rsl_rl.env import VecEnv
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.sensors import CameraCfg, TiledCameraCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.sensors import ContactSensorCfg, patterns

from ego_vcp.envs.base.base_env import BaseEnv
from ego_vcp.envs.base.base_env_config import BaseEnvCfg
from ego_vcp.utils.env_utils.scene import SceneCfg
from typing import TYPE_CHECKING
import cv2 

if TYPE_CHECKING:
    from ego_vcp.envs.base.base_env_config import BaseSceneCfg

class SceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    def __init__(self, config: "BaseSceneCfg", physics_dt, step_dt):
        super().__init__(num_envs=config.num_envs, env_spacing=config.env_spacing)

        self.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type=config.terrain_type,
            terrain_generator=config.terrain_generator,
            max_init_terrain_level=config.max_init_terrain_level,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            visual_material=sim_utils.MdlFileCfg(
                mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
                project_uvw=True,
                texture_scale=(0.25, 0.25),
            ),
            debug_vis=False,
        )

        self.robot: ArticulationCfg = config.robot.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # Hang: add obj to G1 robot
        self.obj: RigidObjectCfg = config.obj.replace(prim_path="{ENV_REGEX_NS}/Obj")

        self.contact_sensor = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, update_period=physics_dt
        )

        self.light = AssetBaseCfg(
            prim_path="/World/light",
            spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
        )
        self.sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=750.0,
                texture_file=(
                    f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr"
                ),
            ),
        )

        if config.height_scanner.enable_height_scan:
            self.height_scanner = RayCasterCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + config.height_scanner.prim_body_name,
                offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
                attach_yaw_only=True,
                pattern_cfg=patterns.GridPatternCfg(
                    resolution=config.height_scanner.resolution, size=config.height_scanner.size
                ),
                debug_vis=config.height_scanner.debug_vis,
                mesh_prim_paths=["/World/ground"],
                update_period=step_dt,
                drift_range=config.height_scanner.drift_range,
                )
        if config.camera.enable_camera:
            scale_w = 64 / 640          # = 0.1
            scale_h = 48 / 480          # = 0.1
            fx = 381.507171630859 * scale_w   # 38.1507171630859
            fy = 381.507171630859 * scale_h   # 38.1507171630859
            cx = 322.69091796875   * scale_w   # 32.269091796875
            cy = 237.290618896484 * scale_h   # 23.7290618896484

            intrinsics_64x48 = [
                fx, 0.0, cx,
                0.0, fy, cy,
                0.0, 0.0, 1.0,
            ]

            self.camera = TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot/torso_link/d435",
                update_period=0.05,
                height=48,
                width=64,
                data_types=["rgb", "distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                    intrinsic_matrix=intrinsics_64x48,
                    width=64,
                    height=48,
                    focal_length=1.93,# 1.93 mm
                    clipping_range=(0.01, 10.0),
                    focus_distance=400.0,        # sasame
                ),
                offset=TiledCameraCfg.OffsetCfg(
                    pos=(0.1, 0, 0.27987),
                    rot=(1, 0.0, 0, 0.0),
                    convention="world",
                ),
            )

            # self.height_scanner = RayCasterCfg(
            #     prim_path="{ENV_REGEX_NS}/Robot/" + config.height_scanner.prim_body_name,
            #     offset=RayCasterCfg.OffsetCfg(pos=(0, 0, 0.5)),
            #     update_period=step_dt,
            #     attach_yaw_only=True,
            #     pattern_cfg=patterns.LidarPatternCfg(
            #         channels=32,
            #         vertical_fov_range=[-24, 10],
            #         horizontal_fov_range=[-180, 180],
            #         horizontal_res=0.4,
            #     ),
            #     mesh_prim_paths=["/World/ground"], 
            #     debug_vis=True,
            #     )

class G1BallEnv(BaseEnv):
    def __init__(self, cfg, headless):
        self.cfg: BaseEnvCfg

        self.cfg = cfg
        self.headless = headless
        self.device = self.cfg.device
        self.physics_dt = self.cfg.sim.dt
        self.step_dt = self.cfg.sim.decimation * self.cfg.sim.dt
        self.num_envs = self.cfg.scene.num_envs
        self.seed(cfg.scene.seed)

        sim_cfg = sim_utils.SimulationCfg(
            device=cfg.device,
            dt=cfg.sim.dt,
            render_interval=cfg.sim.decimation,
            physx=PhysxCfg(gpu_max_rigid_patch_count=cfg.sim.physx.gpu_max_rigid_patch_count),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
        )
        self.sim = SimulationContext(sim_cfg)

        scene_cfg = SceneCfg(config=cfg.scene, physics_dt=self.physics_dt, step_dt=self.step_dt)
        self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()

        self.robot: Articulation = self.scene["robot"]
        self.obj: RigidObject = self.scene["obj"]
        self.contact_sensor: ContactSensor = self.scene.sensors["contact_sensor"]
        if self.cfg.scene.height_scanner.enable_height_scan:
            self.height_scanner: RayCaster = self.scene.sensors["height_scanner"]

        joint_names = self.robot.data.joint_names
        print(f"Robot has {len(joint_names)} joints:")
        for i, n in enumerate(joint_names):
            print(f"{i:02d}: {n}\n")

        # Hang: set action control group
        self.other_control_joint_ids, _ = self.robot.find_joints(self.cfg.scene.other_ctl_joint_names, preserve_order=True)

        # Hang: load locomotion policy
        self.loco_policy = torch.jit.load(self.cfg.loco_policy_path, map_location=self.device)
        self.loco_policy.eval()
        self.num_loco_actions = len(self.other_control_joint_ids)

        command_cfg = UniformVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=self.cfg.commands.resampling_time_range,
            rel_standing_envs=self.cfg.commands.rel_standing_envs,
            rel_heading_envs=self.cfg.commands.rel_heading_envs,
            heading_command=self.cfg.commands.heading_command,
            heading_control_stiffness=self.cfg.commands.heading_control_stiffness,
            debug_vis=self.cfg.commands.debug_vis,
            ranges=self.cfg.commands.ranges,
        )
        # Hang: define uniform velocity command
        self.command_generator = UniformVelocityCommand(cfg=command_cfg, env=self)
        self.reward_manager = RewardManager(self.cfg.reward, self)
        self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)


        self.init_buffers()
        # Hang: init loco observation buffers
        self.init_loco_obs_buffer()

        env_ids = torch.arange(self.num_envs, device=self.device)
        self.event_manager = EventManager(self.cfg.domain_rand.events, self)
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")
        self.reset(env_ids)

        # Hang: manipulation range
        ranges_cfg = self.cfg.wb_commands.ranges
        # Extract ranges in the order: pos_lx, pos_ly, pos_lz, pos_rx, pos_ry, pos_rz, roll, pitch, yaw, height
        ranges = torch.tensor([
            ranges_cfg.pos_lx,    # Index 0: left hand ee position x
            ranges_cfg.pos_ly,    # Index 1: left hand ee position y  
            ranges_cfg.pos_lz,    # Index 2: left hand ee position z
            ranges_cfg.pos_rx,    # Index 3: right hand ee position x
            ranges_cfg.pos_ry,    # Index 4: right hand ee position y
            ranges_cfg.pos_rz,    # Index 5: right hand ee position z
            ranges_cfg.roll,      # Index 6: body roll
            ranges_cfg.pitch,     # Index 7: body pitch
            ranges_cfg.yaw,       # Index 8: body yaw
            ranges_cfg.height,    # Index 9: body height
        ], device=self.device)  # Shape: (10, 2) where columns are [min, max]
        
        # Calculate action scale and bias to map from [-1, 1] to [min, max]
        # For raw action in [-1, 1]: scaled_action = raw_action * scale + bias
        # scale = (max - min) / 2, bias = (max + min) / 2
        self.manip_scale = (ranges[:, 1] - ranges[:, 0]) / 2.0  # (max - min) / 2
        self.manip_bias = (ranges[:, 1] + ranges[:, 0]) / 2.0   # (max + min) / 2

        self.push_dist = torch.rand(self.num_envs, device=self.device) * 0.7 + 0.5

        # Hang: initialize background wall patches for each environment to improve generalization
        if self.cfg.scene.camera.enable_camera:
            self._init_background_wall_patches()

    def _init_background_wall_patches(self):
        """Initialize background wall patches for each environment to simulate indoor scenes."""
        img_height, img_width = 48, 64
        patch_height, patch_width = 15, 20
        max_x = img_width - patch_width
        
        upper_half_height = img_height // 2
        max_y_upper = max(0, upper_half_height - patch_height)
        
        if max_y_upper <= 0:
            self.wall_patch_y = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        else:
            self.wall_patch_y = torch.randint(0, max_y_upper + 1, (self.num_envs,), device=self.device)
        
        self.wall_patch_x = torch.randint(0, max_x + 1, (self.num_envs,), device=self.device)
        
        self.wall_patch_depth = torch.rand(self.num_envs, device=self.device) * 2.5 + 1.5
        
        self.wall_patch_height = patch_height
        self.wall_patch_width = patch_width



    def init_buffers(self):
        super().init_buffers()
        self.curri_upper_action_scale = 0.1
        self.curri_wall_push_scale = self.cfg.scene.curri_wall_push_scale
        # Hang: initialize locomotion policy action buffer
        self.loco_action_buffer = DelayBuffer(
            self.cfg.domain_rand.action_delay.params["max_delay"], self.num_envs, device=self.device
        )
        self.loco_action_buffer.compute(
            torch.zeros(self.num_envs, self.num_loco_actions, dtype=torch.float, device=self.device, requires_grad=False)
        )
        if self.cfg.domain_rand.action_delay.enable:
            time_lags = torch.randint(
                low=self.cfg.domain_rand.action_delay.params["min_delay"],
                high=self.cfg.domain_rand.action_delay.params["max_delay"] + 1,
                size=(self.num_envs,),
                dtype=torch.int,
                device=self.device,
            )
            self.loco_action_buffer.set_time_lag(time_lags, torch.arange(self.num_envs, device=self.device))
        # Hang: episode length of obj
        self.obj_episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.obj_act_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Hang: loco action
        self.loco_actions = torch.zeros(self.num_envs, self.num_loco_actions, device=self.device)

    def init_obs_buffer(self):
        if self.add_noise:
            actor_obs, _, _ = self.compute_current_observations()
            noise_vec = torch.zeros_like(actor_obs[0])
            noise_scales = self.cfg.noise.noise_scales
            noise_vec[:3] = noise_scales.ang_vel * self.obs_scales.ang_vel
            noise_vec[3:6] = noise_scales.projected_gravity * self.obs_scales.projected_gravity
            noise_vec[6:9] = 0
            # joint pos
            noise_vec[9 : 9 + self.robot.num_joints] = noise_scales.joint_pos * self.obs_scales.joint_pos
            # joint vel
            noise_vec[9 + self.robot.num_joints : 9 + self.robot.num_joints * 2] = (noise_scales.joint_vel * self.obs_scales.joint_vel)
            # the rest is action already been set as zero
            self.noise_scale_vec = noise_vec

            if self.cfg.scene.height_scanner.enable_height_scan:
                height_scan = (
                    self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                    - self.height_scanner.data.ray_hits_w[..., 2]
                    - self.cfg.normalization.height_scan_offset
                )
                height_scan_noise_vec = torch.zeros_like(height_scan[0])
                height_scan_noise_vec[:] = noise_scales.height_scan * self.obs_scales.height_scan
                self.height_scan_noise_vec = height_scan_noise_vec
            
            if self.cfg.scene.camera.enable_camera:
                depth_image = self.scene["camera"].data.output["distance_to_image_plane"].reshape(self.num_envs, -1)
                self.depth_image_noise_vec = torch.zeros_like(depth_image[0])

        self.actor_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.actor_obs_history_length, batch_size=self.num_envs, device=self.device
        )
        self.critic_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.critic_obs_history_length, batch_size=self.num_envs, device=self.device
        )

    def init_loco_obs_buffer(self):
        # Hang: init obs buffer for locomotion policy
        if self.add_noise:
            actor_obs, _ = self.compute_loco_current_observations(high_level_actions=None)
            noise_vec = torch.zeros_like(actor_obs[0])
            noise_scales = self.cfg.noise.noise_scales
            noise_vec[:3] = noise_scales.ang_vel * self.obs_scales.ang_vel
            noise_vec[3:6] = noise_scales.projected_gravity * self.obs_scales.projected_gravity
            noise_vec[6:9] = 0 # x,y,yaw
            noise_vec[9:15] = 0 # left_ee_pos_b_x, left_ee_pos_b_y, left_ee_pos_b_z, right_ee_pos_b_x, right_ee_pos_b_y, right_ee_pos_b_z
            noise_vec[15:19] = 0 # body_roll, body_pitch, body_yaw, body_height
            noise_vec[19 : 19 + self.num_actions] = noise_scales.joint_pos * self.obs_scales.joint_pos
            noise_vec[19 + self.num_actions : 19 + self.num_actions * 2] = (
                noise_scales.joint_vel * self.obs_scales.joint_vel
            )
            noise_vec[19 + self.num_actions * 2 : 19 + self.num_actions * 3] = 0.0
            self.loco_noise_scale_vec = noise_vec

        self.loco_actor_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.actor_obs_history_length, batch_size=self.num_envs, device=self.device
        )
        self.loco_critic_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.critic_obs_history_length, batch_size=self.num_envs, device=self.device
        )

    def compute_current_observations(self):
        robot = self.robot
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        ang_vel = robot.data.root_ang_vel_b
        projected_gravity = robot.data.projected_gravity_b
        command = self.command_generator.command
        joint_pos = robot.data.joint_pos - robot.data.default_joint_pos
        joint_vel = robot.data.joint_vel - robot.data.default_joint_vel
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]
        # Hang: When change the observation remember to change the noise_vec in init_obs_buffer !!!
        current_actor_obs = torch.cat(
            [
                ang_vel * self.obs_scales.ang_vel,
                projected_gravity * self.obs_scales.projected_gravity,
                command * self.obs_scales.commands,
                joint_pos * self.obs_scales.joint_pos,
                joint_vel * self.obs_scales.joint_vel,
                action * self.obs_scales.actions,
            ],
            dim=-1,
        )
        if not hasattr(self, "curri_wall_push_scale") or self.curri_wall_push_scale is None:
            self.curri_wall_push_scale = self.cfg.scene.curri_wall_push_scale

        if self.cfg.scene.camera.enable_camera:
            depth_image = self.scene["camera"].data.output["distance_to_image_plane"]
            depth_image = self._process_depth_image(depth_image)

        
        root_lin_vel = robot.data.root_lin_vel_b
        feet_contact = torch.max(torch.norm(net_contact_forces[:, :, self.feet_contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 0.5
        body_contact = torch.max(torch.norm(net_contact_forces[:, :, :], dim=-1), dim=1)[0] > 0.5
        current_critic_obs = torch.cat(
            [current_actor_obs, 
            root_lin_vel * self.obs_scales.lin_vel, 
            feet_contact,
            ], dim=-1
        )

        return current_actor_obs, current_critic_obs, depth_image

    def compute_loco_current_observations(self, high_level_actions=None):
        if high_level_actions is None:
            high_level_commands = torch.zeros(self.num_envs, self.num_actions, device=self.device)
            high_level_commands[:, 0] = -0.05 ;high_level_commands[:, 1] = 0.16; high_level_commands[:, 2] = 0.0 # left_ee_pos_b
            high_level_commands[:, 3] = -0.05 ;high_level_commands[:, 4] = -0.16;high_level_commands[:, 5] = 0.0 # right_ee_pos_b
            high_level_commands[:, 6] = 0 ;high_level_commands[:, 7] = 0; high_level_commands[:, 8] = 0; # roll, pitch, yaw
            high_level_commands[:, 9] = 0.85 # roll, pitch, yaw
        else:
            # scale and bias the action
            high_level_actions = torch.clamp(high_level_actions, -1, 1)
            high_level_commands = high_level_actions * self.manip_scale + self.manip_bias

        # Hang: get current observations for locomotion policy
        robot = self.robot
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        ang_vel = robot.data.root_ang_vel_b
        projected_gravity = robot.data.projected_gravity_b
        command = self.command_generator.command
        joint_pos = robot.data.joint_pos - robot.data.default_joint_pos
        joint_vel = robot.data.joint_vel - robot.data.default_joint_vel
        action = self.loco_action_buffer._circular_buffer.buffer[:, -1, :]
        # Hang: When change the observation remember to change the noise_vec in init_obs_buffer !!!
        current_actor_obs = torch.cat(
            [
                ang_vel * self.obs_scales.ang_vel,
                projected_gravity * self.obs_scales.projected_gravity,
                command * self.obs_scales.commands,
                high_level_commands * self.obs_scales.commands,
                joint_pos * self.obs_scales.joint_pos,
                joint_vel * self.obs_scales.joint_vel,
                action * self.obs_scales.actions,
            ],
            dim=-1,
        )

        root_lin_vel = robot.data.root_lin_vel_b
        feet_contact = torch.max(torch.norm(net_contact_forces[:, :, self.feet_contact_sensor_cfg.body_ids], dim=-1), dim=1)[0] > 0.5
        current_critic_obs = torch.cat(
            [current_actor_obs, root_lin_vel * self.obs_scales.lin_vel, feet_contact], dim=-1
        )

        return current_actor_obs, current_critic_obs

    def compute_loco_observations(self, high_level_actions):
        # Hang: get current observations for locomotion policy
        current_actor_obs, current_critic_obs = self.compute_loco_current_observations(high_level_actions)
        # if self.add_noise:
        #     current_actor_obs += (2 * torch.rand_like(current_actor_obs) - 1) * self.loco_noise_scale_vec

        self.loco_actor_obs_buffer.append(current_actor_obs)
        self.loco_critic_obs_buffer.append(current_critic_obs)

        actor_obs = self.loco_actor_obs_buffer.buffer.reshape(self.num_envs, -1)
        critic_obs = self.loco_critic_obs_buffer.buffer.reshape(self.num_envs, -1)

        actor_obs = torch.clip(actor_obs, -self.clip_obs, self.clip_obs)
        critic_obs = torch.clip(critic_obs, -self.clip_obs, self.clip_obs)

        return actor_obs, critic_obs

    def compute_observations(self):
        current_actor_obs, current_critic_obs, depth_image = self.compute_current_observations()
        self.depth_image = depth_image
        if self.add_noise:
            current_actor_obs += (2 * torch.rand_like(current_actor_obs) - 1) * self.noise_scale_vec

        self.actor_obs_buffer.append(current_actor_obs)
        self.critic_obs_buffer.append(current_critic_obs)

        actor_obs = self.actor_obs_buffer.buffer.reshape(self.num_envs, -1)
        critic_obs = self.critic_obs_buffer.buffer.reshape(self.num_envs, -1)
        if self.cfg.scene.height_scanner.enable_height_scan:
            height_scan = (
                self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                - self.height_scanner.data.ray_hits_w[..., 2]
                - self.cfg.normalization.height_scan_offset
            ) * self.obs_scales.height_scan
            critic_obs = torch.cat([critic_obs, height_scan], dim=-1)
            if self.add_noise:
                height_scan += (2 * torch.rand_like(height_scan) - 1) * self.height_scan_noise_vec
            actor_obs = torch.cat([actor_obs, height_scan], dim=-1)

        if self.cfg.scene.camera.enable_camera:
            depth_image = depth_image.reshape(self.num_envs, -1)
            critic_obs = torch.cat([critic_obs, depth_image], dim=-1)
            actor_obs = torch.cat([actor_obs, depth_image], dim=-1)
        
        # critic_obs = torch.cat([critic_obs, self.loco_actions], dim=-1)

        actor_obs = torch.clip(actor_obs, -self.clip_obs, self.clip_obs)
        critic_obs = torch.clip(critic_obs, -self.clip_obs, self.clip_obs)

        return actor_obs, critic_obs


    def step(self, actions: torch.Tensor):
        self._apply_obj_act()
        delayed_actions = self.action_buffer.compute(actions)
        high_level_actions = torch.clip(delayed_actions, -self.clip_actions, self.clip_actions).to(self.device)

        for _ in range(2):
            loco_actor_obs, _ = self.compute_loco_observations(high_level_actions)
            loco_actions = self.loco_policy(loco_actor_obs)
            delayed_loco_actions = self.loco_action_buffer.compute(loco_actions)
            cliped_loco_actions = torch.clip(delayed_loco_actions, -self.clip_actions, self.clip_actions).to(self.device)
            self.loco_actions = cliped_loco_actions# Hang: for high-level policy critic
            processed_loco_actions = cliped_loco_actions * self.action_scale + self.robot.data.default_joint_pos[:,self.other_control_joint_ids]

            for _ in range(self.cfg.sim.decimation//2):
                self.sim_step_counter += 1
                # Hang: legged locomotion from previous policy
                self.robot.set_joint_position_target(processed_loco_actions, joint_ids=self.other_control_joint_ids)
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(dt=self.physics_dt)
                self.sim.render()

        self.episode_length_buf += 1
        self.obj_episode_length_buf += 1
        self.command_generator.compute(self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.reset_buf, self.time_out_buf,self.reset_obj_buf = self.check_reset()
        reward_buf = self.reward_manager.compute(self.step_dt)
        self.curriculum_manager.compute()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset(env_ids)
        env_ids = self.reset_obj_buf.nonzero(as_tuple=False).flatten()
        self._reset_obj(env_ids)

        actor_obs, critic_obs = self.compute_observations()
        self.extras["observations"] = {"critic": critic_obs}

        # Hang: visualize depth image in real time
        # if self.cfg.scene.camera.enable_camera:
        #     self._debug_show_depth_env0()

        return actor_obs, reward_buf, self.reset_buf, self.extras

    def evaluate(self):
        # Hang: for training logger visualization using wandb
        # the function would be called in rsl_rl log()
        dict_log = {
             "Curriculum/curri_wall_push_scale": self.curri_wall_push_scale,
        }
        return dict_log

    def check_reset(self):
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        contact_buf = torch.any( torch.max(
                torch.norm(
                    net_contact_forces[:, :, self.termination_contact_cfg.body_ids],
                    dim=-1,), dim=1,)[0] > 1.0, dim=1, )

        reset_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        
        # Hang: using relative height of feet and torso to check termination
        body_height = self.robot.data.root_pos_w[:, 2]
        feet_heights = self.robot.data.body_pos_w[:, self.feet_asset_cfg.body_ids, 2]
        min_feet_height = torch.min(feet_heights, dim=1)[0]
        body_feet_clearance_reset = (body_height - min_feet_height) < 0.3
        # Hang: hardcode here, assume obj is 0.17 meter away from robot
        distance_obj = torch.abs(self.robot.data.root_pos_w[:,0] - self.obj.data.root_pos_w[:,0]) < 0.18

        # check obj distance and reset
        base_pos = self.robot.data.root_pos_w
        obj_pos = self.obj.data.root_pos_w
        reset_obj_buf = torch.norm(base_pos - obj_pos, dim=1) > 4
        reset_obj_buf = self.obj_episode_length_buf >= self.max_episode_length/10
        if self.cfg.scene.test:
            reset_obj_buf = self.obj_episode_length_buf >= self.max_episode_length/18 # for test

        time_out_buf = self.episode_length_buf >= self.max_episode_length
        reset_buf |= time_out_buf
        reset_buf |= contact_buf
        reset_buf |= body_feet_clearance_reset
        # reset_buf |= distance_obj
        return reset_buf, time_out_buf, reset_obj_buf

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return

        self.extras["log"] = dict()
        if self.cfg.scene.terrain_generator is not None:
            if self.cfg.scene.terrain_generator.curriculum:
                terrain_levels = self.update_terrain_levels(env_ids)
                self.extras["log"].update(terrain_levels)

        self.scene.reset(env_ids)
        self._reset_obj(env_ids)
        if "reset" in self.event_manager.available_modes:
            self.event_manager.apply(
                mode="reset",
                env_ids=env_ids,
                dt=self.step_dt,
                global_env_step_count=self.sim_step_counter // self.cfg.sim.decimation,
            )

        reward_extras = self.reward_manager.reset(env_ids)
        _ = self.curriculum_manager.reset(env_ids)
        self.extras["log"].update(reward_extras)
        self.extras["time_outs"] = self.time_out_buf

        self.command_generator.reset(env_ids)
        self.actor_obs_buffer.reset(env_ids)
        self.critic_obs_buffer.reset(env_ids)
        self.action_buffer.reset(env_ids)
        self.loco_actor_obs_buffer.reset(env_ids)
        self.loco_critic_obs_buffer.reset(env_ids)
        self.loco_action_buffer.reset(env_ids)
        self.episode_length_buf[env_ids] = 0

        self.scene.write_data_to_sim()
        self.sim.forward()

    def _reset_obj(self, env_ids: torch.Tensor):
        """random put obj"""

        d = torch.full_like(env_ids, 3.0, device=self.device)   # [1, 2) meter
        # robot pose
        base_pos = self.robot.data.root_pos_w[env_ids]
        base_pos[:, 2] *= 0
        # Hang: hardcode here, assume height of obj is 1 meter
        new_pos  = base_pos + torch.stack((d, torch.zeros_like(d), 
                                           torch.full_like(d, 1.3)), dim=1)
        # reset position (pos, quat)
        root_state              = self.obj.data.default_root_state[env_ids].clone()
        root_vel_state          = self.obj.data.default_root_state[env_ids,-6:].clone()
        root_state[:, :3]       = new_pos
        root_state[:, 3:7]      = torch.tensor([0, 0, 0, 1], device=self.device)

        # if episode length < 24 steps: only set position; ensure zero velocity. Otherwise, set velocity
        early_mask = self.episode_length_buf[env_ids] < 12
        early_env_ids = env_ids[early_mask]
        late_env_ids = env_ids[~early_mask]

        # always write pose for all envs being reset
        self.obj.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)

        # write zero velocity for early envs to keep obj stationary
        if early_env_ids.numel() > 0:
            zero_vel = torch.zeros((early_env_ids.numel(), 6), device=self.device)
            self.obj.write_root_velocity_to_sim(zero_vel, env_ids=early_env_ids)

        # write velocity only for envs that are past the warmup steps
        if late_env_ids.numel() > 0:
            root_vel_subset = root_vel_state[~early_mask]
            speeds = torch.empty(late_env_ids.numel(), device=self.device).uniform_(-4.1, -4.0)
            root_vel_subset[:, 0] = speeds
            root_vel_subset[:, 2] = 3.5
            self.obj.write_root_velocity_to_sim(root_vel_subset, env_ids=late_env_ids)

        self.obj_episode_length_buf[env_ids] = 0
        self.obj_act_done[env_ids] = False

    def _apply_obj_act(self):
        # calculate distance between robot and obj
        diff_xy = self.obj.data.root_pos_w[:, :2] - self.robot.data.root_pos_w[:, :2]
        dist     = torch.norm(diff_xy, dim=1)

        # determine whether distance less than push_dist
        self.push_dist = torch.full_like(dist, 1.33)
        mask = (dist < self.push_dist) & (~self.obj_act_done)
        if not mask.any():
            return

        env_ids = mask.nonzero(as_tuple=False).squeeze(-1)

        # normalized direction to obj
        dir_xy = torch.nn.functional.normalize(diff_xy[env_ids], dim=1)
        
        # push velocity based on distance: push_dist (0.5, 1.2) -> v_push (0.7, 2.7)
        normalized = torch.clamp((self.push_dist[env_ids] - 0.5) / 0.7, 0.80, 0.80)
        normalized = torch.clamp((self.push_dist[env_ids] - 0.5) / 0.7, 0.0, 1.0)
        v_push = (0.7 + normalized * 2.0) * self.curri_wall_push_scale
        
        root_vel = torch.zeros((env_ids.numel(), 6), device=self.device)
        root_vel[:, :2] = dir_xy * v_push.unsqueeze(1)

        # set push velocity
        # self.robot.write_root_velocity_to_sim(root_vel, env_ids=env_ids)

        # log as pushed
        self.obj_act_done[env_ids] = True

    def _debug_show_depth_env0(self):
        cam = self.scene["camera"]
        depth = self.depth_image[0]
        
        depth_cpu = depth.cpu().numpy()

        max_d = cam.cfg.spawn.clipping_range[1]   # 10.0 m
        vis = np.clip(depth_cpu / max_d, 0, 1)
        vis = (vis * 255).astype(np.uint8)

        # Upscale for easier viewing.
        vis_resized = cv2.resize(vis, (512, 384), interpolation=cv2.INTER_NEAREST)
        
        cv2.imshow("env0 depth (grayscale)", vis_resized)
        cv2.waitKey(1) 


    def _process_depth_image(self, depth_image):
        """
        Process depth image to simulate realistic depth camera behavior.
        """
        
        # Depth limits and sentinel.
        min_depth = 0.28
        max_depth = 2.0
        invalid_depth_value = 0.0

        # Controls for synthetic sensor effects.
        enable_quantization = True
        depth_resolution = 0.001
        
        # Gaussian noise.
        enable_gaussian_noise = True
        gaussian_noise_std = 0.1
        depth_dependent_noise = False
        noise_depth_factor = 0.02
        
        # Random dropout/dead pixels.
        enable_dropout = True
        dropout_probability = 0.01
        
        # Random artifacts (patches of invalid measurements).
        enable_artifacts = True
        artifact_probability = 0.02
        artifact_size = 4
        
        # Edge degradation.
        enable_edge_degradation = True
        edge_noise_factor = 2.0
        edge_width = 5
        edge_noise_std = 0.1
        
        # Depth holes.
        enable_depth_holes = True
        hole_probability = 0.001
        hole_size_min = 2
        hole_size_max = 6

        # Background wall patches.
        enable_background_wall_patches = False
        
        # Quantize to sensor resolution.
        if enable_quantization:
            depth_image = torch.round(depth_image / depth_resolution) * depth_resolution
        
        # Add Gaussian noise.
        if enable_gaussian_noise:
            if depth_dependent_noise:
                # Noise increases with distance
                noise_factor = 1.0 + depth_image * noise_depth_factor
                noise = torch.randn_like(depth_image) * gaussian_noise_std * noise_factor
            else:
                noise = torch.randn_like(depth_image) * gaussian_noise_std
            depth_image = depth_image + noise
        
        # Random per-pixel dropout to mimic dead pixels.
        if enable_dropout:
            dropout_mask = torch.rand_like(depth_image) < dropout_probability
            depth_image = torch.where(dropout_mask, invalid_depth_value, depth_image)
        
        # Occasional invalid patches shared across environments.
        if enable_artifacts:
            batch_size, height, width = depth_image.shape[:3]
            if torch.rand(1) < artifact_probability:
                num_artifacts = torch.poisson(torch.tensor(artifact_probability * 10)).int().item()
                if num_artifacts > 0:
                    y_positions = torch.randint(0, height - artifact_size, (num_artifacts,))
                    x_positions = torch.randint(0, width - artifact_size, (num_artifacts,))
                    for i in range(num_artifacts):
                        y, x = y_positions[i].item(), x_positions[i].item()
                        depth_image[:, y:y+artifact_size, x:x+artifact_size] = invalid_depth_value
        
        # Extra noise around the image borders.
        if enable_edge_degradation:
            batch_size, height, width = depth_image.shape[:3]
            edge_mask = torch.zeros_like(depth_image[:, :, :, 0])
            edge_mask[:, :edge_width, :] = 1.0
            edge_mask[:, -edge_width:, :] = 1.0
            edge_mask[:, :, :edge_width] = 1.0
            edge_mask[:, :, -edge_width:] = 1.0
            edge_noise = torch.randn_like(depth_image[:, :, :, 0]) * edge_noise_std * edge_noise_factor
            depth_image[:, :, :, 0] = depth_image[:, :, :, 0] + edge_noise * edge_mask
        
        # Patchy holes to mimic reflective or transparent surfaces.
        if enable_depth_holes:
            batch_size, height, width = depth_image.shape[:3]
            num_holes = torch.poisson(torch.tensor(hole_probability * height * width / 100)).int().item()
            
            if num_holes > 0:
                hole_sizes = torch.randint(hole_size_min, hole_size_max, (num_holes,))
                for i in range(num_holes):
                    hole_size = hole_sizes[i].item()
                    if hole_size > 0:
                        y = torch.randint(0, max(1, height - hole_size), (1,)).item()
                        x = torch.randint(0, max(1, width - hole_size), (1,)).item()
                        depth_image[:, y:y+hole_size, x:x+hole_size] = invalid_depth_value
        

        # Remove any depth outside the valid range.
        depth_image = torch.where(
            (depth_image < min_depth) | (depth_image > max_depth),
            invalid_depth_value,
            depth_image
        )

        # Optional static wall patches for indoor scenes.
        if enable_background_wall_patches and hasattr(self, 'wall_patch_depth'):
            batch_size, height, width = depth_image.shape[:3]
            
            for env_idx in range(batch_size):
                patch_y = self.wall_patch_y[env_idx].item()
                patch_x = self.wall_patch_x[env_idx].item()
                patch_depth = self.wall_patch_depth[env_idx].item()
                y_end = patch_y + self.wall_patch_height
                x_end = patch_x + self.wall_patch_width
                patch_region = depth_image[env_idx, patch_y:y_end, patch_x:x_end, 0]
                mask = (patch_region <= invalid_depth_value)
                depth_image[env_idx, patch_y:y_end, patch_x:x_end, 0] = torch.where(
                    mask, 
                    patch_depth, 
                    patch_region
                )

        # Clamp final output.
        depth_image = torch.clip(depth_image, 0.0, max_depth)
        
        return depth_image
