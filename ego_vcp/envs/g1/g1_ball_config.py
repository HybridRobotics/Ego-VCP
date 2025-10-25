# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.
#
# This file contains code derived from Isaac Lab Project (BSD-3-Clause license)
# with modifications by Legged Lab Project (BSD-3-Clause license).

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.assets import RigidObjectCfg
import isaaclab.sim as sim_utils
import math
import numpy as np

import ego_vcp.mdp as mdp
from ego_vcp.assets.unitree import G1_CFG
from ego_vcp.envs.base.base_env_config import (  # noqa:F401
    BaseAgentCfg,
    BaseEnvCfg,
    BaseSceneCfg,
    DomainRandCfg,
    HeightScannerCfg,
    PhysxCfg,
    RewardCfg,
    RobotCfg,
    SimCfg,
)
from ego_vcp.terrains import GRAVEL_TERRAINS_CFG, ROUGH_TERRAINS_CFG

@configclass
class CameraCfg:
        enable_camera: bool = True

OBJ_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Obj",
    spawn=sim_utils.SphereCfg(
        radius=0.3,
        physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.4,
                    dynamic_friction=0.4,
                    restitution=0.9,                 
                    restitution_combine_mode="max",
                    compliant_contact_stiffness = 1200,
                    compliant_contact_damping = 2,
                ),
        mass_props=sim_utils.MassPropertiesCfg(
            mass=0.8,
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=False,
            disable_gravity=False,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.0001,
            rest_offset=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(1.5, 0.0, 0.8)),
)

@configclass
class CurriculumCfg:
    curriculum_wall_push_scale = CurrTerm(func=mdp.curriculum_wall_push_scale,
                                params={
                                    "max_curriculum": 1.0,
                                },                              
                              )

@configclass
class G1SceneCfg(BaseSceneCfg):
    act_ctl_joint_names = ["left_ee_pos_b_x",
                            "left_ee_pos_b_y",
                            "left_ee_pos_b_z",
                            "right_ee_pos_b_x",
                            "right_ee_pos_b_y",
                            "right_ee_pos_b_z",
                            "body_roll",
                            "body_pitch",
                            "body_yaw",
                            "body_height",
                            ]
    
    other_ctl_joint_names = [
                            "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
                            "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
                            "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
                            "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
                            "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
                            "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
                            "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
                            "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
                            "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"
                            ]
    obj = OBJ_CFG
    curri_wall_push_scale = 0.0
    camera = CameraCfg()
    test = False
    
@configclass
class WBCommandRangesCfg:
    pos_lx: tuple = (-0.05, 0.35)
    pos_ly: tuple = (0.15, 0.35)
    pos_lz: tuple = (0.0, 0.4)

    pos_rx: tuple = (-0.05, 0.35)
    pos_ry: tuple = (-0.35, -0.15)
    pos_rz: tuple = (0.0, 0.4)

    roll: tuple = (-0.35, 0.35)
    pitch: tuple = (-0.35, 0.5)
    yaw: tuple = (-math.pi, math.pi)
    height: tuple = (0.50, 0.95)


@configclass
class WBCommandsCfg:
    resampling_time_range: tuple = (3.0, 4.0)
    asset_name: str = "robot"
    body_name: str = "torso_link"
    debug_vis: bool = True
    ranges: WBCommandRangesCfg = WBCommandRangesCfg()


@configclass
class G1RewardCfg(RewardCfg):

    alive_reward = RewTerm(func=mdp.alive, weight=0.3)

    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.08,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*shoulder.*"]
            )
        },
    )

    deviation_default_height = RewTerm(
        func=mdp.deviation_default_height,
        weight=-0.05,
        params={"torso_cfg": SceneEntityCfg("robot", body_names="torso_link")},
    )

    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts_block,
        weight=-1,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=[".*torso.*",".*pelvis.*", ".*shoulder.*"]), "threshold": 1.0},
    )

    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.002)

    energy_penalty = RewTerm(func=mdp.all_energy, weight=-4e-5)


    tanh_action_limit = RewTerm(func=mdp.tanh_action_limit, weight=-0.1)
    unused_action_space = RewTerm(func=mdp.unused_action_space, weight=-0.05)



@configclass
class G1BallFlatEnvCfg(BaseEnvCfg):

    reward = G1RewardCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    wb_commands: WBCommandsCfg = WBCommandsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene: G1SceneCfg = G1SceneCfg()
        self.scene.height_scanner.prim_body_name = "torso_link"
        self.scene.height_scanner.enable_height_scan = False
        self.scene.robot = G1_CFG
        self.scene.terrain_type = "plane"
        self.scene.terrain_generator = None
        self.scene.env_spacing = 10.0
        # self.curriculum.terrain_levels = None
        self.robot.terminate_contacts_body_names = []
        self.robot.feet_body_names = [".*ankle_roll.*"]
        self.domain_rand.events.add_base_mass.params["asset_cfg"].body_names = [".*torso.*"]
        # Hang: use relative path from project root
        self.loco_policy_path = "logs/g1_flat/pre-trained/exported/policy.pt"
        # Hang: command range for Block task
        self.commands.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.ranges.lin_vel_y = (0, 0)
        self.commands.ranges.ang_vel_z = (-0.8, 0.8)
        self.commands.ranges.heading=(0, 0)
        self.commands.debug_vis = False
        # Hang: domain radomization
        self.domain_rand.events.reset_base.params["pose_range"] = {"x": (-0, 0), "y": (-0, 0), "yaw": (0, 0)}
        # action scale
        self.robot.action_scale = 0.25
        self.sim.decimation = 8


@configclass
class G1BallFlatAgentCfg(BaseAgentCfg):
    experiment_name: str = "g1_ball"
    wandb_project: str = "g1_ball"
    max_iterations = 50000
    num_steps_per_env = 12
    save_interval = 12
    # random seed
    seed = int(np.random.randint(0, 2**31 - 1))

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.schedule = "fixed"
        self.algorithm.learning_rate = 1.0e-5
        self.algorithm.entropy_coef = 0.005