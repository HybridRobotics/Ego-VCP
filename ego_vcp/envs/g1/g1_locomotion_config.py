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
import math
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
class CurriculumCfg:
    pass

@configclass
class G1SceneCfg(BaseSceneCfg):
    act_ctl_joint_names = [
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
    
    other_ctl_joint_names = []


@configclass
class G1RewardCfg(RewardCfg):
    track_lin_vel_xy_exp = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=1.0, params={"std": 0.5})
    track_ee_pos_exp = RewTerm(func=mdp.track_ee_pos_exp, weight=3.0, 
                                    params={"torso_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                                    "left_ee_cfg": SceneEntityCfg("robot", body_names="left_wrist_roll_link"),
                                    "right_ee_cfg": SceneEntityCfg("robot", body_names="right_wrist_roll_link")})
    track_height_exp = RewTerm(func=mdp.track_height_exp, weight=0.6, params={"torso_cfg": SceneEntityCfg("robot", body_names="torso_link")})
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=0.4, params={"std": 0.5})
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    energy = RewTerm(func=mdp.energy, weight=-1e-3)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=[".*knee.*", ".*_shoulder_.*", ".*_elbow.*", ".*_wrist.*"]), "threshold": 1.0},
    )
    fly = RewTerm(
        func=mdp.fly,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"), "threshold": 1.0},
    )
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_l2, params={"asset_cfg": SceneEntityCfg("robot", body_names=".*torso.*")}, weight=-2.0
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.15,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"), "threshold": 0.4},
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll.*"),
        },
    )
    feet_force = RewTerm(
        func=mdp.body_force,
        weight=-3e-3,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
            "threshold": 500,
            "max_reward": 400,
        },
    )
    feet_too_near = RewTerm(
        func=mdp.feet_too_near_humanoid,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*ankle_roll.*"]), "threshold": 0.2},
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=[".*ankle_roll.*"])},
    )
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_hip_yaw.*", ".*_hip_roll.*"]
            )
        },
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.01, # Hang: set to zero when training legs
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_shoulder_.*",".*_elbow.*"]
            )
        },
    )

    joint_deviation_waist_yaw = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*waist_yaw.*"])}, 
    )

    joint_deviation_wrist = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.22,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_wrist_.*"])},
    )

    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_pitch.*", ".*_knee.*", ".*_ankle.*"])},
    )

    penalize_ee_jitter = RewTerm(func=mdp.penalize_ee_jitter, weight=-1e-4, 
                                params={"torso_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                                "left_ee_cfg": SceneEntityCfg("robot", body_names="left_wrist_roll_link"),
                                "right_ee_cfg": SceneEntityCfg("robot", body_names="right_wrist_roll_link")})

@configclass
class WBCommandRangesCfg:
    pos_lx: tuple = (0.05, 0.35)
    pos_ly: tuple = (0.15, 0.35)
    pos_lz: tuple = (0.0, 0.4)

    pos_rx: tuple = (0.05, 0.35)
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
class G1LocomotionFlatEnvCfg(BaseEnvCfg):

    reward = G1RewardCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    wb_commands: WBCommandsCfg = WBCommandsCfg()


    def __post_init__(self):
        super().__post_init__()
        self.scene: G1SceneCfg = G1SceneCfg()
        self.scene.height_scanner.prim_body_name = "torso_link"
        self.scene.robot = G1_CFG
        self.scene.terrain_type = "plane"
        self.scene.terrain_generator = None
        # self.curriculum.terrain_levels = None
        self.robot.terminate_contacts_body_names = [".*torso.*"]
        self.robot.feet_body_names = [".*ankle_roll.*"]
        self.domain_rand.events.add_base_mass.params["asset_cfg"].body_names = [".*torso.*"]
        self.domain_rand.action_delay.params["max_delay"] = 1
        self.domain_rand.action_delay.params["min_delay"] = 0
        self.domain_rand.action_delay.enable = False


@configclass
class G1LocomotionRoughEnvCfg(G1LocomotionFlatEnvCfg):

    def __post_init__(self):
        super().__post_init__()
        self.scene: G1SceneCfg = G1SceneCfg()
        self.scene.height_scanner.enable_height_scan = False
        self.scene.terrain_generator = ROUGH_TERRAINS_CFG
        self.robot.actor_obs_history_length = 1
        self.robot.critic_obs_history_length = 1
        self.reward.feet_air_time.weight = 0.25
        self.reward.track_lin_vel_xy_exp.weight = 1.5
        self.reward.track_ang_vel_z_exp.weight = 1.5
        self.reward.lin_vel_z_l2.weight = -0.25

# ================= PPO settings ================= 
@configclass
class G1LocomotionFlatAgentCfg(BaseAgentCfg):
    experiment_name: str = "g1_flat"
    wandb_project: str = "g1_flat"

@configclass
class G1LocomotionRoughAgentCfg(BaseAgentCfg):
    experiment_name: str = "g1_rough"
    wandb_project: str = "g1_rough"

    def __post_init__(self):
        super().__post_init__()
        self.policy.class_name = "ActorCriticRecurrent"
        self.policy.actor_hidden_dims = [256, 256, 128]
        self.policy.critic_hidden_dims = [256, 256, 128]
        self.policy.rnn_hidden_size = 256
        self.policy.rnn_num_layers = 1
        self.policy.rnn_type = "lstm"
