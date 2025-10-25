# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Common functions that can be used to create curriculum for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.CurriculumTermCfg` object to enable
the curriculum introduced by the function.
"""

from __future__ import annotations
from dataclasses import MISSING

import torch
import numpy as np
from collections.abc import Sequence
from typing import TYPE_CHECKING
from isaaclab.managers import CommandTermCfg, CommandTerm
from isaaclab.utils.math import combine_frame_transforms, compute_pose_error, quat_from_euler_xyz, quat_unique
from isaaclab.markers import VisualizationMarkers
from isaaclab.assets.articulation import Articulation
from isaaclab.envs import ManagerBasedEnv
from isaaclab.utils import configclass
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, FRAME_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG


if TYPE_CHECKING:
    from ego_vcp.envs.base.base_env import BaseEnv



class WholeBodyCommand(CommandTerm):
    """Command generator for generating pose commands uniformly.

    The command generator generates poses by sampling positions uniformly within specified
    regions in cartesian space. For orientation, it samples uniformly the euler angles
    (roll-pitch-yaw) and converts them into quaternion representation (w, x, y, z).

    The position and orientation commands are generated in the base frame of the robot, and not the
    simulation world frame. This means that users need to handle the transformation from the
    base frame to the simulation world frame themselves.

    .. caution::

        Sampling orientations uniformly is not strictly the same as sampling euler angles uniformly.
        This is because rotations are defined by 3D non-Euclidean space, and the mapping
        from euler angles to rotations is not one-to-one.

    """

    cfg: WholeBodyCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: WholeBodyCommandCfg, env: ManagerBasedEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)

        # extract the robot and body index for which the command is generated
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.body_idx = self.robot.find_bodies(cfg.body_name)[0][0]

        # create buffers
        # -- commands: (lx,ly,lz,rx,ry,rz,roll,pitch,yaw,height) in root frame
        self.wb_command = torch.zeros(self.num_envs, 10, device=self.device)

    def __str__(self) -> str:
        msg = "WholeBodyCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.wb_command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired pose command. Shape is (num_envs, 7).

        The first three elements correspond to the position, followed by the quaternion orientation in (w, x, y, z).
        """
        return self.wb_command

    """
    Implementation specific functions.
    """

    def _resample_command(self, env_ids: Sequence[int]):
        # sample new pose targets
        # -- left hand ee position (lx,ly,lz)
        r = torch.empty(len(env_ids), device=self.device)
        self.wb_command[env_ids, 0] = r.uniform_(*self.cfg.ranges.pos_lx)
        self.wb_command[env_ids, 1] = r.uniform_(*self.cfg.ranges.pos_ly)
        self.wb_command[env_ids, 2] = r.uniform_(*self.cfg.ranges.pos_lz)
        # -- right hand ee position (rx,ry,rz)
        r = torch.empty(len(env_ids), device=self.device)
        self.wb_command[env_ids, 3] = r.uniform_(*self.cfg.ranges.pos_rx)
        self.wb_command[env_ids, 4] = r.uniform_(*self.cfg.ranges.pos_ry)
        self.wb_command[env_ids, 5] = r.uniform_(*self.cfg.ranges.pos_rz)
        # -- body roll pitch yaw
        r = torch.empty(len(env_ids), device=self.device)
        self.wb_command[env_ids, 6] = r.uniform_(*self.cfg.ranges.roll)
        self.wb_command[env_ids, 7] = r.uniform_(*self.cfg.ranges.pitch)
        self.wb_command[env_ids, 8] = r.uniform_(*self.cfg.ranges.yaw)
        # -- body height
        r = torch.empty(len(env_ids), device=self.device)
        self.wb_command[env_ids, 9] = r.uniform_(*self.cfg.ranges.height)

    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first tome
        if debug_vis:
            if not hasattr(self, "goal_pose_visualizer"):
                # -- left hand goal pose
                self.left_goal_pose_visualizer = VisualizationMarkers(self.cfg.left_goal_pose_visualizer_cfg)
                # -- right hand goal pose
                self.right_goal_pose_visualizer = VisualizationMarkers(self.cfg.right_goal_pose_visualizer_cfg)
                # -- current body pose
                self.current_pose_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
            # set their visibility to true
            self.left_goal_pose_visualizer.set_visibility(True)
            self.right_goal_pose_visualizer.set_visibility(True)
            self.current_pose_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pose_visualizer"):
                self.left_goal_pose_visualizer.set_visibility(False)
                self.right_goal_pose_visualizer.set_visibility(False)
                self.current_pose_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        if not self.robot.is_initialized:
            return
        # update the markers
        # -- goal pose
        left_ee_pos_b = self.wb_command[:, :3]
        left_ee_quat_b = torch.zeros_like(self.wb_command[:, 3:7])
        left_ee_quat_b[:, 0] = 1.0
        right_ee_pos_b = self.wb_command[:, 3:6]
        right_ee_quat_b = torch.zeros_like(self.wb_command[:, 3:7])
        right_ee_quat_b[:, 0] = 1.0
        left_ee_pos_w, left_ee_quat_w = combine_frame_transforms(self.robot.data.body_state_w[:, self.body_idx, :3], 
        self.robot.data.body_state_w[:, self.body_idx, 3:7], left_ee_pos_b, left_ee_quat_b)
        right_ee_pos_w, right_ee_quat_w = combine_frame_transforms(self.robot.data.body_state_w[:, self.body_idx, :3], 
        self.robot.data.body_state_w[:, self.body_idx, 3:7], right_ee_pos_b, right_ee_quat_b)

        # left_ee_pos_w = left_ee_pos_b + self.robot.data.body_state_w[:, self.body_idx, :3]
        # right_ee_pos_w = right_ee_pos_b + self.robot.data.body_state_w[:, self.body_idx, :3]
        self.left_goal_pose_visualizer.visualize(left_ee_pos_w, left_ee_quat_w)
        self.right_goal_pose_visualizer.visualize(right_ee_pos_w, right_ee_quat_w)

        # -- current body pose
        body_link_state_w = self.robot.data.body_state_w[:, self.body_idx]
        self.current_pose_visualizer.visualize(body_link_state_w[:, :3], body_link_state_w[:, 3:7])

    def _update_metrics(self):
        pass



@configclass
class WholeBodyCommandCfg(CommandTermCfg):
    """Configuration for uniform pose command generator."""

    class_type: type = WholeBodyCommand

    asset_name: str = MISSING
    """Name of the asset in the environment for which the commands are generated."""

    body_name: str = MISSING
    """Name of the body in the asset for which the commands are generated."""


    @configclass
    class Ranges:
        """Uniform distribution ranges for the pose commands."""

        pos_lx: tuple[float, float] = MISSING
        """Range for the x position (in m)."""

        pos_ly: tuple[float, float] = MISSING
        """Range for the y position (in m)."""

        pos_lz: tuple[float, float] = MISSING
        """Range for the z position (in m)."""

        pos_rx: tuple[float, float] = MISSING
        """Range for the x position (in m)."""

        pos_ry: tuple[float, float] = MISSING
        """Range for the y position (in m)."""

        pos_rz: tuple[float, float] = MISSING
        """Range for the z position (in m)."""

        roll: tuple[float, float] = MISSING
        """Range for the roll angle (in rad)."""

        pitch: tuple[float, float] = MISSING
        """Range for the pitch angle (in rad)."""

        yaw: tuple[float, float] = MISSING
        """Range for the yaw angle (in rad)."""

        height: tuple[float, float] = MISSING
        """Range for the height (in m)."""

    ranges: Ranges = MISSING
    """Ranges for the commands."""

    left_goal_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/left_goal_pose")
    """The configuration for the left hand goal pose visualization marker. Defaults to FRAME_MARKER_CFG."""

    right_goal_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/right_goal_pose")
    """The configuration for the right hand goal pose visualization marker. Defaults to FRAME_MARKER_CFG."""

    current_pose_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/body_pose"
    )
    """The configuration for the current pose visualization marker. Defaults to FRAME_MARKER_CFG."""

    # Set the scale of the visualization markers to (0.1, 0.1, 0.1)
    left_goal_pose_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    right_goal_pose_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    current_pose_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)


