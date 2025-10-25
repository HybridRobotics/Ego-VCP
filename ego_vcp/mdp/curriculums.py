# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Common functions that can be used to create curriculum for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.CurriculumTermCfg` object to enable
the curriculum introduced by the function.
"""

from __future__ import annotations

import torch
import numpy as np
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ego_vcp.envs.base.base_env import BaseEnv


def curriculum_random_action_scale(
    env: BaseEnv, env_ids: Sequence[int], max_curriculum: float = 1.0
) -> None:
    """Curriculum based on the tracking reward of the robot when commanded to move at a desired velocity.

    This term is used to increase the range of commands when the robot's tracking reward is above 80% of the
    maximum.

    Returns:
        The cumulative increase in velocity command range.
    """
    time_out_ratio = env.time_out_buf.sum().float() / (env.reset_buf.sum().float() + 1e-6)
    if time_out_ratio > 0.75 and env.sim_step_counter % 1000 == 0:
        # adjust upper body random action scale
        env.curri_upper_action_scale += 0.1
        env.curri_upper_action_scale = min(env.curri_upper_action_scale, max_curriculum)


def curriculum_wall_push_scale(
    env: BaseEnv, env_ids: Sequence[int], max_curriculum: float = 1.0
) -> None:
    """Curriculum based on the tracking reward of the robot when commanded to move at a desired velocity.

    This term is used to increase the range of commands when the robot's tracking reward is above 80% of the
    maximum.

    Returns:
        The cumulative increase in velocity command range.
    """
    # time_out_ratio = env.time_out_buf.sum().float() / (env.reset_buf.sum().float() + 1e-6)
    # envs_terminate = env.time_out_buf.sum().float() != 0

    # if envs_terminate and time_out_ratio > 0.80 and env.sim_step_counter % 1000 == 0:
    if env.sim_step_counter % 6000 == 0:
        # Hang: adjust wall push vel scale
        # if env.curri_wall_push_scale < max_curriculum:
            env.curri_wall_push_scale += 0.1
            env.curri_wall_push_scale = min(env.curri_wall_push_scale, max_curriculum)
    # elif envs_terminate and time_out_ratio < 0.6 and env.sim_step_counter % 5000 == 0:
    #     # Hang: adjust wall push vel scale
    #     # if env.curri_wall_push_scale > max_curriculum:
    #         env.curri_wall_push_scale -= 0.1
    #         env.curri_wall_push_scale = max(env.curri_wall_push_scale, 0.0)