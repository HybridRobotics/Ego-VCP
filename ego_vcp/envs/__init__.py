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


from ego_vcp.envs.base.base_env import BaseEnv
from ego_vcp.envs.base.base_env_config import BaseAgentCfg, BaseEnvCfg
from ego_vcp.envs.g1.g1_config import (
    G1FlatAgentCfg,
    G1FlatEnvCfg,
    G1RoughAgentCfg,
    G1RoughEnvCfg,
)

# Hang: self defined locomotion task
from ego_vcp.envs.g1.g1_locomotion_config import (
    G1LocomotionFlatAgentCfg,
    G1LocomotionFlatEnvCfg,
    G1LocomotionRoughAgentCfg,
    G1LocomotionRoughEnvCfg,
)
from ego_vcp.envs.g1.g1_locomotion_env import G1LocomotionEnv

# Hang: self defined manipulation task
from ego_vcp.envs.g1.g1_wall_config import (
    G1WallAgentCfg,
    G1WallEnvCfg,
)
from ego_vcp.envs.g1.g1_tunnel_config import (
    G1TunnelFlatAgentCfg,
    G1TunnelFlatEnvCfg,
)
from ego_vcp.envs.g1.g1_ball_config import (
    G1BallFlatAgentCfg,
    G1BallFlatEnvCfg,
)

from ego_vcp.envs.g1.g1_tunnel_env import G1TunnelEnv
from ego_vcp.envs.g1.g1_wall_env import G1WallEnv
from ego_vcp.envs.g1.g1_ball_env import G1BallEnv
from ego_vcp.utils.task_registry import task_registry

task_registry.register("g1_flat", BaseEnv, G1FlatEnvCfg(), G1FlatAgentCfg())
task_registry.register("g1_rough", BaseEnv, G1RoughEnvCfg(), G1RoughAgentCfg())

# Hang: self defined task
task_registry.register("g1_loco", G1LocomotionEnv, G1LocomotionFlatEnvCfg(), G1LocomotionFlatAgentCfg())
task_registry.register("g1_wall", G1WallEnv, G1WallEnvCfg(), G1WallAgentCfg())
task_registry.register("g1_tunnel", G1TunnelEnv, G1TunnelFlatEnvCfg(), G1TunnelFlatAgentCfg())
task_registry.register("g1_ball", G1BallEnv, G1BallFlatEnvCfg(), G1BallFlatAgentCfg())