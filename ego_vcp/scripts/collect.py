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

import argparse
import os
import pickle
import torch
from datetime import datetime
from isaaclab.app import AppLauncher
from tqdm import tqdm

from ego_vcp.utils import task_registry
from ego_vcp.dataset.dataset import TrajectoryBuffer

# local imports
import ego_vcp.utils.cli_args as cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Collect data from trained RL agent.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=512, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=42, help="Seed used for the environment")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Hang: random collection configuration
random_collection_numbers = [0, 1, 2, 3, 4, 5]
trajectories_per_collection = 6000
steps_per_trajectory = 24

from ego_vcp.envs import *  # noqa:F401, F403
from ego_vcp.utils.cli_args import update_rsl_rl_cfg


def collect_data():
    """Main function to collect data from trained policies."""
    
    # Get environment and agent configurations
    env_class_name = args_cli.task
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)
    
    # Configure environment for data collection
    env_cfg.noise.add_noise = True
    env_cfg.domain_rand.events.push_robot = None
    env_cfg.scene.max_episode_length_s = 40.0
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.env_spacing = 10
    env_cfg.scene.height_scanner.drift_range = (0.0, 0.0)
    env_cfg.scene.curri_wall_push_scale = 1
    
    # Configure terrain if available
    if env_cfg.scene.terrain_generator is not None:
        env_cfg.scene.terrain_generator.num_rows = 5
        env_cfg.scene.terrain_generator.num_cols = 5
        env_cfg.scene.terrain_generator.curriculum = False
        env_cfg.scene.terrain_generator.difficulty_range = (0.4, 0.4)
    
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.seed = agent_cfg.seed
    
    # Create environment
    env_class = task_registry.get_task_class(env_class_name)
    env = env_class(env_cfg, args_cli.headless)
    
    # Create output directory with timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join("dataset", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"[INFO] Data will be saved to: {output_dir}")
    print(f"[INFO] Collecting {trajectories_per_collection} trajectories per collection run")
    print(f"[INFO] Each trajectory contains {steps_per_trajectory} steps")

    for run_id in random_collection_numbers:
        print(f"\n[INFO] Processing random collection {run_id}")
        collect_random_data(env, trajectories_per_collection, steps_per_trajectory, output_dir, run_id)
    
    print(f"\n[INFO] Data collection completed! All data saved to: {output_dir}")

def collect_random_data(env, target_trajectories, steps_per_trajectory, output_dir, run_id):
    """Collect random-action trajectories using TrajectoryBuffer and parallel environments."""
    
    print(f"[INFO] Collecting {target_trajectories} trajectories of {steps_per_trajectory} steps each")
    
    # Create one TrajectoryBuffer to handle all environments
    data_buffer = TrajectoryBuffer(steps_per_trajectory)
    
    # Reset environment to start fresh
    obs, infos = env.get_observations()
    current_obs,_,current_ext_obs = env.compute_current_observations()
    actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    actions = torch.rand_like(actions) * 3 - 1
    step_counter = 0
    pbar = tqdm(total=target_trajectories, desc="Collecting")
    while len(data_buffer) < target_trajectories:
        step_counter += 1
        pbar.n = len(data_buffer)
        pbar.refresh()
        
        with torch.inference_mode():

            # collect data from uniform velocity
            d_actions = torch.rand_like(actions) * 2 - 1
            actions = actions + d_actions * 0.04 * 8
            actions = torch.clamp(actions, -1.1, 1.1)

            current_obs,_,current_ext_obs = env.compute_current_observations()

            # Step the environment
            next_obs, rewards, dones, next_infos = env.step(actions)
            
            # Check if we have enough trajectories before adding more data
            if len(data_buffer) >= target_trajectories:
                break
                
            # Convert tensors to numpy for all environments at once
            current_obs_np = current_obs.cpu().numpy()
            current_ext_obs_np = current_ext_obs.cpu().numpy()
            actions_np = actions.cpu().numpy()
            rewards_np = rewards.cpu().numpy()
            dones_np = dones.cpu().numpy()
            
            
            # Add batch step to data buffer - it will automatically handle trajectory completion
            data_buffer.append_step(current_obs_np, current_ext_obs_np, actions_np, rewards_np, dones_np)
            
            # Update observations for next iteration
            obs = next_obs
            infos = next_infos
    
    pbar.close()
    
    # Save the data
    checkpoint_filename = f"checkpoint_{run_id}_data.npz"
    checkpoint_path = os.path.join(output_dir, checkpoint_filename)
    data_buffer.save(checkpoint_path)
    
    print(f"[INFO] Saved {len(data_buffer)} trajectories to {checkpoint_path}")
    
    # Save metadata
    metadata = {
        'checkpoint_number': run_id,
        'num_trajectories': len(data_buffer),
        'steps_per_trajectory': steps_per_trajectory,
        'total_steps': len(data_buffer) * steps_per_trajectory,
    }
    
    metadata_filename = f"checkpoint_{run_id}_metadata.pkl"
    metadata_path = os.path.join(output_dir, metadata_filename)
    
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"[INFO] Saved metadata to {metadata_path}")


if __name__ == "__main__":
    collect_data()
    simulation_app.close()
    exit()