
import argparse
import os
import torch
import yaml
import numpy as np
import datetime
import sys
import os
import time
import seaborn as sns
from typing import Dict, Any, Optional, Tuple

from isaaclab.app import AppLauncher
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.modules.ego_world_model import EgoWorldModel

from ego_vcp.utils import task_registry

# local imports
import ego_vcp.utils.cli_args as cli_args  # isort: skip


class Config:
    """Configuration class for world model inference."""
    
    def __init__(self, config_dict: Dict[str, Any]):
        """Initialize config from dictionary."""
        self._config = config_dict
        
    def get(self, key_path: str, default: Any = None) -> Any:
        """Get nested configuration value using dot notation (e.g., 'data.batch_size')."""
        keys = key_path.split('.')
        value = self._config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value
    
    def set(self, key_path: str, value: Any) -> None:
        """Set nested configuration value using dot notation."""
        keys = key_path.split('.')
        config = self._config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        config[keys[-1]] = value
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return self._config


def load_config(config_path: str) -> Config:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    return Config(config_dict)


class SMPCController:
    """
    Sampling MPC (SMPC) controller for model predictive control.
    
    """
    
    def __init__(self, world_model: EgoWorldModel, 
                action_dim: int, 
                horizon: int = 10, 
                num_samples: int = 1024, 
                num_elites: int = 64,
                temperature: float = 1.0, 
                max_std: float = 10.0, 
                min_std: float = 0.1, 
                iterations: int = 3,
                smoothness_weight: float = 0,
                device: str = 'cuda',):
        self.model = world_model
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_samples = num_samples
        self.temperature = temperature
        self.max_std = max_std
        self.min_std = min_std
        self.device = device
        self.iterations = iterations
        self.num_elites = num_elites
        self.smoothness_weight = smoothness_weight
        self.step_count = 0

        self._mean_buf = torch.zeros(self.horizon, self.action_dim, device=self.device)
        self._last_mean_buf = torch.zeros(self.horizon, self.action_dim, device=self.device)
        self._std_buf = torch.full((self.horizon, self.action_dim), self.max_std, dtype=torch.float, device=self.device)

        self._actions_buffer = torch.empty(self.horizon, self.num_samples, self.action_dim, device=self.device)
        self._actions_sample_buffer = torch.empty(self.horizon, self.num_samples, self.action_dim, device=self.device)
        self._noise_buffer = torch.empty(self.horizon, self.num_samples, self.action_dim, device=self.device)
        self._elite_actions_buffer = torch.empty(self.horizon, self.num_elites, self.action_dim, device=self.device)
        self._elite_value_buffer = torch.empty(self.num_elites, 1, device=self.device)
        self._elite_idxs_buffer = torch.empty(self.num_elites, dtype=torch.long, device=self.device)
        self._score_buffer = torch.empty(self.num_elites, 1, device=self.device)
        self._value_buffer = torch.empty(self.num_samples, 1, device=self.device)
        
        self._mean_work = torch.empty(self.horizon, self.action_dim, device=self.device)
        self._std_work = torch.empty(self.horizon, self.action_dim, device=self.device)
        self._iteration_std_buffer = torch.empty(self.horizon, self.action_dim, device=self.device)
        
        # Pre-allocate tensors for smoothness penalty calculations
        self._ref_penalty_buffer = torch.empty(self.horizon, self.num_samples, device=self.device)
        self._action_diff_buffer = torch.empty(self.horizon-1, self.num_samples, self.action_dim, device=self.device)
        self._smoothness_penalty_buffer = torch.empty(self.horizon-1, self.num_samples, device=self.device)
        self._total_penalty_buffer = torch.empty(self.num_samples, 1, device=self.device)
        
        self._weighted_actions_buffer = torch.empty(self.horizon, self.num_elites, self.action_dim, device=self.device)
        self._action_diff_squared_buffer = torch.empty(self.horizon, self.num_elites, self.action_dim, device=self.device)
        
        self._ones_elites = torch.ones(self.num_elites, 1, device=self.device)
        self._eps = torch.tensor(1e-9, device=self.device)
        self._decay_factors = torch.tensor([0.8 ** i for i in range(self.iterations)], device=self.device)
        self._discount = torch.tensor(0.99, device=self.device)
        
        # for cost
        self._G_buffer = torch.empty(self.num_samples, 1, device=self.device)
        self._termination_buffer = torch.empty(self.num_samples, 1, device=self.device)
        self._discount_factor_buffer = torch.empty(self.num_samples, 1, device=self.device)
        self._not_terminated_buffer = torch.empty(self.num_samples, device=self.device)
        self._qvalue_pred_buffer = torch.empty(self.num_samples, device=self.device)
        self._reward_pred_buffer = torch.empty(self.num_samples, device=self.device)
        
        # action sequence
        self.action_sequence = torch.zeros(horizon, action_dim, device=device)
        
        print(f"Sampling MPC initialized:")
        print(f"  - Action dim: {action_dim}")
        print(f"  - Horizon: {horizon}")
        print(f"  - Num samples: {num_samples}")
        print(f"  - Num elites: {num_elites}")
        print(f"  - Temperature: {temperature}")
        print(f"  - Iterations: {iterations}")
        print(f"  - Action std range: [{min_std}, {max_std}]")
        print(f"  - Smoothness weight: {smoothness_weight}")
        print(f"  - Pre-allocated tensors for optimization")
        print(f"Performance Optimizations Applied:")
        print(f"  ✓ Pre-allocated {len([attr for attr in dir(self) if attr.startswith('_') and 'buffer' in attr])} tensor buffers")
        print(f"  ✓ In-place operations for {self.iterations} SMPC iterations")
        print(f"  ✓ Memory reuse for {self.num_samples} action samples")
        print(f"  ✓ Vectorized tensor operations with CUDA acceleration")
        print(f"  ✓ Reduced Python object creation overhead")
    
    def _plan(self, obs: torch.Tensor, ext_obs: torch.Tensor, t0: bool = False, ) -> torch.Tensor:
        """
        Plan actions using Sampling MPC with the world model.
        """
        env_size = obs.shape[0]

        for i in range(env_size):
            # Hang, not considering parallelized envs
            B = 1
            if not hasattr(self, '_h') or t0:
                self._h = torch.zeros(1, self.model.sequence_model.recurrent_latent_dim).to(self.device)
            h = self._h

            z_0, z_0_logstd = self.model.encode_obs(obs[i].unsqueeze(0), ext_obs[i].view(B, -1), h)


            z = z_0.repeat(self.num_samples, 1)
            
            self._mean_work.copy_(self._mean_buf)
            self._std_work.copy_(self._std_buf)
            mean = self._mean_work
            std = self._std_work
            
            if not t0:
                if self.horizon > 1:
                    mean[:-1].copy_(self._mean_buf[1:])
                    mean[-1].zero_()
                    std[:-1].copy_(self._std_buf[1:])
                    std[-1].fill_(self.max_std)
                else:
                    mean.copy_(self._mean_buf)
                    std.copy_(self._std_buf)
            
            actions = self._actions_buffer

            # Sampling MPC
            for iter_idx in range(self.iterations):
                decay_factor = self._decay_factors[iter_idx]
                torch.mul(std, decay_factor, out=self._iteration_std_buffer)
                self._iteration_std_buffer.clamp_(self.min_std, self.max_std)

                if iter_idx == 0:
                    torch.randn(self.horizon, self.num_samples, self.action_dim, 
                              device=self.device, out=self._noise_buffer)
                else:
                    torch.randn(self.horizon, self.num_samples, self.action_dim, 
                              device=self.device, out=self._noise_buffer)
                    self._noise_buffer *= 0.5 # Hang: hardcode here, for faster convergence while deploying in embedded system
                
                torch.addcmul(mean.unsqueeze(1), self._iteration_std_buffer.unsqueeze(1), 
                            self._noise_buffer, out=self._actions_sample_buffer)
                self._actions_sample_buffer.clamp_(-1, 1)
                actions.copy_(self._actions_sample_buffer)

                # Compute objective function
                self._estimate_value_with_smoothness_inplace(z, actions, h, mean, self._value_buffer)
                self._value_buffer.nan_to_num_(0)
                
                # elite indices
                torch.topk(self._value_buffer.squeeze(1), self.num_elites, dim=0, 
                         out=(self._elite_value_buffer.squeeze(1), self._elite_idxs_buffer))
                
                self._elite_actions_buffer.copy_(actions[:, self._elite_idxs_buffer])
                self._elite_value_buffer.copy_(self._value_buffer[self._elite_idxs_buffer])

                max_value = self._elite_value_buffer.max()
                
                # Compute scores
                torch.sub(self._elite_value_buffer, max_value, out=self._score_buffer)
                self._score_buffer.mul_(self.temperature)
                self._score_buffer.exp_()
                score_sum = self._score_buffer.sum() + self._eps
                self._score_buffer.div_(score_sum)
                
                # Hang: Weighted average of elite actions, more smooth than original CEM
                torch.mul(self._score_buffer.unsqueeze(0), self._elite_actions_buffer, out=self._weighted_actions_buffer)
                torch.sum(self._weighted_actions_buffer, dim=1, out=mean)
                self._last_mean_buf.copy_(mean)
                
                # variance
                torch.sub(self._elite_actions_buffer, mean.unsqueeze(1), out=self._action_diff_squared_buffer)
                self._action_diff_squared_buffer.pow_(2)
                torch.mul(self._score_buffer.unsqueeze(0), self._action_diff_squared_buffer, 
                         out=self._weighted_actions_buffer)
                torch.sum(self._weighted_actions_buffer, dim=1, out=std)
                std.sqrt_()
                std.clamp_(self.min_std, self.max_std)


            action_t = mean[0]
            self._mean_buf.copy_(mean)
            self._std_buf.copy_(std)
            
            z_next = z_0 
            self._h = self.model.imagine_step(h, z_next, action_t.unsqueeze(0)).detach()

            # TODO: Hang: for now just assume one env
            break 

        # Hang: repeat action for each env if num_env > 1
        actions = action_t.repeat(env_size, 1)

        return actions


    def _estimate_value_with_smoothness_inplace(self, z: torch.Tensor, actions: torch.Tensor, h: torch.Tensor, mean: torch.Tensor, value_buffer: torch.Tensor) -> torch.Tensor:
        """
        Estimate cumulative Q-value with action smoothness penalty in-place.
        """
        # Get base Q-value from rollout
        self._estimate_cost_inplace(z, actions, h, value_buffer)
        value_buffer.nan_to_num_(0)
        
        # Fix 2: Add action smoothness penalty using pre-allocated buffers
        smoothness_weight = self.smoothness_weight  # Configurable hyperparameter
        
        # Penalty for deviation from reference (previous optimal) actions using pre-allocated buffer
        # Use self._ref_penalty_buffer: [horizon, num_samples]
        torch.sub(actions, self._last_mean_buf.unsqueeze(1), out=self._actions_sample_buffer)  # Reuse actions_sample_buffer
        self._actions_sample_buffer.pow_(2)
        torch.sum(self._actions_sample_buffer, dim=2, out=self._ref_penalty_buffer)  # Sum over action_dim
        ref_penalty_sum = torch.sum(self._ref_penalty_buffer, dim=0, keepdim=True).T  # [num_samples, 1]
        
        # Penalty for action changes within the trajectory using pre-allocated buffer
        torch.sub(actions[1:], actions[:-1], out=self._action_diff_buffer)  # [horizon-1, num_samples, action_dim]
        self._action_diff_buffer.pow_(2)
        torch.sum(self._action_diff_buffer, dim=2, out=self._smoothness_penalty_buffer)  # Sum over action_dim
        smoothness_penalty_sum = torch.sum(self._smoothness_penalty_buffer, dim=0, keepdim=True).T  # [num_samples, 1]
        
        # Combine penalties in pre-allocated buffer
        torch.add(ref_penalty_sum, smoothness_penalty_sum, out=self._total_penalty_buffer)
        self._total_penalty_buffer.mul_(smoothness_weight)
        
        # Combine base value with penalties (in-place)
        value_buffer.sub_(self._total_penalty_buffer)
        
        return value_buffer

    def _estimate_cost_inplace(self, z: torch.Tensor, actions: torch.Tensor, h: torch.Tensor, value_buffer: torch.Tensor) -> torch.Tensor:
        """
        Estimate cumulative Q-value in-place.
        """
        num_samples = z.shape[0]
        
        self._G_buffer.zero_()  # Cumulative return
        self._termination_buffer.zero_()
        self._discount_factor_buffer.fill_(1.0)
        
        G = self._G_buffer
        termination = self._termination_buffer
        discount_factor = self._discount_factor_buffer
    
        h_roll = h.repeat(num_samples, 1)
        z_roll = z.clone()
        
        for t in range(self.horizon):
            action_t = actions[t] 
            h_roll = self.model.imagine_step(h_roll, z_roll, action_t)
            z_pred, z_pred_logstd = self.model.dynamic_encoder(h_roll)
            z_roll = z_pred
            
            # Predict reward and termination
            # reward_pred, reward_logstd = self.model.decode_reward(h_roll, z_roll, action_t) # Hang: for ablation and comparison
            termination_pred = self.model.decode_termination(h_roll, z_roll)
            qvalue_pred, qvalue_logstd = self.model.qvalue_decoder(h_roll, z_roll, action_t)
            
            qvalue_pred.squeeze_(-1)
            self._qvalue_pred_buffer.copy_(qvalue_pred)
            # reward_pred.squeeze_(-1)
            # self._reward_pred_buffer.copy_(reward_pred)

            torch.sub(1, termination.squeeze(-1), out=self._not_terminated_buffer)
            
            # Cost
            torch.mul(discount_factor.squeeze(-1), self._not_terminated_buffer, out=self._not_terminated_buffer)
            self._not_terminated_buffer.mul_(self._qvalue_pred_buffer)
            G.squeeze(-1).add_(self._not_terminated_buffer)            
            # Discount
            discount_factor.mul_(self._discount)
            
            termination_mask = (termination_pred > 0.99).float()
            termination.add_(termination_mask)
            termination.clamp_(max=1.0)
        
        value_buffer.copy_(G)
        return G
    


def load_world_model(config: Config, obs_dim: int, ext_obs_dim: Tuple[int, int], 
                    action_dim: int, device: str = 'cuda') -> EgoWorldModel:
    """Load and initialize world model from configuration and checkpoint."""
    
    # Create model with config parameters
    model = EgoWorldModel(
        num_actor_obs=obs_dim,
        num_critic_obs=obs_dim,
        num_actions=action_dim,
        num_ext_obs=list(ext_obs_dim),
        recurrent_latent_dims=config.get('model.recurrent_latent_dims', 256),
        obs_encoder_output_dimss=config.get('model.obs_encoder_output_dims', 128),
        gru_hidden_dim=config.get('model.gru_hidden_dim', 256),
        obs_encoder_hidden_dims=config.get('model.obs_encoder_hidden_dims', [512, 256, 256]),
        obs_predictor_hidden_dims=config.get('model.obs_predictor_hidden_dims', [512, 256, 256]),
        reward_decoder_hidden_dims=config.get('model.reward_decoder_hidden_dims', [256, 128, 64]),
        reward_decoder_output_dim=2,  # Gaussian
        q_decoder_hidden_dims=config.get('model.q_decoder_hidden_dims', [256, 128, 64]),
        q_decoder_output_dim= 2, # Gaussian
        termination_decoder_hidden_dims=config.get('model.termination_decoder_hidden_dims', [256, 128, 64]),
        termination_decoder_output_dim=1,  # Bernoulli
        obs_decoder_hidden_dims=config.get('model.obs_decoder_hidden_dims', [256, 512, 512]),
    ).to(device)
    model.eval()
    model = torch.jit.script(model)
    
    
    # Load trained weights
    model_path = config.get('model.checkpoint_path', 'wm_logs/best_world_model.pt')
    if os.path.exists(model_path):
        print(f"Loading world model from: {model_path}")
        state_dict = torch.load(model_path, map_location=device, weights_only=True)['model_state_dict']
        model.load_state_dict(state_dict)
        print("World model loaded successfully!")
    else:
        print(f"ERROR: Model checkpoint not found at {model_path}")
        quit()
    
    model.eval()
    return model


parser = argparse.ArgumentParser(description="Play with trained world model using SMPC (Sampling MPC) controller.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--config", type=str, default="ego_vcp/scripts/play_wm_config.yaml", 
                    help="Path to world model configuration file")
parser.add_argument("--model_path", type=str, default=None, 
                    help="Path to trained world model checkpoint (overrides config)")
parser.add_argument("--test", action="store_true", help="Enable test mode to close obj randomization")

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

from ego_vcp.envs import *  # noqa:F401, F403
from ego_vcp.utils.cli_args import update_rsl_rl_cfg


def play():
    # Load configuration
    wm_config = load_config(args_cli.config)
    print(f"Loaded world model config from: {args_cli.config}")

    if args_cli.model_path is not None:
        wm_config.set('model.checkpoint_path', args_cli.model_path)
        print(f"Using model path from command line: {args_cli.model_path}")

    # Get environment configuration
    env_class_name = args_cli.task
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)

    if wm_config.get('environment.disable_noise', True):
        env_cfg.noise.add_noise = False
    if wm_config.get('environment.disable_domain_randomization', True):
        env_cfg.domain_rand.events.push_robot = None
        env_cfg.domain_rand.events.reset_robot_joints = None
    
    env_cfg.scene.max_episode_length_s = wm_config.get('environment.max_episode_length_s', 40.0)
    env_cfg.scene.num_envs = wm_config.get('environment.num_envs', 1)
    env_cfg.scene.env_spacing = wm_config.get('environment.env_spacing', 5.0)
    if args_cli.test:
        env_cfg.scene.test = True
    env_cfg.commands.rel_standing_envs = 0.0
    env_cfg.scene.height_scanner.drift_range = (0.0, 0.0)

    try:
        env_cfg.scene.curri_wall_push_scale = 1.0
    except AttributeError:
        print("Warning: curri_wall_push_scale attribute not found in env_cfg.scene")

    if env_cfg.scene.terrain_generator is not None:
        terrain_config = wm_config.get('environment.terrain', {})
        env_cfg.scene.terrain_generator.num_rows = terrain_config.get('num_rows', 5)
        env_cfg.scene.terrain_generator.num_cols = terrain_config.get('num_cols', 5)
        env_cfg.scene.terrain_generator.curriculum = terrain_config.get('curriculum', False)
        env_cfg.scene.terrain_generator.difficulty_range = tuple(terrain_config.get('difficulty_range', [0.4, 0.4]))

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    try:
        chosen_seed = agent_cfg.seed
        if chosen_seed == -1:
            chosen_seed = int(np.random.randint(0, 2**31 - 1))
            print(f"Seed is -1, using randomly generated seed: {chosen_seed}")
            agent_cfg.seed = chosen_seed
        env_cfg.scene.seed = chosen_seed
    except AttributeError:
        print("Warning: seed attribute not found in env_cfg.scene")
        quit()

    env_class = task_registry.get_task_class(env_class_name)
    env = env_class(env_cfg, args_cli.headless)

    current_obs,_,current_ext_obs = env.compute_current_observations()
    obs_dim = current_obs.shape[-1]
    ext_obs_dim = (wm_config.get('model.image_height', 48), wm_config.get('model.image_width', 64))
    action_dim = env.num_actions

    print(f"Environment dimensions:")
    print(f"  - Observation dim: {obs_dim}")
    print(f"  - External obs dim: {ext_obs_dim}")
    print(f"  - Action dim: {action_dim}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    world_model = load_world_model(wm_config, obs_dim, ext_obs_dim, action_dim, device)

    smpc_controller = SMPCController(
        world_model=world_model,
        action_dim=action_dim,
        horizon=wm_config.get('smpc.horizon', 10),
        num_samples=wm_config.get('smpc.num_samples', 1000),
        num_elites=wm_config.get('smpc.num_elites', 64),
        temperature=wm_config.get('smpc.temperature', 1.0),
        max_std=wm_config.get('smpc.max_std', 10.0),
        min_std=wm_config.get('smpc.min_std', 0.1),
        iterations=wm_config.get('smpc.iterations', 3),
        smoothness_weight=wm_config.get('smpc.smoothness_weight', 0.01),
        device=device
    )

    current_obs,_,current_ext_obs = env.compute_current_observations()
    while simulation_app.is_running():
        with torch.inference_mode():
            # Plan actions using Sampling MPC
            actions = smpc_controller._plan(current_obs, current_ext_obs)
            
            # Step
            _, _, _, _ = env.step(actions)
            current_obs,_,current_ext_obs = env.compute_current_observations()
            smpc_controller.step_count += 1

            if wm_config.get('evaluate.enabled', False) and smpc_controller.step_count >= wm_config.get('evaluate.steps', 150):
                print("Evaluation finished")
                break



if __name__ == "__main__":
    play()
    time.sleep(1) 
    os._exit(0) 
    simulation_app.close()
