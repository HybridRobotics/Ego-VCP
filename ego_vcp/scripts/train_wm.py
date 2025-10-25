'''
Hang: Train the world model
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import os
import glob
import argparse
import yaml
import random
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
import wandb
from datetime import datetime
from dataclasses import dataclass
import time

# Import world model
from rsl_rl.modules.ego_world_model import EgoWorldModel, gaussian_kl
from ego_vcp.utils.git_log import store_full_git_diff


@dataclass
class Config:
    """Configuration class for world model training."""
    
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


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class WorldModelDataset(Dataset):
    """
    Memory-efficient dataset for world-model training.
    """

    def __init__(self, data_dir: str, sequence_length: int = 24):
        super().__init__()
        self.sequence_length = sequence_length

        self.files_meta: List[Dict[str, Any]] = []
        self.index_map: List[Tuple[int, int]] = []
        self.index_to_checkpoint: List[int] = []
        self.checkpoint_info: Dict[int, Dict[str, Any]] = {}

        npz_files = sorted(glob.glob(os.path.join(data_dir, "checkpoint_*.npz")))
        print(f"[WorldModelDataset] Found {len(npz_files)} npz files")

        for file_idx, npz_file in enumerate(npz_files):
            checkpoint_num = int(npz_file.split("checkpoint_")[-1].split("_data")[0])

            data = np.load(npz_file, mmap_mode='r')
            obs_arr   = data['obs']        # [N_seg, B, T, obs_dim]
            ext_arr   = data['ext_obs']    # [N_seg, B, T, H, W]
            act_arr   = data['action']     # [N_seg, B, T, act_dim]
            rew_arr   = data['reward']     # [N_seg, B, T]
            done_arr  = data['done']       # [N_seg, B, T]

            n_segments, batch_size, traj_len = obs_arr.shape[:3]
            n_trajectories = n_segments * batch_size

            self.files_meta.append(dict(
                checkpoint=checkpoint_num,
                obs=obs_arr,
                ext_obs=ext_arr,
                action=act_arr,
                reward=rew_arr,
                done=done_arr,
                n_segments=n_segments,
                batch_size=batch_size,
                traj_len=traj_len,
            ))

            for local_idx in range(n_trajectories):
                self.index_map.append((file_idx, local_idx))
                self.index_to_checkpoint.append(checkpoint_num)

            rew_scaled = rew_arr
            self.checkpoint_info[checkpoint_num] = dict(
                reward_mean=float(np.mean(rew_scaled)),
                reward_std=float(np.std(rew_scaled)),
                n_trajectories=n_trajectories,
            )

        print(f"[WorldModelDataset] Total trajectories: {len(self.index_map)}")
        if self.files_meta:
            sample_meta = self.files_meta[0]
            self.obs_dim = sample_meta['obs'].shape[-1]
            h, w = sample_meta['ext_obs'].shape[-2:]
            self.ext_obs_dim = h * w
            self.action_dim = sample_meta['action'].shape[-1]
            print(f"[WorldModelDataset] Dims – obs: {self.obs_dim}, ext_obs: {self.ext_obs_dim}, action: {self.action_dim}")

    # ------- internal helpers -------
    def _slice_trajectory(self, meta: Dict[str, Any], local_idx: int):
        """Return numpy *views* for a single trajectory inside one file."""
        B = meta['batch_size']
        seg_idx = local_idx // B
        batch_idx = local_idx % B
        slc = (seg_idx, batch_idx)

        obs     = meta['obs'][slc]
        ext_obs = meta['ext_obs'][slc].reshape(meta['traj_len'], -1)
        action  = meta['action'][slc]
        reward  = meta['reward'][slc]
        done    = meta['done'][slc]
        return obs, ext_obs, action, reward, done

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int):
        file_idx, local_idx = self.index_map[idx]
        meta = self.files_meta[file_idx]
        obs, ext_obs, action, reward, done = self._slice_trajectory(meta, local_idx)

        return {
            'obs':      torch.from_numpy(obs).float(),
            'ext_obs':  torch.from_numpy(ext_obs).float(),
            'action':   torch.from_numpy(action).float(),
            'reward':   torch.from_numpy(reward).float()*30,
            'done':     torch.from_numpy(done).float(),
        }

    def get_checkpoint_indices(self, checkpoint_num: int) -> List[int]:
        return [i for i, cp in enumerate(self.index_to_checkpoint) if cp == checkpoint_num]

    def get_available_checkpoints(self) -> List[int]:
        return sorted(self.checkpoint_info.keys())



class InMemoryDataset(Dataset):
    """Materialise all samples from *base_ds* into memory exactly once."""

    def __init__(self, base_ds: Dataset):
        self.samples = [base_ds[i] for i in range(len(base_ds))]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def create_dataloaders(data_dir: str, batch_size: int = 32,
                       train_ratio: float = 0.8, shuffle: bool = True,
                       num_workers: int = 4, val_in_memory: bool = True,
                       sequence_length: int = 24
                       ) -> Tuple[DataLoader, DataLoader, WorldModelDataset]:
    """Create train/validation dataloaders with a memory-mapped dataset."""

    dataset = WorldModelDataset(data_dir, sequence_length=sequence_length)

    train_size = int(train_ratio * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    if val_in_memory:
        val_dataset = InMemoryDataset(val_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )

    return train_loader, val_loader, dataset


class WorldModelTrainer:
    """
    Trainer for the world model using teacher-forcing updates.
    
    Teacher forcing: Use ground truth states to predict next states.
    """
    
    def __init__(self, model: EgoWorldModel, device: str = 'cuda', latent_pretrain_epoch: int = 200):
        self.model = model.to(device)
        self.device = device
        self.latent_pretrain_epoch = latent_pretrain_epoch
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=1e-4, 
            weight_decay=1e-5
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=1000, eta_min=1e-6
        )
    
    def teacher_forcing_loss(self, batch: Dict[str, torch.Tensor], epoch: int = 0) -> Dict[str, torch.Tensor]:
        """
        Hang: Implement teacher forcing loss calculation\
        
        """
        obs = batch['obs'].to(self.device)
        ext_obs = batch['ext_obs'].to(self.device)
        actions = batch['action'].to(self.device)
        rewards = batch['reward'].to(self.device)
        dones = batch['done'].to(self.device)
        
        B, T = obs.shape[:2]
        
        # Initialize recurrent state
        h = torch.zeros(B, self.model.sequence_model.recurrent_latent_dim).to(self.device)
        
        losses = defaultdict(float)
        stats = defaultdict(float)
        n_steps = 0
        
        # Process sequence step by step (teacher forcing)
        for t in range(T//2 - 1):

            obs_t = obs[:, t]
            ext_obs_t = ext_obs[:, t]
            action_t = actions[:, t]
            
            obs_next = obs[:, t + 1]
            ext_obs_next = ext_obs[:, t + 1]
            action_next = actions[:, t + 1]
            reward_t = rewards[:, t]
            done_t = dones[:, t]

            # Hang: get GT Q value 
            B, T = rewards.shape
            K = T // 2
            discounts = (0.99 ** torch.arange(K, device=rewards.device).float()).view(1, K)
            r_segment = rewards[:, t:t+K]
            done_segment = dones[:, t:t+K].float()
            done_cumsum = torch.cumsum(done_segment, dim=1)
            mask = (done_cumsum == 0).float()
            mask[:, 0] = 1.0
            Q_t = (r_segment * discounts * mask).sum(dim=1)

            # Update recurrent state
            if t == 0:
                h = torch.zeros(B, self.model.sequence_model.recurrent_latent_dim).to(self.device)
            else:
                h = self.model.imagine_step(h, last_z_t, last_action_t) * (1 - last_done_t.unsqueeze(-1))

            # Reset h if done
            h = h * (1 - done_t.unsqueeze(-1))

            # Uniform distribution from (-1, 1)
            random_action = torch.rand_like(action_t) * 3 - 1

            # Encode current observation
            z_t, z_t_logstd = self.model.encode_obs(obs_t, ext_obs_t.view(B, -1), h)
            z_t_sample = z_t + torch.randn_like(z_t) * torch.exp(z_t_logstd)
            
            # Predict observation latent (for consistency loss)
            z_t_pred, z_t_pred_logstd = self.model.dynamic_encoder(h)
            
            # Predict reward t and termination t
            reward_pred, reward_logstd = self.model.decode_reward(h, z_t_sample, action_t)
            reward_pred_random, _ = self.model.decode_reward(h, z_t_sample, random_action)
            termination_pred = self.model.decode_termination(h, z_t_sample)

            # Predict Q value
            qvalue_pred, qvalue_logstd = self.model.qvalue_decoder(h, z_t_sample, action_t)
            qvalue_random, _ = self.model.qvalue_decoder(h, z_t_sample, random_action)
            
            # If using TD Q loss, compute target Q value following TDMPC
            # with torch.no_grad():
            #     h_next = self.model.imagine_step(h, z_t, action_t)
            #     z_next, _ = self.model.encode_obs(obs_next, ext_obs_next.view(B, -1), h_next)
            #     q_next,_ = self.model.qtarget_decoder(h_next, z_next, action_next)
            #     target = reward_t.unsqueeze(-1) + 0.99 * (1.0 - done_t.unsqueeze(-1)) * q_next 
            # q_loss = F.mse_loss(qvalue_pred, target) # TD Q loss           

            # Skip Q value training for first latent_pretrain_epoch epochs
            if epoch < self.latent_pretrain_epoch:
                q_loss = torch.tensor(0.0, device=self.device)
            else:
                q_loss = F.mse_loss(qvalue_pred, Q_t.unsqueeze(-1)) # MC Q loss
            
            # Predict obs t
            obs_t_pred, obs_t_logstd, ext_t_next_pred, ext_obs_t_logstd = self.model.decode_observation(h, z_t_sample)

            # Observation NLL loss
            obs_dist      = torch.distributions.Normal(obs_t_pred, torch.exp(obs_t_logstd))
            ext_obs_dist  = torch.distributions.Normal(ext_t_next_pred, torch.exp(ext_obs_t_logstd))
            obs_ll        = obs_dist.log_prob(obs_t).sum(-1)          # [B]
            ext_obs_ll    = ext_obs_dist.log_prob(ext_obs_t.view(B,-1)).sum(-1)

            if t == 0 or epoch < self.latent_pretrain_epoch:
                rew_loss = torch.tensor(0.0, device=self.device)
                term_ll = torch.tensor(0.0, device=self.device)
            else:
                # reward NLL LOSS
                rew_loss = F.mse_loss(reward_pred, reward_t.unsqueeze(-1))

                # termination BCE LOSS
                term_ll  = -(F.binary_cross_entropy(
                                termination_pred.squeeze(-1),
                                last_done_t.float(),
                                reduction='none'))    
 
            L_obs = -(obs_ll/obs_t.shape[-1]).mean()
            L_ext_obs = -(ext_obs_ll/ext_obs_t.shape[-1]).mean()
            L_rew = rew_loss.mean()
            L_q = q_loss.mean()
            L_term = -term_ll.mean()

            # JEPA LOSS:
            kl_dyn = gaussian_kl(
                z_t.detach(), z_t_logstd.detach(),
                z_t_pred,     z_t_pred_logstd)
            L_dyn = kl_dyn.mean()
            # L_dyn = torch.clamp(kl_dyn.mean(), min=0.3)

            kl_rep = gaussian_kl(
                z_t,     z_t_logstd,
                z_t_pred.detach(), z_t_pred_logstd.detach()
            )
            L_rep = kl_rep.mean()
            # L_rep = torch.clamp(kl_rep.mean(), min=0.3)


            losses['obs'] += L_obs
            losses['ext_obs'] += L_ext_obs
            losses['reward'] += L_rew/50
            losses['termination'] += L_term
            losses['kl_dyn'] += L_dyn
            losses['kl_rep'] += L_rep
            losses['q'] += L_q/50
            n_steps += 1
            stats['obs_std'] += torch.exp(obs_t_logstd).mean().detach().item()
            stats['ext_obs_std'] += torch.exp(ext_obs_t_logstd).mean().detach().item()
            stats['reward_std'] += torch.exp(reward_logstd).mean().detach().item()
            stats['z_std'] += torch.exp(z_t_logstd).mean().detach().item()
            stats['z_pred_std'] += torch.exp(z_t_pred_logstd).mean().detach().item()
            stats['q_std'] += torch.exp(qvalue_logstd).mean().detach().item()

            last_z_t = z_t
            last_action_t = action_t
            last_done_t = done_t
            last_reward_t = reward_t

            # if environment is terminated, clear the recurrent state
            h = h * (1 - last_done_t.unsqueeze(-1))
        
        avg_losses = {k: v / n_steps for k, v in losses.items()}
        avg_stats = {k: v / n_steps for k, v in stats.items()}

        L_pred = (avg_losses['obs'] +
                avg_losses['ext_obs'] +
                avg_losses['reward'] +
                avg_losses['termination'])

        total_loss = L_pred + avg_losses['kl_dyn']*0.001 + avg_losses['kl_rep']*0.0001 + avg_losses['q']

        avg_losses['pred']  = L_pred
        avg_losses['total'] = total_loss
        
        result = {**avg_losses, **avg_stats}
        return result

    def train_step(self, batch: Dict[str, torch.Tensor], epoch: int = 0) -> Dict[str, float]:
        """Single training step (teacher forcing only)."""
        self.model.train()
        self.optimizer.zero_grad()

        losses = self.teacher_forcing_loss(batch, epoch=epoch)
        
        losses['total'].backward()
        
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        return {k: v.item() if hasattr(v, 'item') else v for k, v in losses.items()}
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validation step."""
        self.model.eval()
        val_losses = defaultdict(list)
        
        with torch.no_grad():
            for batch in val_loader:
                losses = self.teacher_forcing_loss(batch, epoch=999)
                
                for k, v in losses.items():
                    val_losses[k].append(v.item() if hasattr(v, 'item') else v)
        
        return {k: float(np.mean(v)) for k, v in val_losses.items()}
    
def create_trainer_from_config(model: EgoWorldModel, config: Config) -> WorldModelTrainer:
    """Create trainer with configuration."""
    trainer = WorldModelTrainer(
        model, 
        device=config.get('training.device', 'cuda'),
        latent_pretrain_epoch=config.get('training.latent_pretrain_epoch', 20)
    )
    
    optimizer_config = config.get('optimizer', {})
    if optimizer_config.get('name') == 'AdamW':
        trainer.optimizer = torch.optim.AdamW(
            trainer.model.parameters(),
            lr=optimizer_config.get('lr', 1e-4),
            weight_decay=optimizer_config.get('weight_decay', 1e-5),
            betas=optimizer_config.get('betas', [0.9, 0.999]),
            eps=optimizer_config.get('eps', 1e-8)
        )
    
    scheduler_config = config.get('scheduler', {})
    if scheduler_config.get('name') == 'CosineAnnealingLR':
        trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            trainer.optimizer,
            T_max=int(scheduler_config.get('T_max', 1000)),
            eta_min=float(scheduler_config.get('eta_min', 1e-6))
        )
    
    return trainer
def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train World Model')
    parser.add_argument('--config', type=str, default='ego_vcp/scripts/train_wm_config.yaml',
                        help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, default=None, 
                        help='Directory containing training data (overrides config)')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size (overrides config)')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs (overrides config)')
    parser.add_argument('--device', type=str, default=None, help='Device to use (overrides config)')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate (overrides config)')
    parser.add_argument('--wandb_disabled', action='store_true', help='Disable wandb logging')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    print(f"Loaded configuration from {args.config}")
    
    if args.data_dir is not None:
        config.set('data.data_dir', args.data_dir)
    if args.batch_size is not None:
        config.set('dataloader.batch_size', args.batch_size)
    if args.epochs is not None:
        config.set('training.epochs', args.epochs)
    if args.device is not None:
        config.set('training.device', args.device)
    if args.lr is not None:
        config.set('optimizer.lr', args.lr)
    if args.wandb_disabled:
        config.set('logging.wandb.enabled', False)
    
    seed = config.get('seed', 42)
    if seed != -1:
        set_seed(seed)
        print(f"Set random seed to {seed}")
    
    # Create data loaders
    train_loader, val_loader, dataset = create_dataloaders(
        data_dir=config.get('data.data_dir'),
        batch_size=config.get('dataloader.batch_size', 32),
        train_ratio=config.get('data.train_ratio', 0.8),
        shuffle=config.get('dataloader.shuffle', True),
        num_workers=config.get('dataloader.num_workers', 4),
        val_in_memory=config.get('dataloader.val_in_memory', True),
        sequence_length=config.get('data.sequence_length', 24)
    )

    print("\n")
    print("=" * 60)
    print(f"Training on {len(train_loader.dataset)} samples")
    print(f"Validation on {len(val_loader.dataset)} samples")
    
    sample_batch = next(iter(train_loader))
    obs_dim = sample_batch['obs'].shape[-1]
    ext_obs_shape = sample_batch['ext_obs'].shape[-1]
    action_dim = sample_batch['action'].shape[-1]
    
    ext_obs_h = config.get('model.image_height', 48)
    ext_obs_w = config.get('model.image_width', 64)
    
    print(f"Data dims: obs={obs_dim}, ext_obs={ext_obs_h}x{ext_obs_w}, action={action_dim}")
    print("=" * 60,"\n")
    
    mode_name = 'teacher_forcing'
    
    # Create model
    model = EgoWorldModel(
        num_actor_obs=obs_dim,
        num_critic_obs=obs_dim,  # HANG: Not used but required
        num_actions=action_dim,
        num_ext_obs=[ext_obs_h, ext_obs_w],
        recurrent_latent_dims=config.get('model.recurrent_latent_dims', 256),
        obs_encoder_output_dimss=config.get('model.obs_encoder_output_dims', 128),
        gru_hidden_dim=config.get('model.gru_hidden_dim', 512),
        obs_encoder_hidden_dims=config.get('model.obs_encoder_hidden_dims', [512, 256, 256]),
        obs_predictor_hidden_dims=config.get('model.obs_predictor_hidden_dims', [512, 256, 256]),
        reward_decoder_hidden_dims=config.get('model.reward_decoder_hidden_dims', [256, 128, 64]),
        reward_decoder_output_dim= 2, # Gaussian
        q_decoder_hidden_dims=config.get('model.q_decoder_hidden_dims', [256, 128, 64]),
        q_decoder_output_dim= 2, # Gaussian
        termination_decoder_hidden_dims=config.get('model.termination_decoder_hidden_dims', [256, 128, 64]),
        termination_decoder_output_dim= 1, # Benoulli
        obs_decoder_hidden_dims=config.get('model.obs_decoder_hidden_dims', [256, 512, 512]),
    ).to(config.get('training.device', 'cuda:0'))

    # Create trainer
    trainer = create_trainer_from_config(model, config)

    time_str = datetime.now().strftime('%Y%m%d_%H%M%S')

    if config.get('logging.wandb.enabled', True):
        wandb_config = config.get('logging.wandb', {})
        wandb.init(
            project=config.get('logging.project_name', 'world-model-training'),
            config=config.to_dict(),
            name=f"wm_{mode_name}_{time_str}",
            entity=wandb_config.get('entity'),
            tags=wandb_config.get('tags', []),
            notes=wandb_config.get('notes', '')
        )
    
    epochs = config.get('training.epochs', 100)
    log_interval = config.get('logging.log_interval', 10)
    save_interval = config.get('logging.save_interval', 20)
    tau = config.get('model.tau', 0.005)
    
    os.makedirs('wm_logs/'+time_str, exist_ok=True)
    git_diff_paths = store_full_git_diff(logdir='wm_logs/' + time_str, repositories=['./', '../'])
    for path in git_diff_paths:
        if config.get('logging.wandb.enabled', True):
            wandb.save(path, base_path=os.path.dirname(path))
    
    
    for epoch in range(epochs):

        train_losses = defaultdict(list)

        for batch_idx, batch in enumerate(train_loader):
            losses = trainer.train_step(batch, epoch=epoch)

            with torch.no_grad():
                for p, p_t in zip(model.qvalue_decoder.parameters(), model.qtarget_decoder.parameters()):
                    p_t.data.mul_(1 - tau).add_(tau * p.data)
            
            for k, v in losses.items():
                train_losses[k].append(v)
        
        val_losses = trainer.validate(val_loader)

        trainer.scheduler.step()
        
        # Logging
        train_loss_avg = {k: np.mean(v) for k, v in train_losses.items()}
        if config.get('logging.wandb.enabled', True):
            log_dict = {
                'Train/epoch': epoch,
                'Train/loss': train_loss_avg['total'].item(),
                'Train/loss_obs': train_loss_avg['obs'].item(),
                'Train/loss_ext_obs': train_loss_avg['ext_obs'].item(),
                'Train/loss_Q_value': train_loss_avg['q'].item(),
                'Train/loss_reward': train_loss_avg['reward'].item(),
                'Train/loss_termination': train_loss_avg['termination'].item(),
                'Train/loss_kl_dyn': train_loss_avg['kl_dyn'].item(),
                'Train/loss_kl_rep': train_loss_avg['kl_rep'].item(),
                 # Validation logs
                'Val/loss': val_losses['total'],
                'Val/loss_Q_value': val_losses['q'],
                'Val/loss_reward': val_losses['reward'],
                'Val/loss_obs': val_losses['obs'],
                'Val/loss_ext_obs': val_losses['ext_obs'],
                'Val/loss_termination': val_losses['termination'],
                'Val/loss_kl_dyn': val_losses['kl_dyn'],
                'Val/loss_kl_rep': val_losses['kl_rep'],
                'lr': trainer.optimizer.param_groups[0]['lr'],
                # LogStd monitoring
                'LogStd/obs_std': train_loss_avg.get('obs_std', 0.0),
                'LogStd/ext_obs_std': train_loss_avg.get('ext_obs_std', 0.0),
                'LogStd/reward_std': train_loss_avg.get('reward_std', 0.0),
                'LogStd/z_std': train_loss_avg.get('z_std', 0.0),
                'LogStd/z_pred_std': train_loss_avg.get('z_pred_std', 0.0),
                **{f'train_{k}': v for k, v in train_loss_avg.items()},
                **{f'val_{k}': v for k, v in val_losses.items()},
            }
            
            wandb.log(log_dict)
        
        print(f"Epoch {epoch}: Train Loss: {train_loss_avg['total']:.4f}, "
              f"Val Loss: {val_losses['total']:.4f}")

        if epoch % save_interval == 0:
            save_dict = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'scheduler_state_dict': trainer.scheduler.state_dict(),
                'epoch': epoch,
            }
            torch.save(save_dict, f'wm_logs/{time_str}/world_model_epoch_{epoch}.pt')
    
    print("Training completed!")

    if config.get('logging.wandb.enabled', True):
        wandb.finish()


if __name__ == "__main__":
    main()
    time.sleep(1) 
    os._exit(0) 
