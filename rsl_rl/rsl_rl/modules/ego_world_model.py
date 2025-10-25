# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

from rsl_rl.modules.normalizer import EmpiricalNormalization
from rsl_rl.utils import layers
from rsl_rl.utils import init
from rsl_rl.utils import math
from tensordict.nn import TensorDictParams

class EgoWorldModel(nn.Module):
    """
    World model for prediction and rollout, based on data from prior PPO training.
    It includes:
        - SequenceModel: deterministic GRU for h_t
        - ObsEncoder: encode observation into latent z_t
        - DynamicEncoder: predict future z_{t+1} from h_t
        - RewardDecoder: predict reward distribution
        - TerminationDecoder: predict whether episode ends
        - ObsDecoder: reconstruct observation
    """

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,  # unused, kept for compatibility
        num_actions,
        num_ext_obs,  # list[int, int]
        recurrent_latent_dims=256,
        obs_encoder_output_dimss=128,
        # Architecture parameters for sub-modules
        gru_hidden_dim=512,
        obs_encoder_hidden_dims=[512, 256, 256],
        obs_predictor_hidden_dims=[512, 256, 256],
        reward_decoder_hidden_dims=[256, 128, 64],
        reward_decoder_output_dim=2,
        q_decoder_hidden_dims=[256, 128, 64],
        q_decoder_output_dim=2,
        termination_decoder_hidden_dims=[256, 128, 64],
        termination_decoder_output_dim=1,
        obs_decoder_hidden_dims=[256, 512, 512],
        **kwargs,
    ):
        super().__init__()

        # Submodules
        self.sequence_model = SequenceModel(
            action_dim=num_actions,
            obs_encoder_output_dims=obs_encoder_output_dimss,
            recurrent_latent_dim=recurrent_latent_dims,
            gru_hidden_dim=gru_hidden_dim,
        )

        self.obs_encoder = ObsEncoder(
            num_actor_obs=num_actor_obs,
            num_ext_obs=num_ext_obs,
            obs_encoder_hidden_dims=obs_encoder_hidden_dims,
            obs_encoder_output_dims=obs_encoder_output_dimss,
            recurrent_latent_dims=recurrent_latent_dims,
        )

        self.dynamic_encoder = DynamicEncoder(
            num_actor_obs=num_actor_obs,
            num_ext_obs=num_ext_obs,
            obs_predictor_hidden_dims=obs_predictor_hidden_dims,
            obs_encoder_output_dims=obs_encoder_output_dimss,
            recurrent_latent_dims=recurrent_latent_dims,
        )

        self.reward_decoder = RewardDecoder(
            obs_encoder_output_dimss=obs_encoder_output_dimss,
            action_dim=num_actions,
            recurrent_latent_dims=recurrent_latent_dims,
            reward_decoder_hidden_dims=reward_decoder_hidden_dims,
            reward_decoder_output_dim=reward_decoder_output_dim,
        )

        self.termination_decoder = TerminationDecoder(
            obs_encoder_output_dimss=obs_encoder_output_dimss,
            recurrent_latent_dims=recurrent_latent_dims,
            termination_decoder_hidden_dims=termination_decoder_hidden_dims,
            termination_decoder_output_dim=termination_decoder_output_dim,
        )

        self.obs_decoder = ObsDecoder(
            num_actor_obs=num_actor_obs,
            num_ext_obs=num_ext_obs[0] * num_ext_obs[1],
            obs_encoder_output_dimss=obs_encoder_output_dimss,
            recurrent_latent_dims=recurrent_latent_dims,
            obs_decoder_hidden_dims=obs_decoder_hidden_dims,
        )

        self.qvalue_decoder = QvalueDecoder(
            num_actor_obs=num_actor_obs,
            num_ext_obs=num_ext_obs[0] * num_ext_obs[1],
            obs_encoder_output_dimss=obs_encoder_output_dimss,
            action_dim=num_actions,
            recurrent_latent_dims=recurrent_latent_dims,
            qvalue_decoder_hidden_dims=q_decoder_hidden_dims,
            qvalue_decoder_output_dim=q_decoder_output_dim,
        )

        self.qtarget_decoder = QvalueDecoder(
            num_actor_obs=num_actor_obs,
            num_ext_obs=num_ext_obs[0] * num_ext_obs[1],
            obs_encoder_output_dimss=obs_encoder_output_dimss,
            action_dim=num_actions,
            recurrent_latent_dims=recurrent_latent_dims,
            qvalue_decoder_hidden_dims=q_decoder_hidden_dims,
            qvalue_decoder_output_dim=q_decoder_output_dim,
        )

        self.qtarget_decoder.load_state_dict(self.qvalue_decoder.state_dict())

    @torch.jit.export
    def encode_obs(self, proprio_obs, ext_obs, recurrent_latent):
        return self.obs_encoder(proprio_obs, ext_obs, recurrent_latent)

    @torch.jit.export
    def imagine_step(self, previous_recurrent_latent, obs_latent, action):
        return self.sequence_model(previous_recurrent_latent, obs_latent, action)

    @torch.jit.export
    def decode_reward(self, recurrent_latent, obs_latent, action):
        return self.reward_decoder(recurrent_latent, obs_latent, action)

    @torch.jit.export
    def decode_termination(self, recurrent_latent, obs_latent):
        return self.termination_decoder(recurrent_latent, obs_latent)

    @torch.jit.export
    def decode_observation(self, recurrent_latent, obs_latent):
        return self.obs_decoder(recurrent_latent, obs_latent)

    def rollout(self, init_recurrent_latent, init_obs_latent, action_sequence):
        """
        Rollout the world model given an initial latent state and a sequence of actions.
        Return cumulative predicted reward and termination signal.
        """
        B = action_sequence.shape[0]
        H = action_sequence.shape[1]

        h = init_recurrent_latent
        z = init_obs_latent
        total_reward = torch.zeros(B, 1).to(h.device)
        not_done = torch.ones(B, 1).to(h.device)

        for t in range(H):
            a = action_sequence[:, t]
            h = self.imagine_step(h, z, a)
            z_mean, _ = self.dynamic_encoder(h)[:2]  # take mean, ignore std
            z = torch.cat(z_mean, dim=1)  # concatenate proprio + ext mean

            reward, _ = self.predict_reward(h, z)
            termination_prob = self.predict_termination(h, z)

            total_reward += reward * not_done
            not_done = not_done * (termination_prob < 0.5).float()  # mask terminated

        return total_reward

    def act_inference(self, observations):
        # Placeholder: fill in if you later integrate with policy
        raise NotImplementedError("act_inference not yet implemented")

    def act(self, observations, **kwargs):
        # Placeholder: fill in for interaction with real env
        raise NotImplementedError("act not yet implemented")


class SequenceModel(nn.Module):
    '''
    Deterministic sequence model
    h_t = f(h_{t-1}, z_{t-1}, a_{t-1})
    Distribution: deterministic (GRUCell)
    Input:
        - previous_recurrent_latent: [B, D]
        - previous_obs_latent: [B, Z]
        - previous_action: [B, A]
    Output:
        - recurrent_latent: [B, D]
    '''
    def __init__(self,
                 action_dim: int,             # a_t
                 obs_encoder_output_dims: int = 256,        # z_t
                 recurrent_latent_dim: int = 256,  # h_t
                 gru_hidden_dim: int = 512,
                 **kwargs):
        super().__init__()
        self.input_dim = obs_encoder_output_dims * 2 + action_dim
        self.recurrent_latent_dim = recurrent_latent_dim

        # input projection before GRU
        self.input_fc = nn.Sequential(
            nn.Linear(self.input_dim, gru_hidden_dim),
            nn.LayerNorm(gru_hidden_dim),
            nn.Mish()
        )

        # recurrent core
        self.gru = nn.GRUCell(input_size=gru_hidden_dim, hidden_size=recurrent_latent_dim)

    def forward(self, previous_recurrent_latent, obs_latent, action):
        # Concatenate z_{t-1} and a_{t-1}
        input_vec = torch.cat([obs_latent, action], dim=-1)

        # Project input
        input_embed = self.input_fc(input_vec)

        # GRU step
        recurrent_latent = self.gru(input_embed, previous_recurrent_latent)
        return recurrent_latent


class ObsEncoder(nn.Module):
    '''
    Encode the observation latent based on obs and recurrent latent
    Distribution: Gaussian
    Input:
        - recurrent_latent: [B, D]
    Output:
        - latent: [B, D]

    Why assume Gaussian distribution is because the observation is POMDP, we need std to represent the uncertainty of the observation about full state.
    '''  
    def __init__(self, num_actor_obs, 
                        num_ext_obs: list[int], # depth image [H, W]
                        obs_encoder_hidden_dims: list[int] = [512, 256, 256],
                        obs_encoder_output_dims: int = 128,
                        recurrent_latent_dims: int = 256,
                        **kwargs):
        super().__init__()
        self.num_actor_obs = num_actor_obs
        self.num_ext_obs = num_ext_obs
        self.obs_encoder_hidden_dims = obs_encoder_hidden_dims
        self.obs_encoder_output_dims = obs_encoder_output_dims
        # Define the heads for proprio
        self.obs_encoder_proprio_head = mlp(num_actor_obs+recurrent_latent_dims, obs_encoder_hidden_dims, obs_encoder_output_dims*2)
        
        # Define the CNN encoder for ext_obs (depth image)
        self.obs_encoder_ext_cnn = nn.Sequential(
            # first: 48x64 -> 12x16 (larger stride for more aggressive downsampling)
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=4, stride=4, padding=0),
            nn.ReLU(),
            # second: 12x16 -> 6x8
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            # use adaptive avg pool to force 6x8 to 4x4
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten() # flatten 4x4 feature map to 1D vector
        )
        
        # Final MLP for combining CNN features with recurrent_latent  
        self.obs_encoder_ext_head = mlp(32*4*4 + recurrent_latent_dims, [64, 64], obs_encoder_output_dims*2)

    def forward(self, proprio_obs, ext_obs, recurrent_latent):
        # encode the proprio observations
        proprio_obs, proprio_logstd = torch.chunk(self.obs_encoder_proprio_head(torch.cat([proprio_obs, recurrent_latent], dim=1)), 2, dim=-1)
        
        # encode the ext observations with CNN
        # ext_obs shape: (B, H, W) → (B, 1, H, W) for Conv2d
        ext_features = self.obs_encoder_ext_cnn(ext_obs.reshape(-1,1,48,64))  # → (B, 512)
        ext_obs, ext_logstd = torch.chunk(self.obs_encoder_ext_head(torch.cat([ext_features, recurrent_latent], dim=1)), 2, dim=-1)
        
        latent = torch.cat([proprio_obs, ext_obs], dim=1)
        latent_logstd = torch.cat([proprio_logstd, ext_logstd], dim=1)
        latent_logstd = latent_logstd.clamp(min=-4., max=0.)
        return latent, latent_logstd
        
class DynamicEncoder(nn.Module):
    '''
    Encode the observation latent based on only ht
    Distribution: Gaussian
    Input:
        - recurrent_latent: [B, D]
    Output:
        - mean: [B, D]
        - log_std: [B, D]
    '''  
    def __init__(self, num_actor_obs, 
                        num_ext_obs: list[int], # depth image [H, W]
                        obs_predictor_hidden_dims: list[int] = [512, 256, 256],
                        obs_encoder_output_dims: int = 128,
                        recurrent_latent_dims: int = 256,
                        **kwargs):
        super().__init__()
        self.obs_predictor_proprio_head = mlp(recurrent_latent_dims, obs_predictor_hidden_dims, obs_encoder_output_dims * 2)
        self.obs_predictor_ext_head = mlp(recurrent_latent_dims, obs_predictor_hidden_dims, obs_encoder_output_dims * 2)
    
    def forward(self, recurrent_latent):
        proprio_latent = self.obs_predictor_proprio_head(recurrent_latent)
        proprio_latent, proprio_log_std = torch.chunk(proprio_latent, 2, dim=-1)
        ext_latent = self.obs_predictor_ext_head(recurrent_latent)
        ext_latent, ext_log_std = torch.chunk(ext_latent, 2, dim=-1)
        latent = torch.cat([proprio_latent, ext_latent], dim=1)
        latent_logstd = torch.cat([proprio_log_std, ext_log_std], dim=1)
        latent_logstd = latent_logstd.clamp(min=-4., max=0.)
        return latent, latent_logstd

class RewardDecoder(nn.Module):
    def __init__(self,
                    obs_encoder_output_dimss,
                    action_dim,
                    recurrent_latent_dims,
                    reward_decoder_hidden_dims: list[int] = [256, 128, 64],
                    reward_decoder_output_dim: int = 2, # assume gaussian distribution
                    **kwargs):
        super().__init__()
        self.obs_encoder_output_dimss = obs_encoder_output_dimss
        self.recurrent_latent_dims = recurrent_latent_dims
        self.reward_decoder_head = mlp(obs_encoder_output_dimss * 2 + recurrent_latent_dims + action_dim, reward_decoder_hidden_dims, reward_decoder_output_dim)
    
    def forward(self, recurrent_latent, obs_latent, action):
        reward = self.reward_decoder_head(torch.cat([recurrent_latent, obs_latent, action], dim=1))
        reward, log_std = torch.chunk(reward, 2, dim=-1)
        # log_std = log_std.clamp(min=-4., max=0.)
        return reward, log_std

class QvalueDecoder(nn.Module):
    def __init__(self,
                    num_actor_obs,
                    num_ext_obs,
                    obs_encoder_output_dimss,
                    action_dim,
                    recurrent_latent_dims,
                    qvalue_decoder_hidden_dims: list[int] = [256, 128, 64],
                    qvalue_decoder_output_dim: int = 2, # assume gaussian distribution
                    **kwargs):
        super().__init__()
        self.obs_encoder_output_dimss = obs_encoder_output_dimss
        self.recurrent_latent_dims = recurrent_latent_dims
        self.qvalue_decoder_head = mlp(recurrent_latent_dims + obs_encoder_output_dimss*2 + action_dim, qvalue_decoder_hidden_dims, qvalue_decoder_output_dim)
    
    def forward(self, recurrent_latent, obs_latent, action):
        qvalue = self.qvalue_decoder_head(torch.cat([recurrent_latent, obs_latent, action], dim=1))
        qvalue, log_std = torch.chunk(qvalue, 2, dim=-1)
        # log_std = log_std.clamp(min=-4., max=0.)
        return qvalue, log_std

class TerminationDecoder(nn.Module):
    '''
    Decide whether the episode should be terminated after executing the action
    Distribution: Bernoulli
    Input:
        - recurrent_latent: [B, D]
        - obs_latent: [B, D]
    Output:
        - mean: [B, 1]
    '''
    def __init__(self,
                    obs_encoder_output_dimss,
                    recurrent_latent_dims,
                    termination_decoder_hidden_dims: list[int] = [256, 128, 64],
                    termination_decoder_output_dim: int = 1, # assume bernoulli distribution
                    **kwargs):
        super().__init__()
        self.obs_encoder_output_dimss = obs_encoder_output_dimss
        self.recurrent_latent_dims = recurrent_latent_dims
        self.termination_decoder_head = mlp(obs_encoder_output_dimss * 2 + recurrent_latent_dims, termination_decoder_hidden_dims, termination_decoder_output_dim, act=nn.Sigmoid())

    def forward(self, recurrent_latent, obs_latent):
        return self.termination_decoder_head(torch.cat([recurrent_latent, obs_latent], dim=1))

class ObsDecoder(nn.Module):
    '''
    Decode the next observation
    Distribution: Gaussian
    Input:
        - recurrent_latent: [B, D]
        - obs_latent: [B, D]
    Output:
        - mean: [B, D]
        - log_std: [B, D]
    '''  
    def __init__(self,
                    num_actor_obs,
                    num_ext_obs,
                    obs_encoder_output_dimss,
                    recurrent_latent_dims,
                    obs_decoder_hidden_dims: list[int] = [256, 512, 512],
                    **kwargs):
        super().__init__()
        
        # Decoder for proprioceptive observations (still using MLP)
        self.obs_decoder_proprio_head = mlp(obs_encoder_output_dimss * 2 + recurrent_latent_dims, obs_decoder_hidden_dims, num_actor_obs * 2)
        
        # First project latent to feature map size
        self.obs_decoder_ext_projection = mlp(obs_encoder_output_dimss * 2 + recurrent_latent_dims, [256, 512], 32*4*4) 
        
        # Transpose CNN decoder to reconstruct 48x64 depth image
        self.decoder_backbone = nn.Sequential(
            # Reshape from 1D to 4x4x32 feature maps (will be done in forward)
            # first transpose: 4x4x32 -> 6x8x32 (upsample to match encoder's pre-pooling size)
            nn.ConvTranspose2d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=0),  # 4x4 -> 6x6
            nn.ReLU(),
            nn.Upsample(size=(6, 8), mode='bilinear', align_corners=False),  # 6x6 -> 6x8
            # second transpose: 6x8x32 -> 12x16x16
            nn.ConvTranspose2d(in_channels=32, out_channels=16, kernel_size=4, stride=2, padding=1),  # 6x8 -> 12x16
            nn.ReLU(),
        )

        # third transpose: 12x16x16 -> 48x64x1
        self.mean_head = nn.ConvTranspose2d(in_channels=16, out_channels=1, kernel_size=4, stride=4, padding=0) # 12x16 -> 48x64
        
        # third transpose: 12x16x16 -> 48x64x1
        self.logstd_head = nn.ConvTranspose2d(in_channels=16, out_channels=1, kernel_size=4, stride=4, padding=0) # 12x16 -> 48x64    
    def forward(self, recurrent_latent, obs_latent):
        # Decode proprioceptive observations
        proprio = self.obs_decoder_proprio_head(torch.cat([recurrent_latent, obs_latent], dim=1))
        proprio, proprio_log_std = torch.chunk(proprio, 2, dim=-1)
        proprio_log_std = torch.clamp(proprio_log_std, min=-4.0)
        
        # Decode external observations with transpose convolution
        ext_features = self.obs_decoder_ext_projection(torch.cat([recurrent_latent, obs_latent], dim=1))
        B = ext_features.shape[0]
        ext_features = ext_features.view(B, 32, 4, 4)
        
        # transpose convolution
        backbone_features = self.decoder_backbone(ext_features)
        
        # use independent heads to generate mean and logstd
        ext_mean = self.mean_head(backbone_features)  # -> (B, 1, 48,64)
        ext_logstd = self.logstd_head(backbone_features)  # -> (B, 1, 48,64)

        # resize to match 48x64 and flatten
        ext_mean = F.interpolate(ext_mean, size=(48, 64), mode='bilinear', align_corners=False)
        ext_logstd = F.interpolate(ext_logstd, size=(48, 64), mode='bilinear', align_corners=False)
        
        ext_mean = ext_mean.view(B, -1)
        ext_logstd = ext_logstd.view(B, -1)
        ext_logstd = torch.clamp(ext_logstd, min=-4.0)
        
        return proprio, proprio_log_std, ext_mean, ext_logstd



# ====================Foundation Networks Definition====================

def mlp(in_dim, mlp_dims, out_dim, act=None, dropout=0.):
	if isinstance(mlp_dims, int):
		mlp_dims = [mlp_dims]
	dims = [in_dim] + mlp_dims + [out_dim]
	mlp = nn.ModuleList()
	for i in range(len(dims) - 2):
		mlp.append(NormedLinear(dims[i], dims[i+1], dropout=dropout*(i==0)))
		mlp.append(nn.ReLU())
	mlp.append(NormedLinear(dims[-2], dims[-1], act=act) if act else nn.Linear(dims[-2], dims[-1]))
	return nn.Sequential(*mlp)


class NormedLinear(nn.Module):
    """Linear → LayerNorm → activation (+ optional dropout)"""

    def __init__(self, in_features: int, out_features: int,
                 dropout: float = 0., act: nn.Module | None = None):
        super().__init__()
        # keep the linear layer as a *sub-module*, not a superclass
        self.fc = nn.Linear(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)
        self.act = act if act is not None else nn.Mish()
        # TorchScript can handle nn.Identity() because it is still a Module
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)                       # functional form also OK
        x = self.drop(x)                     # always callable
        x = self.ln(x)
        return self.act(x)


def gaussian_kl(mu_q, logstd_q, mu_p, logstd_p):
    var_q, var_p = torch.exp(2*logstd_q), torch.exp(2*logstd_p)
    kl = 0.5 * (
        (var_q + (mu_q - mu_p).pow(2)) / var_p
        - 1
        + 2*(logstd_p - logstd_q)
    )
    return kl.sum(-1)