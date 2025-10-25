# Ego-Vision World Model for Humanoid Contact Planning

[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.1.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![arXiv](https://img.shields.io/badge/arXiv-2510.11682-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.11682) |


## Overview

🌐 [Project Page](https://ego-vcp.github.io/) | 
📄 [arXiv](https://arxiv.org/abs/2510.11682) | 
<img src="https://huggingface.co/front/assets/huggingface_logo-noborder.svg" alt="HuggingFace" height="15">[ Dataset](https://huggingface.co/datasets/Hang917/EgoVCP_Dataset/tree/main) | 
⚙️[ checkpoint](wm_logs)



This repository provides official implementation of the paper "[Ego-Vision World Model for Humanoid Contact Planning](https://ego-vcp.github.io/)", which provides a complete workflow for learning humanoid ego-vision world model and planning for contact in Isaac Lab. 

**Maintainer**: [Hang Liu](https://66lau.github.io/)  
**Contact**: hangliu@umich.edu


## Table of Contents
1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Datasets and Checkpoints](#datasets-and-checkpoints)
4. [Data Collection](#data-collection)
5. [Offline World Model Training](#offline-world-model-training)
6. [Playing with the World Model](#playing-with-the-world-model)
7. [References and Acknowledgements](#references-and-acknowledgements)

## Installation
1. Install Isaac Lab by following the [official guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html). Using the conda-based workflow is recommended to simplify Python environment management.
2. Clone this repository outside the Isaac Lab directory:
   ```bash
   git clone git@github.com:HybridRobotics/Ego-VCP.git
   ```
3. Install the Python packages using an Isaac Lab-enabled interpreter:
   ```bash
    cd Ego-VCP
    python -m pip install -e ./rsl_rl -e .
   ```

## Quick Start
Verify that your setup can launch the Isaac Lab environments and stream sensor data:
```bash
# With desktop rendering
python ego_vcp/scripts/collect.py --task=g1_ball --enable_cameras --num_envs=16

# Headless execution
python ego_vcp/scripts/collect.py --task=g1_wall --enable_cameras --num_envs=16 --headless
```
Successful execution should spawn a set of simulated robots performing random interactions.

<div align="center">
  <img src="media/data_collect.gif" alt="Data Collection">
</div>

```bash
# We also offer trained checkpoint for you to play quickly
python ego_vcp/scripts/play_wm.py --task=g1_ball --enable_cameras --num_envs=1 --device=cpu --test --model_path='wm_logs/all/world_model.pt'
python ego_vcp/scripts/play_wm.py --task=g1_wall --enable_cameras --num_envs=1 --device=cpu --test --model_path='wm_logs/all/world_model.pt'
python ego_vcp/scripts/play_wm.py --task=g1_tunnel --enable_cameras --num_envs=1 --device=cpu --test --model_path='wm_logs/all/world_model.pt'
```

<div align="center">
  <img src="media/playball.gif" alt="Data Collection">
</div>

## Datasets and Checkpoints
All datasets and checkpoints are accessible from the repository and HuggingFace: 
- Low-level controller: [EgoVCP_Controller](logs/g1_flat/pre-trained/exported/policy.pt)
- High level world model checkpoint: [EgoVCP_Checkpoint](wm_logs)
- World-model training dataset: [EgoVCP_Dataset](https://huggingface.co/datasets/Hang917/EgoVCP_Dataset)

The dataset contains depth imagery and can take time to download or regenerate. Ensure sufficient storage and bandwidth before starting collection jobs.

## Data Preparation

We recommend directly clone our collected dataset from [EgoVCP_Dataset](https://huggingface.co/datasets/Hang917/EgoVCP_Dataset)

```bash
cd Ego-VCP
mkdir dataset
git clone https://huggingface.co/datasets/Hang917/EgoVCP_Dataset.git dataset
```


<details>
<summary><b>Collect data by your own(Optional)</b></summary>

In case you want to collect data by your own, we also provide the script for data collection sampling from uniform distribution in normalized action space.

Use the provided scripts to gather demonstration-free rollouts for each manipulation scenario:
```bash
# Task 1: Support the wall
python ego_vcp/scripts/collect.py --task=g1_wall --enable_cameras --num_envs=512 --headless

# Task 2: Block the ball
python ego_vcp/scripts/collect.py --task=g1_ball --enable_cameras --num_envs=512 --headless

# Task 3: Traverse the tunnel
python ego_vcp/scripts/collect.py --task=g1_tunnel --enable_cameras --num_envs=512 --headless
```
Each job logs depth and RGB observations; expect long runtimes when collecting full coverage datasets.

</details>

## Offline World Model Training
Launch offline training on the collected dataset:
```bash
python ego_vcp/scripts/train_wm.py
```

Training parameters are controlled via the configuration file `ego_vcp/scripts/train_wm_config.yaml`. 

**Dataset Configuration:**
- **Single-task training**: Specify the path to individual task datasets:
  - Wall manipulation: `dataset/dataset/wall`
  - Ball blocking: `dataset/dataset/ball` 
  - Tunnel traversal: `dataset/dataset/tunnel`
- **Multi-task training**: Manually combine all three task datasets into a unified directory:
  - Combined dataset: `dataset/dataset/all`

Update the `data.data_dir` parameter in the config file to point to your desired dataset path.

Training for 20–25 iterations usually offers the best balance between convergence and overfitting.

The trained models are placed in `/wm_logs`.

## Planning with the World Model
Planning with trained world model:
```bash

# multi tasks - trained ckpt
python ego_vcp/scripts/play_wm.py --task=g1_ball --enable_cameras --num_envs=1 --device=cpu --test --model_path='wm_logs/all/world_model.pt'
python ego_vcp/scripts/play_wm.py --task=g1_wall --enable_cameras --num_envs=1 --device=cpu --test --model_path='wm_logs/all/world_model.pt'
python ego_vcp/scripts/play_wm.py --task=g1_tunnel --enable_cameras --num_envs=1 --device=cpu --test --model_path='wm_logs/all/world_model.pt'
# single tasks - trained ckpt
python ego_vcp/scripts/play_wm.py --task=g1_ball --enable_cameras --num_envs=1 --device=cpu --test --model_path='wm_logs/ball/world_model.pt'
python ego_vcp/scripts/play_wm.py --task=g1_wall --enable_cameras --num_envs=1 --device=cpu --test --model_path='wm_logs/wall/world_model.pt'
python ego_vcp/scripts/play_wm.py --task=g1_tunnel --enable_cameras --num_envs=1 --device=cpu --test --model_path='wm_logs/tunnel/world_model.pt'
# custom
python ego_vcp/scripts/play_wm.py --task=g1_wall --enable_cameras --num_envs=1 --device=cpu --test
```

Training parameters are controlled via the configuration file `ego_vcp/scripts/play_wm_config.yaml`. 

## Troubleshooting

### Ball Contact Model (Compliant vs. Rigid)

In our real-world experiments, we use a yoga ball to block motion. By default, the ball is set to compliant contact, which makes it bounce more realistically. However, compliant contact can reduce the accuracy of contact sensing in Isaac Lab and affect reward calculations.
Recommendation: For data collection and evaluation, switch the ball to rigid contact.
```python
physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.4,
            dynamic_friction=0.4,
            restitution=0.1,                 
            # restitution_combine_mode="max",
            # compliant_contact_stiffness = 1000,
            # compliant_contact_damping = 2,
        ),
```

### Network Redundant Design
Our network retains some redundant designs, such as reward prediction, Q_target, etc., for the convenience of fair ablation experiments, but they are not actually used during play.

### Training Iteration
We recommend playing and evaluating using checkpoint from 20-25 training epoches, or tune `latent_pretrain_epoch` to pretrain latent `z_t` and `h_t` first before full training. The reason is since the distribution of data collecting(Uniform) is quite different with the optimal distribution. `val_dataset` is also not a reliable indicator of value overfitting under this distribution shift.


## References and Acknowledgements
This project builds upon extensive prior work:
- Infrastructure and reinforcement learning foundations from [LeggedLab](https://github.com/Hellod035/LeggedLab) and [RSL_RL](https://github.com/leggedrobotics/rsl_rl)
- World-model design inspired by [DreamerV3](https://danijar.com/project/dreamerv3/) and [TDMPC2](https://www.tdmpc2.com/)

<!--
## Citation
If you use Ego-VCP in academic work, please cite:
```bibtex
@software{EgoVCP,
  author = {Liu, Hang},
  title = {Ego-Vision World Model for Humanoid Contact Planning},
  year = {2025},
  url = {https://github.com/HybridRobotics/Ego-VCP},
}
```
-->
