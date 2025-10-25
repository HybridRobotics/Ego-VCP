import numpy as np
from collections import defaultdict

class TrajectoryBuffer:


    def __init__(self, traj_steps):
        self.traj_steps      = traj_steps

        self.step_idx   = 0
        self.buffers    = defaultdict(list)
        self.traj_pool  = defaultdict(list)
        self.batch_size   = None

    def append_step(self, obs, ext_obs,action, reward, done):
        """
        obs      : [B, …]
        action   : [B, …]
        reward   : [B]
        done     : [B]
        """
        if self.batch_size is None:
            self.batch_size = obs.shape[0]
        self.buffers["obs"].append(obs.copy())
        self.buffers["action"].append(action.copy())
        self.buffers["reward"].append(reward.copy())
        self.buffers["done"].append(done.copy())
        self.buffers["ext_obs"].append(ext_obs.copy())

        self.step_idx += 1

        if self.step_idx % self.traj_steps == 0:
            for k, lst in self.buffers.items():
                traj_segment = np.stack(lst, axis=1)
                self.traj_pool[k].append(traj_segment)
                lst.clear()

    def finalize(self):
        return {k: np.stack(v, axis=0) for k, v in self.traj_pool.items()}

    def save(self, path):
        np.savez_compressed(path, **self.finalize())

    def __len__(self):
        if not self.traj_pool or self.batch_size is None:
            return 0
        flushes = len(next(iter(self.traj_pool.values())))
        return flushes * self.batch_size
