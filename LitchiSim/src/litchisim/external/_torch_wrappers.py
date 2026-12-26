"""Torch-batched episode horizon, separate from raw task termination.

Adapted from ManiSkill TimeLimit semantics; see maniskill/NOTICE.md and LICENSE.
"""

import gymnasium as gym
import torch


class TimeLimit(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Source horizons, including selected reset and simultaneous success/timeouts.

    No autoreset. Counters are intentionally absent from physical snapshots.
    Use ``env.unwrapped`` for snapshot access or a raw environment.
    """

    def __init__(self, env, max_episode_steps):
        gym.utils.RecordConstructorArgs.__init__(self, max_episode_steps=max_episode_steps)
        gym.Wrapper.__init__(self, env)
        if not isinstance(max_episode_steps, int) or max_episode_steps < 1:
            raise ValueError("max_episode_steps must be a positive integer")
        self.max_episode_steps = max_episode_steps
        self.elapsed_steps = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)

    def reset(self, *, seed=None, options=None):
        result = self.env.reset(seed=seed, options=options)
        rows = None if options is None else options.get("env_idx")
        if rows is None:
            self.elapsed_steps.zero_()
        else:
            self.elapsed_steps[torch.as_tensor(rows, dtype=torch.long, device=self.elapsed_steps.device)] = 0
        return result

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.elapsed_steps += 1
        return obs, reward, terminated, truncated | (self.elapsed_steps >= self.max_episode_steps), info
