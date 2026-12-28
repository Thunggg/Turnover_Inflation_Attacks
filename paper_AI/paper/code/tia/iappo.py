"""Impulse-aware PPO (IA-PPO) as an environment wrapper, so that unmodified PPO applies.

Action  = (gate, target_1, ..., target_m); gate > 0 means SHIFT to the target, otherwise HOLD.
Obs     = (base observation, previously executed action).
The base environment already charges kappa * turnover + K * switch, so holding is free.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class GatedActionEnv(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        lo, hi = env.action_space.low, env.action_space.high
        self.m = lo.size
        self.action_space = spaces.Box(np.concatenate([[-1.0], lo]).astype(np.float32),
                                       np.concatenate([[1.0], hi]).astype(np.float32))
        ob = env.observation_space
        self.observation_space = spaces.Box(
            np.concatenate([ob.low, lo]).astype(np.float32),
            np.concatenate([ob.high, hi]).astype(np.float32))
        self.held = np.zeros(self.m)

    def _obs(self, obs):
        return np.concatenate([obs, self.held]).astype(np.float32)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.held = np.zeros(self.m)
        return self._obs(obs), info

    def step(self, action):
        if action[0] > 0.0:
            self.held = np.asarray(action[1:], float)
        obs, r, term, trunc, info = self.env.step(self.held.reshape(self.env.action_space.shape))
        return self._obs(obs), r, term, trunc, info
