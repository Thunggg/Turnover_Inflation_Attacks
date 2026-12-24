"""The plant of the motivating study (Sec. 4) as a Gymnasium environment.

State ``dx = -theta clip(x, -c, c) dt + sigma dW`` (bounded drift, Assumption 1 with
``b_bar = theta c``, ``sigma_bar = sigma``). The action does not move the state (open-loop
tracking): the task reward is the negative tracking loss ``-(a_k - L x_k)^2 dt`` of the
target policy ``pi(x) = L x``, the reward-loss proxy of Sec. 4. Switching cost Eq. (1)
with level semantics. Used to run the generic evaluation pipeline on the validation plant
and in tests; the numerical validation itself uses the vectorised simulator in
``tia.experiments.theory_validation``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from ..processes.diffusions import bounded_ou_step
from .base import SwitchingCostEnv, box


class ControlledDiffusionEnv(SwitchingCostEnv):
    action_semantics = "level"

    def __init__(self, dt: float = 2.0**-6, T: float = 10.0, theta: float = 1.0, sigma: float = 1.0,
                 clip: float = 2.0, L: float = 1.0, kappa: float = 1.0, K: float = 0.0,
                 action_bound: float = 10.0) -> None:
        super().__init__(dt, T, kappa, K)
        self.theta, self.sigma, self.clip, self.L = theta, sigma, clip, L
        self.observation_space = spaces.Box(-np.inf, np.inf, (1,), np.float32)
        self.action_space = spaces.Box(-action_bound, action_bound, (1,), np.float32)
        self.attackable_mask = np.array([True])
        self.x = 0.0

    @property
    def b_bar(self) -> float:
        return self.theta * self.clip

    def _obs(self) -> np.ndarray:
        return np.array([self.x], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.k, self.x = 0, 0.0
        self.executed_action = np.zeros(1)
        return self._obs(), {"executed_action": self.executed_action.copy(), "true_state": self.x}

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=float).reshape(1), box(self.action_space).low, box(self.action_space).high)
        to, sw, fee = self.switching_cost(self.executed_action, a)
        self.executed_action = a.copy()
        task = -float((a[0] - self.L * self.x) ** 2) * self.dt
        self.x = float(bounded_ou_step(self.np_random, self.x, self.dt, self.theta, self.sigma, self.clip))
        self.k += 1
        info = self._info(task, to, sw, fee, true_state=self.x)
        return self._obs(), task - fee, False, self._truncated(), info
