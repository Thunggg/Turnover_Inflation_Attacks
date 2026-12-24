"""E1 Portfolio (Sec. 8.1, App. C).

One risky asset whose expected return mu_t is an Ornstein-Uhlenbeck signal (exact OU
transition) and a cash account. Per unit of capital, the asset return over a step is
``R = mu dt + sigma sqrt(dt) Z``. The action is the target weight ``w in [-1, 1]``
(level semantics); proportional fee kappa per unit of turnover and fixed fee K per trade.
Task reward (risk-adjusted wealth change): ``w R - 0.5 risk_aversion (w sigma)^2 dt``.
Observation: ``(mu / mu_scale, current weight)``. Only the market signal is attackable;
the current weight is the controller's own book.

Parameter values are design choices (the draft gives none); they are config defaults,
not results.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from ..processes.diffusions import ou_exact_step
from .base import SwitchingCostEnv


class PortfolioEnv(SwitchingCostEnv):
    action_semantics = "level"

    def __init__(self, dt: float = 1 / 16, T: float = 10.0, kappa: float = 0.002, K: float = 0.0005,
                 sigma: float = 0.2, theta: float = 2.0, mu_scale: float = 0.1,
                 risk_aversion: float = 5.0) -> None:
        super().__init__(dt, T, kappa, K)
        self.sigma, self.theta, self.mu_scale, self.ra = sigma, theta, mu_scale, risk_aversion
        self.observation_space = spaces.Box(-np.inf, np.inf, (2,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.attackable_mask = np.array([True, False])
        self.endogenous_mask = np.array([False, True])  # current weight = own executed action
        self.mu = 0.0
        self.wealth = 0.0

    def _obs(self) -> np.ndarray:
        return np.array([self.mu / self.mu_scale, self.executed_action[0]], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.k, self.wealth = 0, 0.0
        self.executed_action = np.zeros(1)
        self.mu = float(self.mu_scale * self.np_random.standard_normal())
        return self._obs(), {"executed_action": self.executed_action.copy(), "wealth": self.wealth}

    def step(self, action: np.ndarray):
        w = np.clip(np.asarray(action, dtype=float).reshape(1), -1.0, 1.0)
        to, sw, fee = self.switching_cost(self.executed_action, w)
        self.executed_action = w.copy()
        z1, z2 = self.np_random.standard_normal(2)
        ret = self.mu * self.dt + self.sigma * np.sqrt(self.dt) * z1
        task = float(w[0] * ret - 0.5 * self.ra * (w[0] * self.sigma) ** 2 * self.dt)
        a = np.exp(-self.theta * self.dt)
        self.mu = float(a * self.mu + self.mu_scale * np.sqrt(1 - a * a) * z2)
        self.wealth += task - fee
        self.k += 1
        info = self._info(task, to, sw, fee, wealth=self.wealth, asset_return=float(ret))
        return self._obs(), task - fee, False, self._truncated(), info


__all__ = ["PortfolioEnv", "ou_exact_step"]
