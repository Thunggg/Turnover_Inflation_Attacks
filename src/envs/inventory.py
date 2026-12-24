"""E2 Inventory (Sec. 8.1, App. C).

Single-item stock with gamma-distributed, non-negative demand increments (mean
``demand_rate dt``, variance ``demand_vol^2 dt``), linear holding cost h and backlog cost
b per unit time, and a fixed ordering cost K. Units are normalised (inventory and orders
in units of a reference lot), so the action is the order size in lots.

Two variants (Sec. 8.1):

* ``InventoryEnv(two_sided=False)``: orders only, ``a in [0, a_max]``; the setting of
  Proposition 2 (one-sided bands are immune).
* ``InventoryEnv(two_sided=True)``: ``a in [-a_max, a_max]``, negative actions are costly
  returns (per-unit return cost ``return_cost`` charged in the task reward); the setting to
  which Theorem 2 applies.

Action semantics are *impulse*: each non-zero order is one intervention; turnover is the
order size and switch = 1{order != 0} (Eq. (1) with u = a_k). Event order within a step:
the order arrives immediately, then demand over the step, then holding / backlog cost on
the post-demand level.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from ..processes.demand import gamma_demand
from .base import SwitchingCostEnv, box


class InventoryEnv(SwitchingCostEnv):
    action_semantics = "impulse"

    def __init__(self, dt: float = 1 / 4, T: float = 50.0, kappa: float = 0.0, K: float = 1.0,
                 demand_rate: float = 0.1, demand_vol: float = 0.05, hold: float = 0.1,
                 backlog: float = 1.0, a_max: float = 2.0, x0: float = 0.5, two_sided: bool = False,
                 return_cost: float = 0.2, order_tol: float = 0.0) -> None:
        super().__init__(dt, T, kappa, K)
        self.dr, self.dv, self.h, self.b = demand_rate, demand_vol, hold, backlog
        self.a_max, self.x0, self.two_sided = a_max, x0, two_sided
        self.return_cost, self.order_tol = return_cost, order_tol
        low = -a_max if two_sided else 0.0
        self.observation_space = spaces.Box(-np.inf, np.inf, (1,), np.float32)
        self.action_space = spaces.Box(low, a_max, (1,), np.float32)
        self.attackable_mask = np.array([True])
        self.endogenous_mask = np.array([True])  # inventory jumps by the order size
        self.inv = x0
        self.cum_demand = 0.0

    def _obs(self) -> np.ndarray:
        return np.array([self.inv], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.k, self.inv, self.cum_demand = 0, float(self.x0), 0.0
        self.executed_action = np.zeros(1)
        return self._obs(), {"executed_action": self.executed_action.copy(), "cum_demand": 0.0}

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=float).reshape(1), box(self.action_space).low, box(self.action_space).high)
        if abs(a[0]) <= self.order_tol:
            a = np.zeros(1)
        to, sw, fee = self.switching_cost(self.executed_action, a)
        self.executed_action = a.copy()
        self.inv += float(a[0])
        demand = float(gamma_demand(self.np_random, self.dr, self.dv, self.dt))
        self.inv -= demand
        self.cum_demand += demand
        task = -(self.h * max(self.inv, 0.0) + self.b * max(-self.inv, 0.0)) * self.dt
        task -= self.return_cost * max(-float(a[0]), 0.0)
        self.k += 1
        info = self._info(task, to, sw, fee, demand=demand, cum_demand=self.cum_demand)
        return self._obs(), task - fee, False, self._truncated(), info
