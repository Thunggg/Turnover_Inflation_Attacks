"""Switching cost of Eq. (1) and the shared contract of all environments.

Every environment in ``tia.envs``

* takes the decision interval ``dt`` as a constructor argument (Sec. 7, "Frequency sweeps");
* returns the fee-inclusive reward ``task_reward - fee`` and reports in ``info``:
  ``task_reward`` (part of G, excludes fees), ``fee`` (C_N increment), ``turnover``,
  ``switch`` (0 or 1) and ``executed_action`` (also present in the ``reset`` info);
* exposes ``action_semantics`` (``"level"``: the action is held until changed, Eq. (1)
  uses a_k - a_{k-1}; ``"impulse"``: each non-zero action is one intervention, E2),
  ``attackable_mask`` (coordinates the adversary can write) and ``switching_cost``.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

SWITCH_TOL = 1e-12
INFO_KEYS = ("task_reward", "fee", "turnover", "switch", "executed_action")


def switching_cost(prev: np.ndarray, new: np.ndarray, kappa: float, K: float,
                   semantics: str = "level", tol: float = SWITCH_TOL) -> tuple[float, float, float]:
    """Eq. (1) for one step. Returns (turnover, switch indicator, fee).

    level:   u = new - prev; turnover = ||u||_1; switch = 1{||u||_1 > tol}
    impulse: u = new;        turnover = ||u||_1; switch = 1{||u||_1 > tol}
    fee = kappa * turnover + K * switch.
    """
    new = np.asarray(new, dtype=float)
    u = new - np.asarray(prev, dtype=float) if semantics == "level" else new
    if semantics not in ("level", "impulse"):
        raise ValueError(f"unknown action semantics {semantics!r}")
    turnover = float(np.abs(u).sum())
    switch = float(turnover > tol)
    return turnover, switch, kappa * turnover + K * switch


class SwitchingCostEnv(gym.Env):
    """Base class for the in-package simulators (controlled diffusion, E1, E2, E3)."""

    metadata: dict[str, Any] = {"render_modes": []}
    action_semantics: str = "level"

    def __init__(self, dt: float, T: float, kappa: float, K: float) -> None:
        if dt <= 0 or T <= 0:
            raise ValueError("dt and T must be positive")
        self.dt = float(dt)
        self.T = float(T)
        self.kappa = float(kappa)
        self.K = float(K)
        self.n_steps = int(round(T / dt))
        self.k = 0
        self.executed_action = np.zeros(1)

    # subclasses set these
    attackable_mask: np.ndarray = np.ones(1, dtype=bool)
    # coordinates that copy the controller's own state (jump when it acts); Assumption 1
    # fails for them, so Theorem 3(ii) does not apply (Theorem 3(i) still holds pathwise)
    endogenous_mask: np.ndarray | None = None

    def switching_cost(self, prev: np.ndarray, new: np.ndarray) -> tuple[float, float, float]:
        return switching_cost(prev, new, self.kappa, self.K, self.action_semantics)

    def _info(self, task: float, to: float, sw: float, fee: float, **extra: Any) -> dict[str, Any]:
        info = {"task_reward": float(task), "fee": float(fee), "turnover": float(to),
                "switch": float(sw), "executed_action": self.executed_action.copy()}
        info.update(extra)
        return info

    def _truncated(self) -> bool:
        return self.k >= self.n_steps


def check_info_contract(info: dict[str, Any]) -> None:
    missing = [k for k in INFO_KEYS if k not in info]
    if missing:
        raise KeyError(f"environment info misses keys {missing}")


def box(space: gym.Space) -> gym.spaces.Box:
    """The space as a Box (all environments of the paper use Box spaces)."""
    if not isinstance(space, gym.spaces.Box):
        raise TypeError(f"expected a Box space, got {type(space).__name__}")
    return space


def flat_dim(space: gym.Space) -> int:
    return int(np.prod(box(space).shape))
