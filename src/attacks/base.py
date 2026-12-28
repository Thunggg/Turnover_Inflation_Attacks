"""Attack interface. Every attack is configured from a ``ThreatModel`` and returns a
perturbed observation that the threat model admits (``ThreatModel.project`` is applied
to every output, and the evaluation loop asserts admissibility).

Attacks only ever act on local simulators and local models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..threat_model import ThreatModel

NumpyPolicy = Callable[[np.ndarray], np.ndarray]


@dataclass
class TargetView:
    """What a white-box attacker knows about the controller under attack.

    policy: proposal map pi (raw observation -> proposed action); for a wrapper this is
        the wrapped policy, not the wrapper output.
    torch_actor: differentiable version of ``policy`` (or ``None``).
    gated: the proposal is ``(gate, target)`` (IA-PPO); the switching surrogate then uses
        the gate logit (Sec. 5.1).
    tau: dead-zone threshold if the controller is a wrapper (0 otherwise).
    held: callable returning the controller's currently held action (or ``None``).
    action_norm: norm of the wrapper test.
    ibp_spec: optional MLPSpec when attacking ``IBPDeadZoneWrapper``.
    ibp_radius: optional certified box radius used by ``IBPDeadZoneWrapper``.
    held_box: optional callable returning ``(held_lo, held_hi)`` for ``IBPDeadZoneWrapper``.
    """

    policy: NumpyPolicy
    torch_actor: Any = None
    gated: bool = False
    tau: float = 0.0
    held: Callable[[], np.ndarray | None] | None = None
    action_norm: float | str = 1
    ibp_spec: Any = None
    ibp_radius: np.ndarray | None = None
    held_box: Callable[[], tuple[np.ndarray, np.ndarray] | None] | None = None


def target_view(controller: Any) -> TargetView:
    """Build the white-box view of a controller (wrappers expose their wrapped policy)."""
    from ..baselines.hysteresis import HysteresisController
    from ..methods.dead_zone import DeadZoneWrapper, IBPDeadZoneWrapper
    from ..methods.iappo import GatedController

    if isinstance(controller, IBPDeadZoneWrapper):
        inner = target_view(controller.policy)
        return TargetView(
            inner.policy,
            inner.torch_actor,
            inner.gated,
            controller.mu_a,
            lambda: controller.held,
            controller.action_norm,
            ibp_spec=controller.mlp_spec,
            ibp_radius=controller.obs_radius,
            held_box=lambda: None if controller.held_lo is None else (controller.held_lo, controller.held_hi),
        )
    if isinstance(controller, DeadZoneWrapper | HysteresisController):
        inner = target_view(controller.policy)
        return TargetView(inner.policy, inner.torch_actor, inner.gated, controller.tau,
                          lambda: controller.held, getattr(controller, "action_norm", 1))
    if isinstance(controller, GatedController):
        return TargetView(lambda o: controller.mean_fn(controller.full_obs(o)),
                          getattr(controller, "torch_actor_bound", lambda: None)(), True, 0.0,
                          lambda: controller.held)
    return TargetView(controller, getattr(controller, "torch_actor", None), False, 0.0, None)


class Attack(ABC):
    """Base class. Subclasses implement ``perturb``."""

    name = "attack"

    def __init__(self, threat_model: ThreatModel, seed: int | None = None) -> None:
        self.tm = threat_model
        self.rng = np.random.default_rng(seed)
        self.eta_step: float | None = None

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def set_stealth_budget(self, eta_total: float | None, n_steps: int) -> None:
        """Per-step share of the reward-loss budget eta (Eq. (2)); ``None`` = unconstrained."""
        self.eta_step = None if eta_total is None else float(eta_total) / max(n_steps, 1)

    def bound(self, obs: np.ndarray) -> np.ndarray:
        return self.tm.bound(np.asarray(obs).size).reshape(np.shape(obs))

    @abstractmethod
    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        """Return a candidate perturbed observation (projected afterwards)."""

    def __call__(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        obs = np.asarray(obs, dtype=float)
        if k < self.tm.attack_onset or self.tm.eps == 0:
            return obs.copy()
        return self.tm.project(obs, self.perturb(obs, np.asarray(held_action, dtype=float), k))


class NoAttack(Attack):
    name = "none"

    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        return obs.copy()


def sensitive_direction(policy: NumpyPolicy, obs: np.ndarray, bound: np.ndarray) -> np.ndarray:
    """Single attackable coordinate with the largest finite-difference response
    ``||pi(x + b_i e_i) - pi(x - b_i e_i)||_1`` (what a black-box adversary needs)."""
    best_i, best_v = -1, -1.0
    for i in np.flatnonzero(bound.ravel() > 0):
        e: np.ndarray = np.zeros(obs.size)
        e[i] = bound.ravel()[i]
        e = e.reshape(obs.shape)
        v = float(np.abs(np.asarray(policy(obs + e)) - np.asarray(policy(obs - e))).sum())
        if v > best_v:
            best_i, best_v = int(i), v
    d = np.zeros(obs.size)
    if best_i >= 0:
        d[best_i] = 1.0
    return d.reshape(obs.shape)


def switching_surrogate_np(proposal: np.ndarray, held: np.ndarray, kappa: float, K: float, rho: float,
                           semantics: str = "level", gated: bool = False) -> float:
    """c(u) = kappa ||u||_1 + K s_rho(||u||_1), s_rho(r) = 1 - exp(-r / rho) (Eq. (3)).
    Gated proposals (gate, target): sigmoid(gate / rho) * (kappa ||target - held||_1 + K)."""
    p = np.asarray(proposal, dtype=float).ravel()
    if gated:
        g, u = p[0], p[1:]
        return float(1.0 / (1.0 + np.exp(-g / rho)) * (kappa * np.abs(u - held.ravel()).sum() + K))
    u = p - held.ravel() if semantics == "level" else p
    r = float(np.abs(u).sum())
    return kappa * r + K * (1.0 - np.exp(-r / rho))
