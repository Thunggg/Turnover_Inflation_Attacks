"""HyRL-style hysteresis baseline (Sec. 8.1).

The draft implements HyRL (de Priester et al., arXiv:2204.00654) "as a hold band whose
width is set from the clean observation-noise level as in that work": hold the previous
action unless the proposal moves by more than ``band``. The band is not tied to the
attack budget, so no certificate applies (contrast with Algorithm 1).

The environments of the draft have no observation noise. ``calibrate_band`` therefore
sets the band from the natural (clean) jitter of the policy's proposals:
``band = k_noise * std(||pi(x_k) - pi(x_{k-1})||_1)`` over clean rollouts. This rule is a
documented design choice awaiting author confirmation (``audits/implementation_gaps.md``).
The original HyRL method (two overlapping policies switched by hysteresis near critical
points) is behind ``baselines.external_wrappers.HyRLReferenceAdapter``.
"""

from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym
import numpy as np

from ..methods.dead_zone import action_distance


class HysteresisController:
    is_stateful = True

    def __init__(self, policy: Callable[[np.ndarray], np.ndarray], band: float, action_norm: float | str = 1,
                 name: str = "hyrl_style", semantics: str = "level") -> None:
        if band < 0:
            raise ValueError("band must be non-negative")
        self.policy, self.tau, self.action_norm, self.name = policy, float(band), action_norm, name
        self.semantics = semantics  # impulse (E2): place the proposed order only if it exceeds the band
        self.held: np.ndarray | None = None

    @property
    def band(self) -> float:
        return self.tau

    def reset(self) -> None:
        self.held = None
        if hasattr(self.policy, "reset"):
            self.policy.reset()  # type: ignore[attr-defined]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        a = np.asarray(self.policy(obs), dtype=float)
        if self.semantics == "impulse":
            return a if action_distance(a, np.zeros_like(a), self.action_norm) > self.tau else np.zeros_like(a)
        if self.held is None or action_distance(a, self.held, self.action_norm) > self.tau:
            self.held = a.copy()
        return self.held.copy()


def calibrate_band(policy: Callable[[np.ndarray], np.ndarray], env_factory: Callable[[], gym.Env],
                   k_noise: float = 2.0, episodes: int = 3, seed: int = 0) -> float:
    """Band = k_noise x standard deviation of the clean per-step proposal change."""
    changes = []
    for ep in range(episodes):
        env = env_factory()
        obs, _ = env.reset(seed=seed + ep)
        if hasattr(policy, "reset"):
            policy.reset()  # type: ignore[attr-defined]
        prev = np.asarray(policy(obs), dtype=float)
        done = False
        while not done:
            obs, _, term, trunc, _ = env.step(prev)
            a = np.asarray(policy(obs), dtype=float)
            changes.append(float(np.abs(a - prev).sum()))
            prev = a
            done = term or trunc
    return float(k_noise * np.std(changes)) if changes else 0.0
