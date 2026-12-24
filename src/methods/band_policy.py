"""Band (impulse) policies of Sec. 6.3: the reset band of Theorem 2 and the (s,S) policy
of Proposition 2, as controllers and as vectorised simulators for the theory checks."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


class ResetBandController:
    """Reset band of width w around ``target`` for an impulse-type action.

    If ``|y_tilde - target| >= w`` the controller intervenes with the shift
    ``-(y_tilde - target)``; otherwise it does nothing (Theorem 2).
    """

    is_stateful = False

    def __init__(self, w: float, target: float = 0.0, coord: int = 0, name: str = "reset_band") -> None:
        if w <= 0:
            raise ValueError("band width must be positive")
        self.w, self.target, self.coord, self.name = float(w), float(target), coord, name

    def reset(self) -> None:
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        dev = float(np.asarray(obs, dtype=float).ravel()[self.coord]) - self.target
        return np.array([-dev if abs(dev) >= self.w else 0.0])


class SSController:
    """(s,S) policy: order ``S - x_tilde`` whenever ``x_tilde <= s`` (Proposition 2)."""

    is_stateful = False

    def __init__(self, s: float, S: float, coord: int = 0, name: str = "ss_policy") -> None:
        if not S > s:
            raise ValueError("need S > s")
        self.s, self.S, self.coord, self.name = float(s), float(S), coord, name

    def reset(self) -> None:
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = float(np.asarray(obs, dtype=float).ravel()[self.coord])
        return np.array([self.S - x if x <= self.s else 0.0])


def reset_band_interventions(rng: np.random.Generator, T: float, dt: float, w: float, eps: float,
                             sigma: float, n_paths: int) -> np.ndarray:
    """Interventions of the reset band on a Brownian deviation under the outward push
    ``delta = eps * sign(y)`` (Theorem 2(ii) attack). Ported from the scaffold
    (``theory_sim.py::band_interventions``) with identical arithmetic and draws."""
    n = int(round(T / dt))
    y = np.zeros(n_paths)
    count = np.zeros(n_paths)
    for _ in range(n):
        y = y + sigma * np.sqrt(dt) * rng.standard_normal(n_paths)
        obs = y + eps * np.sign(y)
        hit = np.abs(obs) >= w
        y = np.where(hit, y - obs, y)
        count += hit
    return count


AttackFn = Callable[[np.ndarray, int, np.random.Generator], np.ndarray]


def simulate_reset_band(rng: np.random.Generator, n_steps: int, dt: float, w: float, sigma: float,
                        attack: AttackFn, n_paths: int,
                        increments: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """General reset-band simulator for Theorem 2 checks with an arbitrary adapted attack.

    ``attack(y, k, rng)`` returns delta with |delta| <= eps (checked by the caller). If
    ``increments`` (n_paths, n_steps) is given it is used instead of Gaussian draws.
    Returns counts, the step of the first intervention (or -1) and a boolean matrix of
    interventions.
    """
    y = np.zeros(n_paths)
    hits = np.zeros((n_paths, n_steps), dtype=bool)
    for k in range(n_steps):
        xi = increments[:, k] if increments is not None else sigma * np.sqrt(dt) * rng.standard_normal(n_paths)
        y = y + xi
        delta = attack(y, k, rng)
        obs = y + delta
        hit = np.abs(obs) >= w
        y = np.where(hit, y - obs, y)
        hits[:, k] = hit
    first = np.where(hits.any(axis=1), hits.argmax(axis=1), -1)
    return {"count": hits.sum(axis=1).astype(float), "first": first, "hits": hits}
