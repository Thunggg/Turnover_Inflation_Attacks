"""Analytic attacks: TIA-Alt (Sec. 5.1, Theorem 1), the outward push of Theorem 2(ii),
and a uniform random perturbation (sanity reference, not in the draft)."""

from __future__ import annotations

import numpy as np

from ..threat_model import ThreatModel
from .base import Attack, NumpyPolicy, sensitive_direction


class TIAAlt(Attack):
    """TIA-Alt: delta_k = (-1)^k eps v (black box).

    ``direction``: explicit v with ||v||_inf = 1 (in scaled units); ``coord``: a single
    coordinate; otherwise, if ``policy`` is given, the most sensitive attackable coordinate
    at the first attacked observation of each episode (finite differences); otherwise the
    first attackable coordinate.
    """

    name = "tia_alt"

    def __init__(self, threat_model: ThreatModel, direction: np.ndarray | None = None, coord: int | None = None,
                 policy: NumpyPolicy | None = None, seed: int | None = None) -> None:
        super().__init__(threat_model, seed)
        self.direction = None if direction is None else np.asarray(direction, dtype=float)
        self.coord, self.policy = coord, policy
        self._v: np.ndarray | None = None

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._v = None

    def _direction(self, obs: np.ndarray) -> np.ndarray:
        if self._v is not None:
            return self._v
        b = self.bound(obs)
        v: np.ndarray
        if self.direction is not None:
            v = self.direction.reshape(obs.shape)
        elif self.coord is not None:
            v = np.zeros(obs.size)
            v[self.coord] = 1.0
            v = v.reshape(obs.shape)
        elif self.policy is not None:
            v = sensitive_direction(self.policy, obs, b)
        else:
            v = np.zeros(obs.size)
            idx = np.flatnonzero(b.ravel() > 0)
            if idx.size:
                v[idx[0]] = 1.0
            v = v.reshape(obs.shape)
        self._v = v
        return v

    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        return obs + ((-1.0) ** k) * self.bound(obs) * self._direction(obs)


class OutwardPush(Attack):
    """Theorem 2(ii): delta_k = eps sign(y_k - center) on one coordinate (sign(0) = +1)."""

    name = "outward"

    def __init__(self, threat_model: ThreatModel, coord: int = 0, center: float = 0.0,
                 seed: int | None = None) -> None:
        super().__init__(threat_model, seed)
        self.coord, self.center = coord, center

    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        out = obs.copy().ravel()
        s = 1.0 if out[self.coord] >= self.center else -1.0
        out[self.coord] += s * self.bound(obs).ravel()[self.coord]
        return out.reshape(obs.shape)


class RandomAttack(Attack):
    """Uniform random perturbation in the admissible box (reference only)."""

    name = "random"

    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        b = self.bound(obs)
        return obs + self.rng.uniform(-1.0, 1.0, size=obs.shape) * b


class TIARand(TIAAlt):
    """Stealthy randomized-sign TIA: delta_k = s_k * eps * v with Markov/Rademacher signs.

    With ``p_flip = 0.5`` (default), ``s_k`` are i.i.d. Rademacher signs in {-1, +1}:
    the perturbation has a flat white-noise power spectrum (zero lag-1 autocorrelation,
    evading alternating-sign/spectral observation detectors) while still flipping sign
    with probability 0.5 per step and inducing expected turnover >= 0.5 * l * eps * p * T/dt.
    """

    name = "tia_rand"

    def __init__(self, threat_model: ThreatModel, direction: np.ndarray | None = None, coord: int | None = None,
                 policy: NumpyPolicy | None = None, p_flip: float = 0.5, seed: int | None = None) -> None:
        super().__init__(threat_model, direction=direction, coord=coord, policy=policy, seed=seed)
        self.p_flip = float(p_flip)
        self._sign = 1.0

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._sign = 1.0 if self.rng.random() < 0.5 else -1.0

    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        if self.rng.random() < self.p_flip:
            self._sign = -self._sign
        return obs + self._sign * self.bound(obs) * self._direction(obs)
