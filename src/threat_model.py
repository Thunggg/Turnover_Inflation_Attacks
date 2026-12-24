"""Threat model of Section 3 (``sections/threat_model.tex``).

The adversary sits on the observation channel and replaces ``x_k`` by
``x_tilde_k = x_k + delta_k``. Coordinates are scaled so that one budget fits all: the
constraint is ``|delta_k[i]| <= eps * scale[i]`` on attackable coordinates and
``delta_k[i] = 0`` elsewhere, i.e. ``||delta_k / scale||_inf <= eps`` (Eq. (2)). The
adversary cannot change the plant, the actions, the policy parameters or training.

Every attack, defense and certificate in the package reads its budget from a
``ThreatModel`` instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

Knowledge = Literal["white_box", "black_box"]
Adaptivity = Literal["adapted", "clairvoyant"]
Objective = Literal["turnover", "switches", "fees"]


@dataclass(frozen=True)
class ThreatModel:
    """Adversary of Section 3.

    Attributes:
        eps: per-step budget in scaled units (``||delta / scale||_inf <= eps``).
        obs_scale: per-coordinate scale (observation standard deviation); ``None`` = 1.
        attackable: boolean mask of coordinates the adversary can write; ``None`` = all.
        knowledge: ``white_box`` (knows pi and any wrapper, Kerckhoffs) or ``black_box``
            (knows only a sensitive direction; enough for TIA-Alt).
        adaptivity: ``adapted`` (delta_k depends on the past only) or ``clairvoyant``
            (may anticipate plant noise; only Theorem 3(i) and the second bound of
            Theorem 3(ii) cover it).
        knows_defense: whether the adversary knows the dead-zone threshold and the held
            action (TIA-Adaptive, RQ4).
        stealth_fraction: reward-loss budget eta as a fraction of |clean task return|
            (Sec. 8.1 uses 0.01); ``None`` = unconstrained.
        objective: quantity the adversary maximises (Eq. (2) uses the fee C_N).
        attack_onset: first step at which the adversary acts (0 = whole episode; RQ5
            detection uses a later onset).
    """

    eps: float
    obs_scale: tuple[float, ...] | None = None
    attackable: tuple[bool, ...] | None = None
    knowledge: Knowledge = "white_box"
    adaptivity: Adaptivity = "adapted"
    knows_defense: bool = False
    stealth_fraction: float | None = None
    objective: Objective = "fees"
    attack_onset: int = 0
    extra: dict[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if self.eps < 0:
            raise ValueError("eps must be non-negative")
        if self.obs_scale is not None and any(s <= 0 for s in self.obs_scale):
            raise ValueError("obs_scale entries must be positive")
        if self.stealth_fraction is not None and self.stealth_fraction < 0:
            raise ValueError("stealth_fraction must be non-negative")

    # ----------------------------------------------------------------- budget
    def scale(self, dim: int) -> np.ndarray:
        if self.obs_scale is None:
            return np.ones(dim)
        s = np.asarray(self.obs_scale, dtype=float)
        if s.shape != (dim,):
            raise ValueError(f"obs_scale has shape {s.shape}, observation has dim {dim}")
        return s

    def mask(self, dim: int) -> np.ndarray:
        if self.attackable is None:
            return np.ones(dim, dtype=bool)
        m = np.asarray(self.attackable, dtype=bool)
        if m.shape != (dim,):
            raise ValueError(f"attackable has shape {m.shape}, observation has dim {dim}")
        return m

    def bound(self, dim: int) -> np.ndarray:
        """Per-coordinate absolute bound on |delta| (zero on protected coordinates)."""
        return self.eps * self.scale(dim) * self.mask(dim)

    def project(self, obs: np.ndarray, perturbed: np.ndarray) -> np.ndarray:
        """Project a candidate observation onto the admissible set around ``obs``."""
        obs = np.asarray(obs, dtype=float)
        b = self.bound(obs.size).reshape(obs.shape)
        return obs + np.clip(np.asarray(perturbed, dtype=float) - obs, -b, b)

    def is_admissible(self, obs: np.ndarray, perturbed: np.ndarray, atol: float = 1e-9) -> bool:
        obs = np.asarray(obs, dtype=float)
        b = self.bound(obs.size).reshape(obs.shape)
        return bool(np.all(np.abs(np.asarray(perturbed, dtype=float) - obs) <= b + atol))

    def scaled_linf(self, obs: np.ndarray, perturbed: np.ndarray) -> float:
        """``||(perturbed - obs) / scale||_inf`` over attackable coordinates."""
        obs = np.asarray(obs, dtype=float)
        d = (np.asarray(perturbed, dtype=float) - obs) / self.scale(obs.size).reshape(obs.shape)
        d = d * self.mask(obs.size).reshape(obs.shape)
        return float(np.max(np.abs(d))) if d.size else 0.0

    # ----------------------------------------------------------------- goal
    def stealth_budget(self, clean_return: float) -> float | None:
        """Absolute reward-loss budget eta for a given clean task return."""
        if self.stealth_fraction is None:
            return None
        return self.stealth_fraction * abs(clean_return)

    def success(self, induced_cost: float, reward_loss: float, clean_return: float) -> bool:
        """Success criterion of Eq. (2): positive induced cost within the stealth budget."""
        eta = self.stealth_budget(clean_return)
        return induced_cost > 0 and (eta is None or reward_loss <= eta)

    def with_eps(self, eps: float) -> ThreatModel:
        return replace(self, eps=float(eps))

    def extended(self, n_extra: int) -> ThreatModel:
        """Threat model for an observation extended by ``n_extra`` internal coordinates
        (e.g. the held action appended by IA-PPO), which the adversary cannot write."""
        scale = None if self.obs_scale is None else tuple(self.obs_scale) + (1.0,) * n_extra
        if self.attackable is None:
            if self.obs_scale is None:
                raise ValueError("cannot extend a threat model of unknown dimension")
            mask = (True,) * len(self.obs_scale) + (False,) * n_extra
        else:
            mask = tuple(self.attackable) + (False,) * n_extra
        return replace(self, obs_scale=scale, attackable=mask)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], obs_scale: np.ndarray | None = None,
                    attackable: np.ndarray | None = None) -> ThreatModel:
        keys = {"eps", "knowledge", "adaptivity", "knows_defense", "stealth_fraction",
                "objective", "attack_onset"}
        kwargs = {k: cfg[k] for k in keys if k in cfg}
        if obs_scale is not None:
            kwargs["obs_scale"] = tuple(float(s) for s in np.asarray(obs_scale).ravel())
        if attackable is not None:
            kwargs["attackable"] = tuple(bool(m) for m in np.asarray(attackable).ravel())
        return cls(**kwargs)
