"""Dummy controllers for tests only. They are NOT paper baselines and are never listed
in a research-question config."""

from __future__ import annotations

import numpy as np


class ZeroController:
    """Always returns the zero action (tests only)."""

    is_stateful = False
    name = "dummy_zero"

    def __init__(self, act_dim: int) -> None:
        self.act_dim = act_dim

    def reset(self) -> None:
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(self.act_dim)


class RandomController:
    """Uniform random action in [low, high] (tests only)."""

    is_stateful = True
    name = "dummy_random"

    def __init__(self, low: np.ndarray, high: np.ndarray, seed: int = 0) -> None:
        self.low, self.high, self.seed = np.asarray(low, float), np.asarray(high, float), seed
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.rng.uniform(self.low, self.high)
