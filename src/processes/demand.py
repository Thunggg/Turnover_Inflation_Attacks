"""Demand process of E2 (App. C): gamma-distributed, non-negative increments with mean
``rate * dt`` and variance ``vol^2 * dt``. Non-negativity is what Proposition 2 needs."""

from __future__ import annotations

import numpy as np


def gamma_params(rate: float, vol: float, dt: float) -> tuple[float, float]:
    """Shape and scale of the gamma increment with the stated mean and variance."""
    if rate <= 0 or vol <= 0 or dt <= 0:
        raise ValueError("rate, vol and dt must be positive")
    shape = rate**2 * dt / vol**2
    scale = vol**2 / rate
    return shape, scale


def gamma_demand(rng: np.random.Generator, rate: float, vol: float, dt: float,
                 size: int | None = None) -> np.ndarray | float:
    shape, scale = gamma_params(rate, vol, dt)
    return rng.gamma(shape, scale, size=size)
