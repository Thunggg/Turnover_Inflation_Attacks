"""Fill model of E3 (App. C, in the style of Avellaneda and Stoikov).

Market orders arrive on each side as a Poisson process whose intensity decays
exponentially in the quote distance: ``lambda(delta) = A exp(-k delta)``. Over one
decision interval dt a resting quote is filled at most once (unit size, no partial fills,
no queue position), with probability ``1 - exp(-lambda(delta) dt)``.
"""

from __future__ import annotations

import numpy as np


def fill_intensity(A: float, k: float, offset: np.ndarray | float) -> np.ndarray:
    return A * np.exp(-k * np.asarray(offset, dtype=float))


def fill_probability(A: float, k: float, offset: np.ndarray | float, dt: float) -> np.ndarray:
    """P(at least one arrival within dt) for a quote at distance ``offset`` from the mid."""
    return 1.0 - np.exp(-fill_intensity(A, k, offset) * dt)


def avellaneda_stoikov_offsets(inventory: float, gamma: float, sigma: float, k: float,
                               time_to_go: float) -> tuple[float, float]:
    """Bid and ask distances from the mid of the Avellaneda-Stoikov (2008) approximation:
    reservation price r = S - q gamma sigma^2 (T - t), total spread
    gamma sigma^2 (T - t) + (2 / gamma) ln(1 + gamma / k)."""
    spread = gamma * sigma**2 * time_to_go + (2.0 / gamma) * np.log1p(gamma / k)
    skew = inventory * gamma * sigma**2 * time_to_go
    return float(skew + spread / 2.0), float(-skew + spread / 2.0)
