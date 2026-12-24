"""Numerical solvers that cross-check Proposition 1.

* ``dynkin_fd``: finite-difference solution of the boundary-value problems used in the
  proof of Proposition 1, ``(sigma^2/2) f'' = -y^2`` and ``(sigma^2/2) tau'' = -1`` on
  (-w, w) with zero boundary values (second-order central differences, tridiagonal solve;
  the scheme is monotone and consistent, and the error is O(grid step^2)).
* ``band_cost_fd``: g(w) from the two solutions, ``(K + h f(0)) / tau(0)`` (renewal-reward).
* ``band_cost_monte_carlo``: long-run cost of the discretely monitored reset band; it
  converges to the continuous-monitoring g(w) as dt -> 0 (overshoot bias of order sqrt(dt)).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded


def _solve_poisson(w: float, sigma: float, n: int, rhs_fn) -> tuple[np.ndarray, np.ndarray]:
    """Solve (sigma^2/2) u'' = -rhs(y) on (-w, w), u(+-w) = 0, with n interior points."""
    y = np.linspace(-w, w, n + 2)
    h = y[1] - y[0]
    interior = y[1:-1]
    c = sigma**2 / (2.0 * h * h)
    ab = np.zeros((3, n))
    ab[0, 1:] = c
    ab[1, :] = -2.0 * c
    ab[2, :-1] = c
    u = solve_banded((1, 1), ab, -rhs_fn(interior))
    return y, np.concatenate([[0.0], u, [0.0]])


def dynkin_fd(w: float, sigma: float, n: int) -> tuple[float, float]:
    """Return (f(0), tau(0)): expected integrated y^2 and expected exit time from 0."""
    if n % 2 == 0:
        n += 1  # put a grid point at y = 0
    y, f = _solve_poisson(w, sigma, n, lambda v: v**2)
    _, tau = _solve_poisson(w, sigma, n, lambda v: np.ones_like(v))
    mid = len(y) // 2
    return float(f[mid]), float(tau[mid])


def band_cost_fd(w: float, K: float, sigma: float, h: float, n: int) -> float:
    f0, tau0 = dynkin_fd(w, sigma, n)
    return (K + h * f0) / tau0


def band_cost_monte_carlo(rng: np.random.Generator, w: float, K: float, sigma: float, h: float, dt: float,
                          T: float, n_paths: int) -> tuple[float, float]:
    """Mean and standard error of the long-run cost per unit time of the reset band
    (reset to 0 when |y| >= w), discrete monitoring every dt, no attack."""
    n = int(round(T / dt))
    y = np.zeros(n_paths)
    cost = np.zeros(n_paths)
    for _ in range(n):
        y = y + sigma * np.sqrt(dt) * rng.standard_normal(n_paths)
        hit = np.abs(y) >= w
        cost += K * hit
        y = np.where(hit, 0.0, y)
        cost += h * y**2 * dt
    per_time = cost / T
    return float(per_time.mean()), float(per_time.std(ddof=1) / np.sqrt(n_paths))
