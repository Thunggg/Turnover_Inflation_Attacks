"""Diffusions.

``bounded_ou_paths`` is the plant of the motivating study (Sec. 4, App. B):
``dx = -theta * clip(x, -c, c) dt + sigma dW``, ``x_0 = 0``, Euler scheme with step dt.
The drift is bounded by ``theta * c``, so Assumption 1 holds with
``b_bar = theta * c`` and ``sigma_bar = sigma``.

The arithmetic and the order of random draws are kept identical to the scaffold
(``paper/code/tia/theory_sim.py::ou_paths``) so that the draft CSVs are regenerated
byte for byte (see ``audits/result_integrity_audit.md``).
"""

from __future__ import annotations

import numpy as np


def bounded_ou_paths(rng: np.random.Generator, n_paths: int, n_steps: int, dt: float,
                     theta: float, sigma: float, clip: float = 2.0) -> np.ndarray:
    """Euler paths of the bounded-drift OU process. Returns shape (n_paths, n_steps + 1)."""
    x = np.zeros((n_paths, n_steps + 1))
    s = sigma * np.sqrt(dt)
    for k in range(n_steps):
        x[:, k + 1] = (x[:, k] - theta * np.clip(x[:, k], -clip, clip) * dt
                       + s * rng.standard_normal(n_paths))
    return x


def bounded_ou_step(rng: np.random.Generator, x: np.ndarray | float, dt: float, theta: float,
                    sigma: float, clip: float = 2.0) -> np.ndarray:
    """One Euler step (used by the Gymnasium version of the plant)."""
    x = np.asarray(x, dtype=float)
    return x - theta * np.clip(x, -clip, clip) * dt + sigma * np.sqrt(dt) * rng.standard_normal(x.shape)


def brownian_increments(rng: np.random.Generator, shape: tuple[int, ...] | int, dt: float,
                        sigma: float = 1.0) -> np.ndarray:
    """Increments of sigma W over a step dt (variance sigma^2 dt)."""
    return sigma * np.sqrt(dt) * rng.standard_normal(shape)


def ou_exact_step(rng: np.random.Generator, x: np.ndarray | float, dt: float, theta: float,
                  stationary_std: float) -> np.ndarray:
    """Exact OU transition with mean reversion theta and stationary std (E1 signal)."""
    a = np.exp(-theta * dt)
    x = np.asarray(x, dtype=float)
    return a * x + stationary_std * np.sqrt(1.0 - a * a) * rng.standard_normal(x.shape)
