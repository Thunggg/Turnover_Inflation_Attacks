"""Definition 1 (oscillation count) and the counts used by Theorem 3.

``M_d(x)`` is the largest m with times t_0 < ... < t_m and ||x_{t_i} - x_{t_{i-1}}||_inf >= d.
For a sampled path the exact value is the longest such chain over the sample times,
computed by dynamic programming in O(N^2 n). Because the dead zone switches only at
sample times, its switch count is at most the sampled ``M_d`` (Theorem 3(i)), which is in
turn at most the continuous-time ``M_d``.

``greedy_upper_bound`` gives an O(N) sound upper bound for long paths: every chain
interval contains one of the greedy times at threshold d/2 (proof of Theorem 3(ii)).
"""

from __future__ import annotations

import numpy as np

DEFAULT_MAX_POINTS = 20_000


def _as_path(path: np.ndarray) -> np.ndarray:
    p = np.asarray(path, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if p.ndim != 2:
        raise ValueError("path must have shape (N,) or (N, n)")
    return p


def oscillation_count(path: np.ndarray, d: float, max_points: int = DEFAULT_MAX_POINTS) -> int:
    """Exact M_d of a sampled path (Definition 1)."""
    if d <= 0:
        raise ValueError("d must be positive")
    p = _as_path(path)
    n = p.shape[0]
    if n > max_points:
        raise ValueError(f"path has {n} points; exact O(N^2) count limited to {max_points}. "
                         "Use greedy_upper_bound for long paths.")
    best = np.zeros(n, dtype=np.int64)
    for j in range(1, n):
        dist = np.max(np.abs(p[:j] - p[j]), axis=1)
        valid = dist >= d
        if valid.any():
            best[j] = best[:j][valid].max() + 1
    return int(best.max()) if n else 0


def greedy_times(path: np.ndarray, threshold: float) -> np.ndarray:
    """theta_0 = 0, theta_{i+1} = first index with ||x - x_{theta_i}||_inf >= threshold."""
    p = _as_path(path)
    times = [0]
    anchor = p[0]
    for j in range(1, p.shape[0]):
        if np.max(np.abs(p[j] - anchor)) >= threshold:
            times.append(j)
            anchor = p[j]
    return np.asarray(times)


def greedy_upper_bound(path: np.ndarray, d: float) -> int:
    """Sound upper bound on M_d: the number of greedy times at threshold d/2 after t_0."""
    return int(len(greedy_times(path, d / 2.0)) - 1)


def greedy_lower_bound(path: np.ndarray, d: float) -> int:
    """A valid chain (greedy at threshold d), hence a lower bound on M_d."""
    return int(len(greedy_times(path, d)) - 1)


def brute_force_oscillation_count(path: np.ndarray, d: float) -> int:
    """Exhaustive search over subsets (tests only, N <= 12)."""
    p = _as_path(path)
    n = p.shape[0]
    if n > 12:
        raise ValueError("brute force limited to 12 points")
    best = 0
    for mask in range(1, 1 << n):
        idx = [i for i in range(n) if mask >> i & 1]
        ok = all(np.max(np.abs(p[idx[i]] - p[idx[i - 1]])) >= d for i in range(1, len(idx)))
        if ok:
            best = max(best, len(idx) - 1)
    return best
