"""Metrics of Sec. 8.1 (turnover, switch count, fees, task return, fee-inclusive return;
clean, attacked and paired difference), the tracking loss of Sec. 4, and the certificate
ratio of RQ3/RQ4 (switches / M_d of the true-state path)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..envs.base import SWITCH_TOL
from ..theory.oscillation import greedy_upper_bound, oscillation_count

EPISODE_METRICS = ("task_return", "net_return", "turnover", "switches", "fees")


def turnover(actions: np.ndarray, semantics: str = "level") -> float:
    """TO_N = sum_k ||a_k - a_{k-1}||_1 (level) or sum_k ||a_k||_1 (impulse) over k = 1..N.
    ``actions`` has shape (N + 1, m) for level semantics (a_0 included), (N, m) for impulse."""
    a = np.asarray(actions, dtype=float)
    a = a[:, None] if a.ndim == 1 else a
    if semantics == "level":
        return float(np.abs(np.diff(a, axis=0)).sum())
    return float(np.abs(a).sum())


def switch_count(actions: np.ndarray, semantics: str = "level", tol: float = SWITCH_TOL) -> int:
    """SW_N = number of k with ||a_k - a_{k-1}||_1 > tol (level) or ||a_k||_1 > tol (impulse)."""
    a = np.asarray(actions, dtype=float)
    a = a[:, None] if a.ndim == 1 else a
    u = np.diff(a, axis=0) if semantics == "level" else a
    return int(np.sum(np.abs(u).sum(axis=1) > tol))


def fees(turnover_value: float, switches: float, kappa: float, K: float) -> float:
    """C_N = kappa TO_N + K SW_N (Eq. (1))."""
    return kappa * turnover_value + K * switches


def tracking_loss(executed: np.ndarray, target: np.ndarray, dt: float) -> float:
    """Sec. 4 reward-loss proxy: sum_k (a_k - pi(x_k))^2 dt."""
    d = np.asarray(executed, dtype=float) - np.asarray(target, dtype=float)
    return float((d**2).sum() * dt)


def discounted_return(rewards: Sequence[float], gamma: float) -> float:
    r = np.asarray(rewards, dtype=float)
    return float(np.sum(r * gamma ** np.arange(len(r))))


def paired_difference(attacked: dict[str, float], clean: dict[str, float],
                      keys: Sequence[str] = EPISODE_METRICS) -> dict[str, float]:
    """Attack-induced quantity = attacked - clean on the same plant-noise seed (Sec. 7)."""
    return {f"{k}_induced": float(attacked[k] - clean[k]) for k in keys}


def certified_count(true_path: np.ndarray, scale: np.ndarray, d: float, exact_limit: int = 20_000) -> tuple[float, str]:
    """M_d of the scaled true-state path: exact if short enough, else the sound greedy upper
    bound. Returns (value, method)."""
    z = np.asarray(true_path, dtype=float) / np.asarray(scale, dtype=float)
    if not np.isfinite(d) or d <= 0:
        return float("nan"), "none"
    if z.shape[0] <= exact_limit:
        return float(oscillation_count(z, d, max_points=exact_limit)), "exact"
    return float(greedy_upper_bound(z, d)), "greedy_upper"
