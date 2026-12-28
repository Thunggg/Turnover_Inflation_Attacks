"""Detectability study of RQ5: one-sided CUSUM tests (Page, 1954) on per-step task reward
(detects a drop) and on per-step action change (detects a rise), with thresholds calibrated
on clean episodes to a matched per-episode false-alarm probability, and detection delays
measured from the attack onset.

Statistic: S_0 = 0, S_k = max(0, S_{k-1} + (z_k - mu_0) / sd_0 - k_ref), alarm when S_k > h.
mu_0, sd_0 are estimated on clean episodes; h is the (1 - alpha) quantile of max_k S_k over
clean episodes, so each detector raises a false alarm in a fraction alpha of clean episodes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def cusum(z: np.ndarray, mu0: float, sd0: float, k_ref: float = 0.5) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    s = np.zeros(z.size)
    acc = 0.0
    sd = sd0 if sd0 > 0 else 1.0
    for i, v in enumerate(z):
        acc = max(0.0, acc + (v - mu0) / sd - k_ref)
        s[i] = acc
    return s


@dataclass
class CusumDetector:
    mu0: float
    sd0: float
    h: float
    k_ref: float
    alpha: float
    direction: int  # +1 detects an increase of z, -1 a decrease

    def statistic(self, z: np.ndarray) -> np.ndarray:
        return cusum(self.direction * np.asarray(z, dtype=float), self.direction * self.mu0, self.sd0, self.k_ref)

    def first_alarm(self, z: np.ndarray) -> int:
        idx = np.flatnonzero(self.statistic(z) > self.h)
        return int(idx[0]) if idx.size else -1


def calibrate(clean_series: Sequence[np.ndarray], alpha: float = 0.05, k_ref: float = 0.5,
              direction: int = 1) -> CusumDetector:
    allz = np.concatenate([np.asarray(s, dtype=float) for s in clean_series])
    mu0, sd0 = float(allz.mean()), float(allz.std())
    det = CusumDetector(mu0, sd0, np.inf, k_ref, alpha, direction)
    maxima = [float(det.statistic(s).max()) if len(s) else 0.0 for s in clean_series]
    det.h = float(np.quantile(maxima, 1.0 - alpha))
    return det


def detection_delay(det: CusumDetector, series: np.ndarray, onset: int) -> tuple[float, bool]:
    """Steps from onset to the first alarm at or after onset; censored at the episode end
    (returns (N - onset, False)) when no alarm is raised."""
    s = det.statistic(series)
    idx = np.flatnonzero(s[onset:] > det.h)
    if idx.size:
        return float(idx[0]), True
    return float(len(series) - onset), False


def obs_diff_series(seen_obs: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-step scaled l_inf first difference ||(x_k - x_{k-1}) / scale||_inf."""
    obs = np.asarray(seen_obs, dtype=float)
    s = np.maximum(np.asarray(scale, dtype=float), 1e-12)
    out = np.zeros(len(obs), dtype=float)
    if len(obs) > 1:
        diff = np.abs((obs[1:] - obs[:-1]) / s[None, :])
        out[1:] = diff.max(axis=1)
    return out


def obs_second_diff_series(seen_obs: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-step scaled second difference ||(x_k - 2 x_{k-1} + x_{k-2}) / scale||_inf
    (high-pass / Nyquist frequency detector targeting alternating perturbations)."""
    obs = np.asarray(seen_obs, dtype=float)
    s = np.maximum(np.asarray(scale, dtype=float), 1e-12)
    out = np.zeros(len(obs), dtype=float)
    if len(obs) > 2:
        d2 = np.abs((obs[2:] - 2.0 * obs[1:-1] + obs[:-2]) / s[None, :])
        out[2:] = d2.max(axis=1)
    return out


def obs_anticorr_series(seen_obs: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-step negative lag-1 step inner product -<dx_k, dx_{k-1}> in scaled coordinates
    (spikes positively under alternating +-eps square waves; zero-mean under white noise)."""
    obs = np.asarray(seen_obs, dtype=float)
    s = np.maximum(np.asarray(scale, dtype=float), 1e-12)
    out = np.zeros(len(obs), dtype=float)
    if len(obs) > 2:
        dx = (obs[1:] - obs[:-1]) / s[None, :]
        out[2:] = -np.sum(dx[1:] * dx[:-1], axis=1)
    return out
