"""Seed statistics: mean and standard deviation over training seeds (as the draft reports),
percentile bootstrap confidence intervals and the interquartile mean with a stratified
bootstrap (in the style of rliable; implemented here to avoid the dependency)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def mean_std(x: ArrayLike) -> tuple[float, float]:
    """Mean and population standard deviation (np.std, ddof=0, as in the draft's CSVs)."""
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std())


def bootstrap_ci(x: ArrayLike, rng: np.random.Generator, n_boot: int = 2000, level: float = 0.95,
                 stat=np.mean) -> tuple[float, float]:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan"), float("nan")
    if a.size == 1:
        return float(a[0]), float(a[0])
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    boots = np.apply_along_axis(stat, 1, a[idx])
    lo, hi = np.quantile(boots, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def iqm(x: ArrayLike) -> float:
    """Interquartile mean: mean of the values between the 25th and 75th percentiles."""
    a = np.sort(np.asarray(x, dtype=float)[np.isfinite(np.asarray(x, dtype=float))])
    if a.size == 0:
        return float("nan")
    lo, hi = int(np.floor(0.25 * a.size)), int(np.ceil(0.75 * a.size))
    core = a[lo:hi] if hi > lo else a
    return float(core.mean())


def stratified_bootstrap_iqm(scores: np.ndarray, rng: np.random.Generator, n_boot: int = 2000,
                             level: float = 0.95) -> tuple[float, float, float]:
    """IQM over a (seeds x episodes) score matrix with a CI from resampling episodes within
    each seed and seeds with replacement (stratified bootstrap)."""
    s = np.asarray(scores, dtype=float)
    if s.ndim == 1:
        s = s[None, :]
    point = iqm(s.ravel())
    boots = np.empty(n_boot)
    for b in range(n_boot):
        seeds = np.asarray(rng.integers(0, s.shape[0], size=s.shape[0]))
        sample = np.concatenate([s[i, rng.integers(0, s.shape[1], size=s.shape[1])] for i in seeds])
        boots[b] = iqm(sample)
    lo, hi = np.quantile(boots, [(1 - level) / 2, (1 + level) / 2])
    return point, float(lo), float(hi)


def aggregate_seeds(df: pd.DataFrame, group: Sequence[str], metrics: Sequence[str], seed_col: str = "seed",
                    rng: np.random.Generator | None = None, n_boot: int = 1000) -> pd.DataFrame:
    """Per-seed means over episodes first, then mean, std and bootstrap CI over seeds."""
    rng = rng or np.random.default_rng(0)
    present = [m for m in metrics if m in df.columns]
    per_seed = df.groupby(list(group) + [seed_col], dropna=False)[present].mean().reset_index()
    rows = []
    for key, g in per_seed.groupby(list(group), dropna=False):
        row = dict(zip(group, key if isinstance(key, tuple) else (key,)))
        row["n_seeds"] = int(g[seed_col].nunique())
        for m in present:
            mu, sd = mean_std(g[m])
            lo, hi = bootstrap_ci(g[m], rng, n_boot)
            row.update({f"{m}_mean": mu, f"{m}_std": sd, f"{m}_ci_lo": lo, f"{m}_ci_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)
