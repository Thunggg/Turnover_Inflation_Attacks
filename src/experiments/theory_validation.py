"""Numerical validation of Theorems 1-3 (Sec. 4, Sec. 8.2-8.4, App. B).

Writes the three CSV files the paper's PGFPlots figures and Table 4 read, with exactly
the scaffold's names, columns and number formatting:

* ``thmA_frequency.csv`` (Figs. 3 and 6, Table 4): linear policy pi(x) = L x on the
  bounded-drift diffusion, TIA-Alt delta_k = (-1)^k eps, with and without the dead zone
  tau = 2 L eps + L mu, for every decision interval.
* ``thmB_phase.csv`` (Fig. 5 left): reset band of width w under the outward push, against
  eps / w, for two decision intervals; column ``bound_i`` is Theorem 2(i).
* ``thmB_frequency.csv`` (Fig. 5 right): the same count against frequency at eps = 0,
  0.2 w, 0.6 w and for the widened band w + 2 eps at eps = 0.6 w.

Ported from ``paper/code/tia/theory_sim.py`` with the same arithmetic and the same order
of random draws, so that the configuration ``configs/theory_validation.yaml`` regenerates
the draft CSVs. One change: ``sw_raw_att`` is counted instead of being set to the number
of steps (audit item P5); the two agree whenever every attacked step changes the action.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..methods.band_policy import reset_band_interventions
from ..methods.dead_zone import dead_zone_path
from ..processes.diffusions import bounded_ou_paths
from ..theory.bounds import thmB_upper, thmC_expected_bound

THM_A_FILE = "thmA_frequency.csv"
THM_B_PHASE_FILE = "thmB_phase.csv"
THM_B_FREQ_FILE = "thmB_frequency.csv"


def exp_A_C(rng: np.random.Generator, T: float, dts: list[float], eps: float, L: float, theta: float,
            sigma: float, margin: float, n_paths: int, clip: float = 2.0) -> list[dict[str, float]]:
    """Theorems 1 and 3 on the controlled diffusion for one seed (one row per dt)."""
    rows = []
    for dt in dts:
        n = int(round(T / dt))
        x = bounded_ou_paths(rng, n_paths, n, dt, theta, sigma, clip)
        sign = np.where(np.arange(n + 1) % 2 == 0, 1.0, -1.0)
        a_clean = L * x
        a_att = L * (x + eps * sign)
        to_clean = np.abs(np.diff(a_clean, axis=1)).sum(1)
        to_att = np.abs(np.diff(a_att, axis=1)).sum(1)
        loss_att = ((a_att - a_clean) ** 2).sum(1) * dt  # tracking loss (Sec. 4)
        tau = 2 * L * eps + L * margin  # Algorithm 1, line 1
        h_clean, sw_clean = dead_zone_path(a_clean, tau)
        h_att, sw_att = dead_zone_path(a_att, tau)
        to_wr_att = np.abs(np.diff(h_att, axis=1)).sum(1)
        loss_wr_att = ((h_att - a_clean) ** 2).sum(1) * dt
        sw_raw_att = (np.diff(a_att, axis=1) != 0).sum(1)
        rows.append(dict(dt=dt, freq=1 / dt,
                         to_clean=to_clean.mean(), to_att=to_att.mean(),
                         to_wr_att=to_wr_att.mean(),
                         # Eq. (5) with l = L, D = R and sum L|x_k - x_{k-1}| = clean turnover
                         lower_A=max((T / dt) * (2 * L * eps) - to_clean.mean(), 0.0),
                         upper_A=(T / dt) * (2 * L * eps) + to_clean.mean(),
                         loss_att=loss_att.mean(), loss_wr_att=loss_wr_att.mean(),
                         sw_wr_clean=sw_clean.mean(), sw_wr_att=sw_att.mean(),
                         sw_raw_att=float(sw_raw_att.mean())))
    return rows


def write_thm_a(out_dir: Path, cfg: dict[str, Any]) -> Path:
    T, eps, L = cfg["T"], cfg["eps"], cfg["L"]
    theta, sigma, margin, clip = cfg["theta"], cfg["sigma"], cfg["margin"], cfg.get("clip", 2.0)
    dts = [2.0 ** (-j) for j in cfg["dt_exponents"]]
    per_seed = [exp_A_C(np.random.default_rng(s), T, dts, eps, L, theta, sigma, margin, cfg["paths"], clip)
                for s in cfg["seeds"]]
    keys = list(per_seed[0][0].keys())
    d = margin  # tau / L - 2 eps
    path = out_dir / THM_A_FILE
    with open(path, "w") as f:
        f.write(",".join(keys + [k + "_std" for k in keys[2:]] + ["boundC"]) + "\n")
        for i, _dt in enumerate(dts):
            m = {k: np.mean([ps[i][k] for ps in per_seed]) for k in keys}
            sd = {k: np.std([ps[i][k] for ps in per_seed]) for k in keys[2:]}
            # Theorem 3(ii), adapted attack, scalar state, |drift| <= b = theta * clip
            boundC = thmC_expected_bound(T, d, theta * clip, sigma, adapted=True)
            f.write(",".join([f"{m[k]:.6g}" for k in keys] + [f"{sd[k]:.6g}" for k in keys[2:]]
                             + [f"{boundC:.6g}"]) + "\n")
    return path


def write_thm_b(out_dir: Path, cfg: dict[str, Any]) -> tuple[Path, Path]:
    w, Tb, sigma = cfg["w"], cfg["T"], cfg["sigma"]
    seeds_phase = [cfg["phase_seed_offset"] + s for s in cfg["seeds"]]
    seeds_freq = [cfg["freq_seed_offset"] + s for s in cfg["seeds"]]
    step = cfg["ratio_step"]
    ratios = np.round(np.arange(0.0, 1.0001, step), 3)
    p1 = out_dir / THM_B_PHASE_FILE
    with open(p1, "w") as f:
        f.write("ratio,eps,dt,count,count_std,rate,bound_i,pingpong\n")
        for dt in cfg["phase_dts"]:
            for r in ratios:
                e = r * w
                c = [reset_band_interventions(np.random.default_rng(s), Tb, dt, w, e, sigma, cfg["paths"]).mean()
                     for s in seeds_phase]
                bound = thmB_upper(sigma, Tb, w, e) if 2 * e < w else float("nan")
                f.write(f"{r},{e:.4g},{dt},{np.mean(c):.6g},{np.std(c):.6g},"
                        f"{np.mean(c) / Tb:.6g},{bound:.6g},{Tb / dt:.6g}\n")
    p2 = out_dir / THM_B_FREQ_FILE
    e_below, e_above = cfg["eps_below_ratio"] * w, cfg["eps_above_ratio"] * w
    with open(p2, "w") as f:
        f.write("dt,freq,count_clean,count_below,count_above,count_robust\n")
        for dt in [2.0 ** (-j) for j in cfg["freq_dt_exponents"]]:
            vals = []
            for ww, e in ((w, 0.0), (w, e_below), (w, e_above), (w + 2 * e_above, e_above)):
                c = [reset_band_interventions(np.random.default_rng(s), Tb, dt, ww, e, sigma, cfg["paths"]).mean()
                     for s in seeds_freq]
                vals.append(np.mean(c))
            f.write(f"{dt:.6g},{1 / dt:.6g}," + ",".join(f"{v:.6g}" for v in vals) + "\n")
    return p1, p2


def run_theory_validation(cfg: dict[str, Any], out_dir: Path) -> list[Path]:
    """Run both parts; ``cfg`` is the ``theory_validation`` section of a config."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pa = write_thm_a(out_dir, cfg["thm_a"])
    pb1, pb2 = write_thm_b(out_dir, cfg["thm_b"])
    return [pa, pb1, pb2]
