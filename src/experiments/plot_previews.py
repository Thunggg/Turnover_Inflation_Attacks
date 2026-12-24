"""Matplotlib previews of a run's outputs (the paper's figures are PGFPlots and read the
exported CSVs). Previews of synthetic runs carry the label "synthetic smoke-test output,
not a paper result" in the title and the file name."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ..utils.provenance import SYNTHETIC_LABEL, load_run_record  # noqa: E402
from .theory_validation import THM_A_FILE, THM_B_FREQ_FILE, THM_B_PHASE_FILE  # noqa: E402


def _label(run_dir: Path) -> tuple[str, str]:
    rec = load_run_record(run_dir)
    if rec.get("result_type") == "synthetic_smoke_test":
        return SYNTHETIC_LABEL, "synthetic_smoke_test_"
    return f"preview of real_experiment run {rec.get('run_id')}", ""


def make_previews(run_dir: Path, out_dir: Path) -> list[Path]:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label, prefix = _label(run_dir)
    written = []

    def save(fig, name):
        fig.suptitle(label, fontsize=8, color="red" if prefix else "black")
        p = out_dir / f"{prefix}{name}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)

    if (run_dir / THM_A_FILE).exists():
        a = pd.read_csv(run_dir / THM_A_FILE)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        ax[0].loglog(a.freq, a.to_att, "r^--", label="raw, attacked")
        ax[0].loglog(a.freq, a.to_clean, "bo-", label="raw, clean")
        ax[0].loglog(a.freq, a.to_wr_att, "gs-", label="dead zone, attacked")
        ax[0].set_xlabel("1/dt")
        ax[0].set_ylabel("turnover")
        ax[0].legend(fontsize=7)
        ax[1].loglog(a.freq, a.sw_raw_att, "r^--", label="raw, attacked")
        ax[1].loglog(a.freq, a.boundC, "m-.", label="Thm 3(ii) bound")
        ax[1].loglog(a.freq, a.sw_wr_att, "gs-", label="dead zone, attacked")
        ax[1].loglog(a.freq, a.sw_wr_clean, "bo-", label="dead zone, clean")
        ax[1].set_xlabel("1/dt")
        ax[1].set_ylabel("action changes")
        ax[1].legend(fontsize=7)
        save(fig, "fig3_fig6_frequency")
    if (run_dir / THM_B_PHASE_FILE).exists():
        b = pd.read_csv(run_dir / THM_B_PHASE_FILE)
        f = pd.read_csv(run_dir / THM_B_FREQ_FILE)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        for dt, g in b.groupby("dt"):
            ax[0].semilogy(g.ratio, g["count"], marker="o", label=f"dt={dt:g}")
        ax[0].semilogy(b[b.dt == b.dt.min()].ratio, b[b.dt == b.dt.min()].bound_i, "m-.", label="Thm 2(i) bound")
        ax[0].axvline(0.5, color="k", ls="--", lw=0.8)
        ax[0].set_xlabel("eps / w")
        ax[0].set_ylabel("interventions")
        ax[0].legend(fontsize=7)
        for col in ("count_clean", "count_below", "count_above", "count_robust"):
            ax[1].loglog(f.freq, f[col], marker="o", label=col)
        ax[1].set_xlabel("1/dt")
        ax[1].legend(fontsize=7)
        save(fig, "fig5_band")
    if (run_dir / "summary.csv").exists():
        s = pd.read_csv(run_dir / "summary.csv")
        if "turnover_induced_mean" in s and s["dt"].nunique() > 1:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            for (env, ctrl, att, eps), g in s.groupby(["env", "controller", "attack", "eps"]):
                g = g.sort_values("dt")
                ax.loglog(
                    1 / g.dt, g.turnover_induced_mean.clip(lower=1e-9), marker="o", label=f"{env}/{ctrl}/{att}/{eps:g}"
                )
            ax.set_xlabel("1/dt")
            ax.set_ylabel("induced turnover")
            ax.legend(fontsize=5)
            save(fig, "rl_scaling")
        if "switch_ratio_att_mean" in s and (s["attack"] == "tia_adaptive").any():
            fig, ax = plt.subplots(figsize=(5, 3.5))
            for (env, ctrl), g in s[s["attack"] == "tia_adaptive"].groupby(["env", "controller"]):
                g = g.sort_values("eps")
                ax.plot(g.eps / 0.05, g.switch_ratio_att_mean, marker="o", label=f"{env}/{ctrl}")
            ax.axvline(1.0, color="k", ls="--", lw=0.8)
            ax.set_xlabel("eps_att / eps_cert")
            ax.set_ylabel("switches / M_d")
            ax.legend(fontsize=6)
            save(fig, "fig7_adaptive")
        if "turnover_induced_mean" in s:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            t = s.groupby(["controller"])["turnover_induced_mean"].mean().sort_values()
            ax.barh(list(t.index), t.to_numpy(dtype=float))
            ax.set_xlabel("induced turnover (mean over cells)")
            save(fig, "rl_controllers")
    return written
