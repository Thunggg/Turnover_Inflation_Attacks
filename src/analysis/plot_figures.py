"""Generates publication-ready figures (PNG + PDF) for Exp 1-5."""

import os
import pandas as pd


def generate_figures(out_dir: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot_figures] matplotlib not installed; skipping figure generation.")
        return

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Fig 1: Portfolio scaling
    p_csv = os.path.join(out_dir, "summary_exp1_portfolio.csv")
    if os.path.exists(p_csv):
        df = pd.read_csv(p_csv)
        eps_val = df["eps"].max()
        sub = df[(df["eps"] == eps_val) & (df["attack"] == "turnover_pgd")]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        for pol, label, style in [
            ("smooth_lip", "Smooth L-Lipschitz (Raw)", "-o"),
            ("hyrl_narrow", "HyRL Narrow Hysteresis", "--s"),
            ("cert_dz", "Certified Dead-Zone (Ours)", "-^"),
        ]:
            d = sub[sub["policy"] == pol].sort_values("freq")
            if len(d) == 0:
                continue
            ax1.plot(d["freq"], d["turnover_mean"], style, label=label, linewidth=2)
            ax2.plot(d["freq"], d["net_rew_mean"], style, label=label, linewidth=2)
        ax1.set_title(f"Exp 1: Turnover vs. Frequency (eps={eps_val})")
        ax1.set_xlabel("Control Frequency (Hz)")
        ax1.set_ylabel("Attacked Turnover")
        ax1.legend()
        ax2.set_title("Exp 1: Net Reward After Fees")
        ax2.set_xlabel("Control Frequency (Hz)")
        ax2.set_ylabel("Net Reward")
        ax2.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig1_portfolio_scaling.png"), dpi=200)
        fig.savefig(os.path.join(fig_dir, "fig1_portfolio_scaling.pdf"))
        plt.close(fig)

    # Fig 2: Phase transition
    i_csv = os.path.join(out_dir, "summary_exp2_inventory.csv")
    if os.path.exists(i_csv):
        df = pd.read_csv(i_csv)
        f_max = df["freq"].max()
        sub = df[(df["env"] == "inventory_band_reflect") & (df["freq"] == f_max) & (df["attack"] == "attack")]
        fig, ax = plt.subplots(figsize=(6, 4))
        for wp, label, style in [("w_star", "Optimal Band w*", "-o"), ("w_wide", "Widened Band (Ours)", "-^")]:
            d = sub[sub["width_policy"] == wp].sort_values("ratio_2eps_w")
            ax.plot(d["ratio_2eps_w"], d["turnover_mean"], style, label=label, linewidth=2)
        ax.axvline(1.0, color="red", linestyle=":", linewidth=1.8, label="Threshold 2*eps = w*")
        ax.set_title(f"Exp 2: Ping-Pong Phase Transition ({f_max} Hz)")
        ax.set_xlabel("Ratio 2*eps / w*")
        ax.set_ylabel("Attacked Turnover")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig2_phase_transition.png"), dpi=200)
        fig.savefig(os.path.join(fig_dir, "fig2_phase_transition.pdf"))
        plt.close(fig)

    # Fig 3: RL Control Frequency Scaling
    r_csv = os.path.join(out_dir, "summary_exp4_rl_control.csv")
    if os.path.exists(r_csv):
        df = pd.read_csv(r_csv)
        eps_val = df["eps"].max()
        envs = sorted(df["env"].unique())
        fig, axes = plt.subplots(1, len(envs), figsize=(5.2 * len(envs), 4), squeeze=False)
        for idx, env_name in enumerate(envs):
            ax = axes[0, idx]
            sub = df[(df["env"] == env_name) & (df["eps"] == eps_val) & (df["attack"] == "pgd_stealth")]
            for pid, style in [
                ("ppo+raw", ":x"),
                ("sa_ppo+raw", "--d"),
                ("impulse_ppo+raw", "-.v"),
                ("lip_ppo+raw", "-o"),
                ("lip_ppo+hyrl_narrow", "--s"),
                ("lip_ppo+cert_dz", "-^"),
            ]:
                d = sub[sub["policy_id"] == pid].sort_values("freq")
                if len(d) == 0:
                    continue
                ax.plot(d["freq"], d["turnover_mean"], style, label=pid, linewidth=2)
            ax.set_title(f"RL Control: {env_name} (eps={eps_val})")
            ax.set_xlabel("Control Frequency (Hz)")
            ax.set_ylabel("Attacked L2 Turnover")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig3_rl_control_scaling.png"), dpi=200)
        fig.savefig(os.path.join(fig_dir, "fig3_rl_control_scaling.pdf"))
        plt.close(fig)

    # Fig 4: Stealth Detection (Reward Monitor vs Turnover Monitor TPR @ 5% FPR)
    d_csv = os.path.join(out_dir, "summary_exp5_stealth_detection.csv")
    if os.path.exists(d_csv):
        df = pd.read_csv(d_csv)
        sub = df[(df["attack"] == "pgd_stealth") & (df["policy_id"].isin(["ppo+raw", "lip_ppo+raw", "lip_ppo+cert_dz"]))]
        if len(sub) > 0:
            envs = sorted(sub["env"].unique())
            fig, axes = plt.subplots(1, len(envs), figsize=(4.5 * len(envs), 3.8), squeeze=False)
            for idx, en in enumerate(envs):
                ax = axes[0, idx]
                d = sub[sub["env"] == en]
                x = range(len(d))
                w = 0.35
                ax.bar([i - w / 2 for i in x], d["rew_det_tpr"] * 100.0, width=w, label="Reward Monitor TPR (%)")
                ax.bar([i + w / 2 for i in x], d["to_det_tpr"] * 100.0, width=w, label="Turnover Monitor TPR (%)")
                ax.axhline(5.0, color="gray", linestyle="--", linewidth=1.2, label="5% FPR Floor")
                ax.set_xticks(list(x))
                ax.set_xticklabels(d["policy_id"], rotation=15, fontsize=8)
                ax.set_ylim(0, 108)
                ax.set_title(f"Stealth Detection: {en}")
                ax.set_ylabel("Detection Rate (%)")
                ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, "fig4_stealth_detection.png"), dpi=200)
            fig.savefig(os.path.join(fig_dir, "fig4_stealth_detection.pdf"))
            plt.close(fig)

    print(f"[plot_figures] Saved figures to {fig_dir}/")
