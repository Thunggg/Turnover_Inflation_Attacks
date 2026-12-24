"""Aggregates per-seed CSV outputs into mean +/- std tables."""

import os
import pandas as pd


def summarize_results(out_dir: str) -> str:
    lines = ["=" * 88, "R02 EXPERIMENT SUMMARY TABLES (MULTI-SEED AGGREGATED)", "=" * 88]

    p_path = os.path.join(out_dir, "exp1_portfolio.csv")
    if os.path.exists(p_path):
        df = pd.read_csv(p_path)
        g = df.groupby(["eps", "freq", "policy", "attack"], as_index=False).agg(
            base_rew_mean=("base_reward", "mean"),
            turnover_mean=("turnover", "mean"),
            turnover_std=("turnover", "std"),
            fees_mean=("fees", "mean"),
            net_rew_mean=("net_reward", "mean"),
        )
        g.to_csv(os.path.join(out_dir, "summary_exp1_portfolio.csv"), index=False)
        lines.append("\n[EXP 1] Portfolio (eps=max, clean vs turnover_pgd):")
        sub = g[(g["eps"] == g["eps"].max()) & (g["attack"].isin(["clean", "turnover_pgd"]))]
        lines.append(sub.to_string(index=False))

    i_path = os.path.join(out_dir, "exp2_inventory.csv")
    if os.path.exists(i_path):
        df = pd.read_csv(i_path)
        g = df.groupby(["env", "freq", "ratio_2eps_w", "width_policy", "attack"], as_index=False).agg(
            turnover_mean=("turnover", "mean"),
            turnover_std=("turnover", "std"),
            switches_mean=("switches", "mean"),
            net_rew_mean=("net_reward", "mean"),
        )
        g.to_csv(os.path.join(out_dir, "summary_exp2_inventory.csv"), index=False)
        lines.append("\n[EXP 2] Inventory Band Phase Transition (max freq, attack):")
        sub = g[(g["freq"] == g["freq"].max()) & (g["attack"] == "attack") & (g["env"] == "inventory_band_reflect")]
        lines.append(sub.to_string(index=False))

    m_path = os.path.join(out_dir, "exp3_market_making.csv")
    if os.path.exists(m_path):
        df = pd.read_csv(m_path)
        g = df.groupby(["freq", "policy", "attack"], as_index=False).agg(
            gross_pnl=("gross_pnl", "mean"),
            fees=("fees", "mean"),
            net_pnl=("net_pnl", "mean"),
            turnover=("turnover", "mean"),
            exhaust_rate=("budget_exhausted_rate", "mean"),
            survival=("survival_fraction", "mean"),
        )
        g.to_csv(os.path.join(out_dir, "summary_exp3_market_making.csv"), index=False)
        lines.append("\n[EXP 3] Market Making with Fee Budget:")
        lines.append(g.to_string(index=False))

    r_path = os.path.join(out_dir, "exp4_rl_control.csv")
    if os.path.exists(r_path):
        df = pd.read_csv(r_path)
        g = df.groupby(["env", "eps", "freq", "policy_id", "attack"], as_index=False).agg(
            return_mean=("return", "mean"),
            return_std=("return", "std"),
            turnover_mean=("turnover", "mean"),
            turnover_std=("turnover", "std"),
            switches_mean=("switches", "mean"),
            wear_mean=("wear_cost", "mean"),
        )
        g.to_csv(os.path.join(out_dir, "summary_exp4_rl_control.csv"), index=False)
        lines.append("\n[EXP 4] RL Continuous Control (max freq, max eps):")
        sub = g[(g["freq"] == g["freq"].max()) & (g["eps"] == g["eps"].max())]
        lines.append(sub.to_string(index=False))

    report = "\n".join(lines)
    with open(os.path.join(out_dir, "summary_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    return report
