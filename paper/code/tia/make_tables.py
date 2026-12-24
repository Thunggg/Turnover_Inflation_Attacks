"""Aggregate results/rl/*.csv into the CSV files that the LaTeX tables and plots read.

  python -m tia.make_tables ../results/rl/rq2_defenses.csv ../results/rl/main_table.csv

Output: one row per (env, controller) with mean and std over seeds of induced turnover,
induced fees and clean task return at the highest frequency and the reference eps.
"""
import sys
import pandas as pd


def main(src, dst, eps=0.05, attack="fd"):
    df = pd.read_csv(src)
    df = df[(df.eps == eps) & (df.attack == attack) & (df.dt == df.dt.min())]
    g = df.groupby(["env", "controller"])[["turnover_induced", "fees_induced", "task_return_clean"]]
    out = g.agg(["mean", "std"])
    out.columns = ["_".join(c) for c in out.columns]
    out.reset_index().to_csv(dst, index=False)
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
