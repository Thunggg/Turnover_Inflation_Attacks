#!/usr/bin/env python3
"""
Main CLI runner for R02 v2 Unified Paper Experiment Suite:
    Turnover-Inflation Attacks and Certified Dead Zones

Features in v2:
  - Fixed Impulse-PPO training calibration (positive gate init + scaled training penalty)
  - Hopper aligned to exact 500 Hz physics divisors [50, 100, 125, 250] Hz + 600 PPO updates w/ LR annealing
  - Built-in Exp 5 Stealth Anomaly Detection (Reward vs Turnover monitor TPR @ 5% FPR)
  - Automatic SHA-256 code fingerprint saved in run_config.json for reproducibility
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import pandas as pd
import torch

from experiments.r02_config import RunConfig, get_preset
from envs.portfolio_env import run_portfolio_experiment
from envs.inventory_env import run_inventory_experiment
from envs.market_making_env import run_market_making_experiment
from envs.control_envs import is_hopper_available
from agents.ppo_trainer import train_rl_policy, evaluate_rl_policy
from analysis.summarize import summarize_results
from analysis.plot_figures import generate_figures


def _compute_code_hash(root_dir: str) -> str:
    h = hashlib.sha256()
    skip_parts = {"results", "outputs", "ec2_results", "r02_paper_experiments_v2", "__pycache__", ".git"}
    for dirpath, _, filenames in sorted(os.walk(root_dir)):
        rel_dir = os.path.relpath(dirpath, root_dir)
        if any(part in skip_parts or part.startswith("results") for part in rel_dir.split(os.sep)):
            continue
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                fp = os.path.join(dirpath, fn)
                h.update(os.path.relpath(fp, root_dir).encode("utf-8"))
                with open(fp, "rb") as f:
                    h.update(f.read())
    return h.hexdigest()


def _append_or_write_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)


def _rl_worker(task: dict) -> List[Dict]:
    torch.set_num_threads(1)
    env_name = task["env_name"]
    algo = task["algo"]
    seed = task["seed"]
    cfg: RunConfig = task["cfg"]
    ckpt_path = task["ckpt_path"]

    train_freq = cfg.rl_train_freq_by_env[env_name]
    n_updates = cfg.rl_train_updates_by_env[env_name]
    eval_freqs = cfg.rl_freqs_by_env[env_name]

    t0 = time.time()
    policy = train_rl_policy(
        env_name=env_name,
        algo=algo,
        seed=seed,
        train_freq=train_freq,
        n_updates=n_updates,
        rollout_steps=cfg.rl_rollout_steps,
        lip_budget=cfg.rl_lip_budget,
        adv_eps=max(cfg.rl_eps_list),
        switch_cost_prop=cfg.rl_switch_cost_prop,
        switch_cost_fixed=cfg.rl_switch_cost_fixed,
        impulse_train_cost_scale=cfg.rl_impulse_train_cost_scale,
        device=cfg.device,
    )
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save(policy.state_dict(), ckpt_path)

    rows = evaluate_rl_policy(
        policy=policy,
        env_name=env_name,
        algo=algo,
        seed=seed,
        freqs=eval_freqs,
        eps_list=cfg.rl_eps_list,
        n_episodes=cfg.rl_eval_episodes,
        dz_margin=cfg.rl_dz_margin,
        pgd_steps=cfg.rl_pgd_steps,
        switch_cost_prop=cfg.rl_switch_cost_prop,
        switch_cost_fixed=cfg.rl_switch_cost_fixed,
        device=cfg.device,
    )
    print(
        f"  [RL done] env={env_name:<14} algo={algo:<11} seed={seed} "
        f"L={policy.exact_lipschitz_bound():.2f} ({time.time() - t0:.1f}s)"
    )
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="R02 v2 Unified Paper Experiment Suite")
    p.add_argument("--mode", choices=["smoke", "paper"], default="smoke")
    p.add_argument(
        "--exps",
        nargs="+",
        choices=["portfolio", "inventory", "mm", "rl"],
        default=["portfolio", "inventory", "mm", "rl"],
    )
    p.add_argument("--rl-envs", nargs="+", default=None, help="Override RL env list (e.g., hopper).")
    p.add_argument("--rl-algos", nargs="+", default=None, help="Override RL algo list (e.g., impulse_ppo).")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_preset(args.mode, device=args.device)
    if args.seeds is not None:
        cfg.seeds = args.seeds
    if args.rl_envs is not None:
        cfg.rl_envs = args.rl_envs
    if args.rl_algos is not None:
        cfg.rl_algos = args.rl_algos
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    cfg.resume = args.resume

    os.makedirs(cfg.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(cfg.out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    code_hash = _compute_code_hash(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    meta = dict(cfg.__dict__)
    meta["code_sha256"] = code_hash
    with open(os.path.join(cfg.out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    t_start = time.time()
    print(
        f"=== R02 v2 Suite | mode={cfg.mode} | seeds={cfg.seeds} | device={cfg.device} "
        f"| workers={args.workers} | hash={code_hash[:12]} ==="
    )

    if "portfolio" in args.exps:
        print("\n[1/4] Running Exp 1: Portfolio with proportional & fixed fees + stealth detection...")
        all_rows = []
        for s in cfg.seeds:
            all_rows.extend(
                run_portfolio_experiment(
                    freqs=cfg.port_freqs,
                    eps_list=cfg.port_eps_list,
                    n_episodes=cfg.port_episodes,
                    T=cfg.port_T,
                    L=cfg.port_L,
                    margin=cfg.port_margin,
                    prop_fee=cfg.port_prop_fee,
                    fixed_fee=cfg.port_fixed_fee,
                    seed=s,
                )
            )
        pd.DataFrame(all_rows).to_csv(os.path.join(cfg.out_dir, "exp1_portfolio.csv"), index=False)

    if "inventory" in args.exps:
        print("\n[2/4] Running Exp 2: (s, S) Inventory & No-Trade Band Phase Transition...")
        all_rows = []
        for s in cfg.seeds:
            all_rows.extend(
                run_inventory_experiment(
                    w_star=cfg.inv_w_star,
                    ratios=cfg.inv_ratios,
                    freqs=cfg.inv_freqs,
                    n_episodes=cfg.inv_episodes,
                    wide_margin=cfg.inv_wide_margin,
                    seed=s,
                )
            )
        pd.DataFrame(all_rows).to_csv(os.path.join(cfg.out_dir, "exp2_inventory.csv"), index=False)

    if "mm" in args.exps:
        print("\n[3/4] Running Exp 3: Hawkes Market Making with Fee Budget...")
        all_rows = []
        for s in cfg.seeds:
            all_rows.extend(
                run_market_making_experiment(
                    freqs=cfg.mm_freqs,
                    n_episodes=cfg.mm_episodes,
                    T=cfg.mm_T,
                    eps=cfg.mm_eps,
                    fee_budget=cfg.mm_fee_budget,
                    prop_fee=cfg.mm_prop_fee,
                    fixed_fee=cfg.mm_fixed_fee,
                    hawkes_n=cfg.mm_hawkes_n,
                    seed=s,
                )
            )
        pd.DataFrame(all_rows).to_csv(os.path.join(cfg.out_dir, "exp3_market_making.csv"), index=False)

    if "rl" in args.exps:
        print("\n[4/4] Running Exp 4 & 5: RL Continuous Control + Stealth Detection...")
        rl_csv = os.path.join(cfg.out_dir, "exp4_rl_control.csv")
        completed_keys = set()
        if cfg.resume and os.path.exists(rl_csv):
            prev_df = pd.read_csv(rl_csv)
            for _, r in prev_df[["env", "algo", "seed"]].drop_duplicates().iterrows():
                completed_keys.add((str(r["env"]), str(r["algo"]), int(r["seed"])))
            print(f"  [resume] Skipping {len(completed_keys)} completed (env, algo, seed) jobs.")
        elif os.path.exists(rl_csv):
            os.remove(rl_csv)

        active_envs = []
        for en in cfg.rl_envs:
            if en == "hopper" and not is_hopper_available():
                print("  [note] Gymnasium MuJoCo Hopper not installed locally; skipping 'hopper'.")
                continue
            active_envs.append(en)

        tasks = []
        for en in active_envs:
            for algo in cfg.rl_algos:
                for s in cfg.seeds:
                    if (en, algo, s) in completed_keys:
                        continue
                    tasks.append({
                        "env_name": en,
                        "algo": algo,
                        "seed": s,
                        "cfg": cfg,
                        "ckpt_path": os.path.join(ckpt_dir, f"{en}_{algo}_s{s}.pt"),
                    })

        print(f"  Queued {len(tasks)} RL jobs across envs={active_envs}, algos={cfg.rl_algos}.")
        if args.workers <= 1 or len(tasks) <= 1:
            torch.set_num_threads(1)
            for t in tasks:
                rows = _rl_worker(t)
                _append_or_write_csv(rl_csv, rows)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                for rows in ex.map(_rl_worker, tasks):
                    _append_or_write_csv(rl_csv, rows)

    print("\n[Post-processing] Aggregating summary tables and plotting figures...")
    report = summarize_results(cfg.out_dir)
    generate_figures(cfg.out_dir)
    print(report)
    print(f"\nAll done in {time.time() - t_start:.1f}s. Outputs saved in: {cfg.out_dir}/")


if __name__ == "__main__":
    main()
