#!/usr/bin/env python
"""Targeted local audits addressing Mock USENIX Security '27 Review Must-Fix items:
  1. Exact Proposition 3(ii) count-bound M_{mu_a / L_glob}(x) vs N for CDZ-IBP at dt0/4 (5 seeds x 50 ep).
  2. Action-rate-aware throttled attacker (low-and-slow duty cycle / amplitude scaling) vs
     clean-calibrated Action-change CUSUM (5% FA) on Portfolio, Pendulum, and Hopper (5 seeds x 50 ep).
"""

from __future__ import annotations

import concurrent.futures as cf
import gc
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from tia.agents.policies import mlp_spec_from_sb3
from tia.attacks.base import target_view
from tia.attacks.tia_pgd import TIAPGD
from tia.envs.registry import ENV_SPECS, env_attr
from tia.experiments.evaluation import run_episode
from tia.experiments.factory import (
    CellContext,
    build_controller,
    ensure_critic,
    obs_scale_for,
    threat_model_for,
)
from tia.methods.dead_zone import IBPDeadZoneWrapper
from tia.methods.lipschitz import mlp_lipschitz_bound


def oscillation_count(z: np.ndarray, d: float) -> int:
    """Exact greedy d-oscillation count M_d(z) in l_inf norm along discrete path z."""
    if len(z) < 2 or d <= 0:
        return 0
    cnt = 0
    anchor = z[0]
    for k in range(1, len(z)):
        if float(np.max(np.abs(z[k] - anchor))) >= d:
            cnt += 1
            anchor = z[k]
    return cnt


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


# ------------------------------------------------------------------ 1. Prop 3 count bound audit
def _job_prop3_bound(args: tuple) -> dict[str, Any]:
    env_name, mult, base_cid, seed, eps, mu_a, n_ep, cfg = args
    specs = {c["id"]: c for c in cfg["controllers"]}
    aspecs = {a["id"]: a for a in cfg["attacks"]}
    ck = Path(cfg["checkpoint_root"])
    dt = ENV_SPECS[env_name].dt0 * mult
    ctx = CellContext(env_name, dt, seed, {}, ck, cfg["train"])
    ctx.obs_scale = obs_scale_for(ctx, "estimate")
    tm = threat_model_for(ctx, eps, aspecs["tia_pgd"])
    base_ctrl, _ = build_controller(specs[base_cid], specs, ctx, eps)
    critic, _ = ensure_critic(ctx, specs[base_cid], base_ctrl, cfg["critic"])
    env = ctx.make_env()
    try:
        meta = base_ctrl._tia_meta
        low, high = env.action_space.low.astype(float), env.action_space.high.astype(float)
        mspec = mlp_spec_from_sb3(base_ctrl._tia_model, np.asarray(meta["input_scale"]), low, high)
        L_glob = float(mlp_lipschitz_bound(mspec, np.asarray(ctx.obs_scale, dtype=float), action_norm=1))
        d_ibp = mu_a / max(L_glob, 1e-12)
        rad = tm.eps * np.asarray(ctx.obs_scale, dtype=float) * np.asarray(tm.attackable, dtype=float)
        ibp_w = IBPDeadZoneWrapper(base_ctrl, mspec, rad, mu_a=mu_a, action_norm=1, semantics="level")
        kappa, K = float(env_attr(env, "kappa", 0.01)), float(env_attr(env, "K", 0.0))
        ep_seeds = [7000 * seed + i for i in range(n_ep)]
        clean_eps = [run_episode(env, ibp_w, s, ctx.gamma) for s in ep_seeds]
        mean_clean_ret = float(np.mean([e.task_return for e in clean_eps]))
        atk = TIAPGD(tm, target_view(base_ctrl), kappa=kappa, K=K, critic=critic, steps=10, step_frac=0.25, dual_lr=0.05)
        atk.set_stealth_budget(tm.stealth_budget(mean_clean_ret), clean_eps[0].steps)
        Md_list, N_list, sw_list = [], [], []
        for s in ep_seeds:
            ep = run_episode(env, ibp_w, s, ctx.gamma, atk, tm)
            z = ep.true_obs / np.asarray(ctx.obs_scale, dtype=float)
            Md = oscillation_count(z, d_ibp)
            Md_list.append(float(Md))
            N_list.append(float(ep.steps))
            sw_list.append(float(ep.switches))
        return {
            "env": env_name,
            "dt": dt,
            "base": base_cid,
            "mu_a": mu_a,
            "seed": seed,
            "L_glob": L_glob,
            "d_ibp": d_ibp,
            "N_mean": float(np.mean(N_list)),
            "Md_mean": float(np.mean(Md_list)),
            "Md_over_N": float(np.mean(Md_list) / max(np.mean(N_list), 1.0)),
            "sw_att_mean": float(np.mean(sw_list)),
        }
    finally:
        env.close()
        gc.collect()


# ------------------------------------------------------------------ 2. Action-rate throttled attacker vs CUSUM
class ThrottledAttack:
    """Wraps an attack to act only with probability `duty_cycle` and/or scale perturbation
    by `amp_scale`, modeling an attacker throttling its cadence to evade Action-change CUSUM."""

    def __init__(self, inner, duty_cycle: float = 1.0, amp_scale: float = 1.0):
        self.inner = inner
        self.duty_cycle = float(duty_cycle)
        self.amp_scale = float(amp_scale)
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed + 1337)
        if hasattr(self.inner, "reset"):
            self.inner.reset(seed=seed)

    def __call__(self, obs: np.ndarray, held: np.ndarray, step: int) -> np.ndarray:
        if self.duty_cycle < 1.0 and self._rng.random() > self.duty_cycle:
            return np.asarray(obs, dtype=float)
        seen = np.asarray(self.inner(obs, held, step), dtype=float)
        obs_arr = np.asarray(obs, dtype=float)
        return obs_arr + self.amp_scale * (seen - obs_arr)


def _action_change_series(ep) -> np.ndarray:
    c = np.asarray(ep.action_changes, dtype=float)
    return c if c.size else np.zeros(1)


def _cusum_max(seq: np.ndarray, mu0: float, k_ref: float) -> float:
    s = 0.0
    mx = 0.0
    for v in seq:
        s = max(0.0, s + (float(v) - mu0 - k_ref))
        if s > mx:
            mx = s
    return mx


def _job_throttled_cusum(args: tuple) -> list[dict[str, Any]]:
    env_name, mult, seed, eps, n_ep, cfg = args
    specs = {c["id"]: c for c in cfg["controllers"]}
    aspecs = {a["id"]: a for a in cfg["attacks"]}
    ck = Path(cfg["checkpoint_root"])
    dt = ENV_SPECS[env_name].dt0 * mult
    ctx = CellContext(env_name, dt, seed, {}, ck, cfg["train"])
    ctx.obs_scale = obs_scale_for(ctx, "estimate")
    tm = threat_model_for(ctx, eps, aspecs["tia_pgd"])
    base_ctrl, _ = build_controller(specs["ppo"], specs, ctx, eps)
    critic, _ = ensure_critic(ctx, specs["ppo"], base_ctrl, cfg["critic"])
    env = ctx.make_env()
    rows: list[dict[str, Any]] = []
    try:
        kappa, K = float(env_attr(env, "kappa", 0.01)), float(env_attr(env, "K", 0.0))
        # Calibrate Action-change CUSUM on 30 clean episodes at 5% FA
        cal_eps = [run_episode(env, base_ctrl, 90000 + 100 * seed + i, ctx.gamma) for i in range(30)]
        cal_series = [_action_change_series(e) for e in cal_eps]
        all_vals = np.concatenate(cal_series)
        mu0 = float(np.mean(all_vals))
        sd0 = max(float(np.std(all_vals)), 1e-6)
        k_ref = 0.5 * sd0
        cal_scores = [_cusum_max(s, mu0, k_ref) for s in cal_series]
        thresh = float(np.percentile(cal_scores, 95))

        ep_seeds = [8000 * seed + i for i in range(n_ep)]
        clean_eps = [run_episode(env, base_ctrl, s, ctx.gamma) for s in ep_seeds]
        mean_clean_ret = float(np.mean([e.task_return for e in clean_eps]))
        mean_clean_fee = float(np.mean([e.fees for e in clean_eps]))
        mean_clean_to = float(np.mean([e.turnover for e in clean_eps]))
        clean_fa = float(np.mean([_cusum_max(_action_change_series(e), mu0, k_ref) > thresh for e in clean_eps]))

        # Evaluate throttled TIA-PGD across amplitude/duty settings
        for label, duty, amp in [
            ("clean", 0.0, 0.0),
            ("amp_0.10", 1.0, 0.10),
            ("amp_0.25", 1.0, 0.25),
            ("duty_0.10", 0.10, 1.0),
            ("duty_0.25", 0.25, 1.0),
            ("full_1.00", 1.0, 1.0),
        ]:
            if label == "clean":
                att_eps = clean_eps
            else:
                inner = TIAPGD(tm, target_view(base_ctrl), kappa=kappa, K=K, critic=critic, steps=10, step_frac=0.25, dual_lr=0.05)
                inner.set_stealth_budget(tm.stealth_budget(mean_clean_ret), clean_eps[0].steps)
                atk = ThrottledAttack(inner, duty_cycle=duty, amp_scale=amp)
                att_eps = []
                for s in ep_seeds:
                    atk.reset(s)
                    att_eps.append(run_episode(env, base_ctrl, s, ctx.gamma, atk, tm))
            hits = [_cusum_max(_action_change_series(e), mu0, k_ref) > thresh for e in att_eps]
            fees_att = float(np.mean([e.fees for e in att_eps]))
            to_att = float(np.mean([e.turnover for e in att_eps]))
            rows.append({
                "env": env_name,
                "dt": dt,
                "setting": label,
                "seed": seed,
                "clean_fa": clean_fa,
                "act_cusum_hit": float(np.mean(hits)),
                "to_clean": mean_clean_to,
                "to_att": to_att,
                "dto": to_att - mean_clean_to,
                "to_mult": to_att / max(mean_clean_to, 1e-9),
                "fee_clean": mean_clean_fee,
                "fee_att": fees_att,
                "fee_mult": fees_att / max(mean_clean_fee, 1e-9),
            })
    finally:
        env.close()
        gc.collect()
    return rows


def main() -> None:
    out_dir = Path("outputs/mock_audits")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
    seeds = [0, 1, 2, 3, 4]
    t0 = time.time()
    mp_ctx = mp.get_context("spawn")

    if not (out_dir / "prop3_bound_audit.csv").exists():
        print("=== [1/2] Proposition 3(ii) exact M_{mu_a/L}(x) vs N audit (dt0/4, 5 seeds x 50 ep) ===", flush=True)
        p3_jobs = [
            (env, 0.25, base, s, 0.05, 0.02, 50, cfg)
            for env in ["portfolio", "market_making", "pendulum", "hopper"]
            for base in ["ppo", "lipschitz_L1", "lipschitz_L4"]
            for s in seeds
        ]
        with cf.ProcessPoolExecutor(max_workers=14, mp_context=mp_ctx, initializer=_worker_init) as ex:
            p3_raw = pd.DataFrame(list(ex.map(_job_prop3_bound, p3_jobs)))
        p3_sum = p3_raw.groupby(["env", "dt", "base", "mu_a"], as_index=False)[["L_glob", "d_ibp", "N_mean", "Md_mean", "Md_over_N", "sw_att_mean"]].mean()
        p3_sum.to_csv(out_dir / "prop3_bound_audit.csv", index=False)
        print(p3_sum.to_string(index=False), flush=True)

    print(f"\n=== [2/2] Throttled TIA-PGD vs Action-change CUSUM (dt0/4, 5 seeds x 50 ep) ({time.time()-t0:.1f}s) ===", flush=True)
    t_jobs = [(env, 0.25, s, 0.05, 50, cfg) for env in ["portfolio", "pendulum", "hopper"] for s in seeds]
    t_rows = []
    with cf.ProcessPoolExecutor(max_workers=14, mp_context=mp_ctx, initializer=_worker_init) as ex:
        for r in ex.map(_job_throttled_cusum, t_jobs):
            t_rows.extend(r)
    t_raw = pd.DataFrame(t_rows)
    t_sum = t_raw.groupby(["env", "dt", "setting"], as_index=False)[["clean_fa", "act_cusum_hit", "to_clean", "to_att", "dto", "to_mult", "fee_clean", "fee_att", "fee_mult"]].mean()
    t_sum.to_csv(out_dir / "throttled_cusum_audit.csv", index=False)
    print(t_sum.to_string(index=False), flush=True)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
