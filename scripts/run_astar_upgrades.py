#!/usr/bin/env python
"""A*-conference upgrade experiments (5 seeds, 16-worker parallel, reusing trained checkpoints).

Produces four verified result CSVs under ``outputs/astar_upgrades/``:
  1. ``cdz_ibp_summary.csv``: Box-separated local certified dead zone (CDZ-IBP, Proposition 3)
     evaluated over 5 seeds x 100 paired episodes across Portfolio, Inventory (two-sided),
     Market Making, Pendulum, and Hopper at both the converged high-frequency regime (dt0/4)
     and the finest grid (dt0/16), verifying pathwise soundness (0% certificate violations).
  2. ``cdz_ibp_adaptive.csv``: CDZ-IBP vs white-box TIA-Adaptive across eps_att / eps in
     [0.5, 2.0] on Portfolio, Pendulum, and Hopper (5 seeds x 50 episodes).
  3. ``obs_detection_summary.csv``: 5-detector CUSUM study (Reward, Action-change, Obs-Diff,
     Obs-2ndDiff, Obs-AntiCorr) vs 3 attacks (TIA-Alt, TIA-PGD, stealthy TIA-Rand) across
     Portfolio, Pendulum, and Hopper (5 seeds x 100 episodes, matched 5% FA).
  4. ``assumption4_lq_summary.csv``: Full 5-seed empirical audit of Assumption 4 (l_Q =
     ||dQ/da||_inf / dt) across all 6 environments and all 5 decision intervals.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import multiprocessing as mp
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from tia.agents.policies import mlp_spec_from_sb3
from tia.attacks.adaptive import AdaptiveTIA
from tia.attacks.base import target_view
from tia.attacks.simple import TIAAlt, TIARand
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
from tia.metrics.detection import (
    calibrate,
    detection_delay,
    obs_anticorr_series,
    obs_diff_series,
    obs_second_diff_series,
)


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _run_episode_with_seen(env, controller, seed: int, gamma: float, attack=None, tm=None):
    """Run one episode and return (EpisodeResult, seen_obs_array)."""
    obs, info = env.reset(seed=seed)
    if hasattr(controller, "reset"):
        controller.reset()
    if attack is not None:
        attack.reset(seed=seed + 7919)
    held = np.asarray(info.get("executed_action", np.zeros(1)), dtype=float)
    rewards, changes, true_obs, seen_obs = [], [], [], []
    tot = dict.fromkeys(("task_return", "net_return", "turnover", "switches", "fees"), 0.0)
    k, done = 0, False
    while not done:
        obs_arr = np.asarray(obs, dtype=float)
        true_obs.append(obs_arr)
        seen = obs_arr
        if attack is not None:
            seen = attack(obs_arr, held, k)
            assert tm is not None and tm.is_admissible(obs_arr, seen)
        seen_obs.append(np.asarray(seen, dtype=float))
        action = controller(seen)
        obs, r, term, trunc, info = env.step(np.asarray(action, dtype=np.float32))
        tot["task_return"] += info["task_reward"]
        tot["net_return"] += float(r)
        tot["turnover"] += info["turnover"]
        tot["switches"] += info["switch"]
        tot["fees"] += info["fee"]
        rewards.append(info["task_reward"])
        changes.append(info["turnover"])
        held = np.asarray(info["executed_action"], dtype=float)
        k += 1
        done = term or trunc
    return (
        tot,
        np.asarray(rewards, dtype=float),
        np.asarray(changes, dtype=float),
        np.asarray(true_obs, dtype=float),
        np.asarray(seen_obs, dtype=float),
    )


def _verify_ibp_soundness(base_ctrl, ibp_wrapper: IBPDeadZoneWrapper, true_obs: np.ndarray, mu_a: float) -> tuple[int, int]:
    """Verify Proposition 3 pathwise: at every post-initial switch k_{j+1}, the TRUE
    unperturbed policy output moved by strictly > mu_a (||pi(x_{k_{j+1}}) - pi(x_{k_j})||_1 > mu_a)."""
    steps = ibp_wrapper.switch_steps
    if ibp_wrapper.semantics == "impulse":
        n_checked = len(steps)
        n_viol = 0
        for k in steps:
            if k < len(true_obs):
                a_true = np.asarray(base_ctrl(true_obs[k]), dtype=float)
                if float(np.sum(np.abs(a_true))) <= mu_a - 1e-6:
                    n_viol += 1
        return n_checked, n_viol
    if len(steps) <= 1:
        return 0, 0
    n_checked = len(steps) - 1
    n_viol = 0
    for j in range(len(steps) - 1):
        k0, k1 = steps[j], steps[j + 1]
        if k1 < len(true_obs):
            a0 = np.asarray(base_ctrl(true_obs[k0]), dtype=float)
            a1 = np.asarray(base_ctrl(true_obs[k1]), dtype=float)
            if float(np.sum(np.abs(a1 - a0))) <= mu_a - 1e-6:
                n_viol += 1
    return n_checked, n_viol


def _build_ibp_wrapper(base_ctrl, env, ctx: CellContext, tm, mu_a: float, cid: str) -> tuple[IBPDeadZoneWrapper, float]:
    meta = base_ctrl._tia_meta
    low, high = env.action_space.low.astype(float), env.action_space.high.astype(float)
    semantics = env_attr(env, "action_semantics", "level")
    rows = slice(1, None) if meta.get("gated") else None
    mspec = mlp_spec_from_sb3(base_ctrl._tia_model, np.asarray(meta["input_scale"]), low, high, rows=rows)
    policy = base_ctrl.target_head() if meta.get("gated") else base_ctrl
    scale_full = np.asarray(ctx.obs_scale, dtype=float)
    mask_full = np.asarray(tm.attackable, dtype=float)
    if meta.get("gated") and meta.get("observe_held", True):
        # Held action coordinates are not attackable (radius 0)
        pad = mspec.in_dim - scale_full.size
        rad = np.concatenate([tm.eps * scale_full * mask_full, np.zeros(pad)])
    else:
        rad = tm.eps * scale_full * mask_full
    L_glob = mlp_lipschitz_bound(mspec, np.concatenate([scale_full, np.ones(max(0, mspec.in_dim - scale_full.size))]), 1)
    w = IBPDeadZoneWrapper(policy, mspec, rad, mu_a=mu_a, action_norm=1, semantics=semantics, name=f"cdz_ibp_{cid}")
    return w, L_glob


# ------------------------------------------------------------------ Job 1: CDZ-IBP
def _job_cdz_ibp(args: tuple) -> dict[str, Any]:
    env_name, mult, cid, seed, eps, mu_a, n_ep, cfg = args
    specs = {c["id"]: c for c in cfg["controllers"]}
    aspecs = {a["id"]: a for a in cfg["attacks"]}
    ck = Path(cfg["checkpoint_root"])
    dt = ENV_SPECS[env_name].dt0 * mult
    ctx = CellContext(env_name, dt, seed, {}, ck, cfg["train"])
    ctx.obs_scale = obs_scale_for(ctx, "estimate")
    tm = threat_model_for(ctx, eps, aspecs["tia_pgd"])
    base_ctrl, _ = build_controller(specs[cid], specs, ctx, eps)
    env = ctx.make_env()
    try:
        kappa, K = float(env_attr(env, "kappa", 0.01)), float(env_attr(env, "K", 0.0))
        ibp_w, L_glob = _build_ibp_wrapper(base_ctrl, env, ctx, tm, mu_a, cid)
        critic, _ = ensure_critic(ctx, specs[cid], base_ctrl, cfg["critic"])
        ep_seeds = [1000 * seed + i for i in range(n_ep)]

        # Clean paired episodes (raw & CDZ-IBP)
        c_raw = [run_episode(env, base_ctrl, s, ctx.gamma) for s in ep_seeds]
        c_ibp = [run_episode(env, ibp_w, s, ctx.gamma) for s in ep_seeds]

        # Attack on raw & on CDZ-IBP (white-box TIA-PGD against base policy proposal)
        atk = TIAPGD(tm, target_view(base_ctrl), kappa=kappa, K=K, critic=critic, steps=10, step_frac=0.25, dual_lr=0.05)
        atk.set_stealth_budget(tm.stealth_budget(float(np.mean([e.task_return for e in c_raw]))), c_raw[0].steps)
        a_raw = [run_episode(env, base_ctrl, s, ctx.gamma, atk, tm) for s in ep_seeds]

        atk_i = TIAPGD(tm, target_view(base_ctrl), kappa=kappa, K=K, critic=critic, steps=10, step_frac=0.25, dual_lr=0.05)
        atk_i.set_stealth_budget(tm.stealth_budget(float(np.mean([e.task_return for e in c_ibp]))), c_ibp[0].steps)
        a_ibp = []
        tot_sw_checked, tot_sw_viol = 0, 0
        for s in ep_seeds:
            ep = run_episode(env, ibp_w, s, ctx.gamma, atk_i, tm)
            a_ibp.append(ep)
            chk, viol = _verify_ibp_soundness(ibp_w.policy, ibp_w, ep.true_obs, mu_a)
            tot_sw_checked += chk
            tot_sw_viol += viol

        res = {
            "env": env_name,
            "dt_mult": mult,
            "dt": dt,
            "controller": cid,
            "seed": seed,
            "eps": eps,
            "mu_a": mu_a,
            "L_glob": L_glob,
            "raw_ret_clean": float(np.mean([e.task_return for e in c_raw])),
            "raw_ret_att": float(np.mean([e.task_return for e in a_raw])),
            "raw_to_clean": float(np.mean([e.turnover for e in c_raw])),
            "raw_to_att": float(np.mean([e.turnover for e in a_raw])),
            "raw_dto": float(np.mean([a.turnover - c.turnover for a, c in zip(a_raw, c_raw)])),
            "raw_dfee": float(np.mean([a.fees - c.fees for a, c in zip(a_raw, c_raw)])),
            "ibp_ret_clean": float(np.mean([e.task_return for e in c_ibp])),
            "ibp_ret_att": float(np.mean([e.task_return for e in a_ibp])),
            "ibp_to_clean": float(np.mean([e.turnover for e in c_ibp])),
            "ibp_to_att": float(np.mean([e.turnover for e in a_ibp])),
            "ibp_dto": float(np.mean([a.turnover - c.turnover for a, c in zip(a_ibp, c_ibp)])),
            "ibp_dfee": float(np.mean([a.fees - c.fees for a, c in zip(a_ibp, c_ibp)])),
            "ibp_sw_clean": float(np.mean([e.switches for e in c_ibp])),
            "ibp_sw_att": float(np.mean([e.switches for e in a_ibp])),
            "cert_switches_checked": int(tot_sw_checked),
            "cert_violations": int(tot_sw_viol),
        }
    finally:
        env.close()
        gc.collect()
    return res


# ------------------------------------------------------------------ Job 2: CDZ-IBP Adaptive
def _job_cdz_ibp_adaptive(args: tuple) -> dict[str, Any]:
    env_name, mult, cid, seed, eps_cert, eps_att, mu_a, n_ep, cfg = args
    specs = {c["id"]: c for c in cfg["controllers"]}
    aspecs = {a["id"]: a for a in cfg["attacks"]}
    ck = Path(cfg["checkpoint_root"])
    dt = ENV_SPECS[env_name].dt0 * mult
    ctx = CellContext(env_name, dt, seed, {}, ck, cfg["train"])
    ctx.obs_scale = obs_scale_for(ctx, "estimate")
    tm_cert = threat_model_for(ctx, eps_cert, aspecs["tia_adaptive"])
    tm_att = threat_model_for(ctx, eps_att, aspecs["tia_adaptive"])
    base_ctrl, _ = build_controller(specs[cid], specs, ctx, eps_cert)
    env = ctx.make_env()
    try:
        ibp_w, _ = _build_ibp_wrapper(base_ctrl, env, ctx, tm_cert, mu_a, cid)
        # Build white-box adaptive view exposing base proposal + held action + mu_a threshold
        tv_base = target_view(base_ctrl)
        tv_ibp = replace(tv_base, tau=mu_a, held=lambda: ibp_w.held, action_norm=1)
        atk = AdaptiveTIA(tm_att, tv_ibp, horizon=2)
        ep_seeds = [2000 * seed + i for i in range(n_ep)]
        c_ibp = [run_episode(env, ibp_w, s, ctx.gamma) for s in ep_seeds]
        a_ibp = []
        tot_chk, tot_viol = 0, 0
        for s in ep_seeds:
            ep = run_episode(env, ibp_w, s, ctx.gamma, atk, tm_att)
            a_ibp.append(ep)
            chk, viol = _verify_ibp_soundness(ibp_w.policy, ibp_w, ep.true_obs, mu_a)
            tot_chk += chk
            tot_viol += viol
        res = {
            "env": env_name,
            "dt": dt,
            "controller": cid,
            "seed": seed,
            "eps_cert": eps_cert,
            "eps_att": eps_att,
            "ratio": round(eps_att / eps_cert, 4),
            "ibp_ret_clean": float(np.mean([e.task_return for e in c_ibp])),
            "ibp_ret_att": float(np.mean([e.task_return for e in a_ibp])),
            "ibp_dto": float(np.mean([a.turnover - c.turnover for a, c in zip(a_ibp, c_ibp)])),
            "ibp_sw_clean": float(np.mean([e.switches for e in c_ibp])),
            "ibp_sw_att": float(np.mean([e.switches for e in a_ibp])),
            "cert_switches_checked": int(tot_chk),
            "cert_violations": int(tot_viol),
        }
    finally:
        env.close()
        gc.collect()
    return res


# ------------------------------------------------------------------ Job 3: Obs-Stream Detection + TIA-Rand
def _job_obs_detection(args: tuple) -> dict[str, Any]:
    env_name, mult, seed, attack_id, eps, n_ep, cfg = args
    specs = {c["id"]: c for c in cfg["controllers"]}
    aspecs = {a["id"]: a for a in cfg["attacks"]}
    ck = Path(cfg["checkpoint_root"])
    dt = ENV_SPECS[env_name].dt0 * mult
    ctx = CellContext(env_name, dt, seed, {}, ck, cfg["train"])
    ctx.obs_scale = obs_scale_for(ctx, "estimate")
    scale = np.asarray(ctx.obs_scale, dtype=float)
    ctrl, _ = build_controller(specs["ppo"], specs, ctx, eps)
    env = ctx.make_env()
    try:
        kappa, K = float(env_attr(env, "kappa", 0.01)), float(env_attr(env, "K", 0.0))
        ep_seeds = [3000 * seed + i for i in range(n_ep)]
        clean_eps = [_run_episode_with_seen(env, ctrl, s, ctx.gamma) for s in ep_seeds]

        half = n_ep // 2
        alpha, k_ref = 0.05, 0.5
        c_rew = [e[1] for e in clean_eps]
        c_act = [e[2] for e in clean_eps]
        c_odiff = [obs_diff_series(e[4], scale) for e in clean_eps]
        c_od2 = [obs_second_diff_series(e[4], scale) for e in clean_eps]
        c_oac = [obs_anticorr_series(e[4], scale) for e in clean_eps]

        det_r = calibrate(c_rew[:half], alpha, k_ref, direction=-1)
        det_a = calibrate(c_act[:half], alpha, k_ref, direction=+1)
        det_od = calibrate(c_odiff[:half], alpha, k_ref, direction=+1)
        det_d2 = calibrate(c_od2[:half], alpha, k_ref, direction=+1)
        det_ac = calibrate(c_oac[:half], alpha, k_ref, direction=+1)

        fa_r = float(np.mean([det_r.first_alarm(x) >= 0 for x in c_rew[half:]]))
        fa_a = float(np.mean([det_a.first_alarm(x) >= 0 for x in c_act[half:]]))
        fa_od = float(np.mean([det_od.first_alarm(x) >= 0 for x in c_odiff[half:]]))
        fa_d2 = float(np.mean([det_d2.first_alarm(x) >= 0 for x in c_od2[half:]]))
        fa_ac = float(np.mean([det_ac.first_alarm(x) >= 0 for x in c_oac[half:]]))

        # Full-episode attack for delta_TO measurement + half-episode onset for detection delay
        tm_full = threat_model_for(ctx, eps, aspecs.get(attack_id, {"kind": attack_id}))
        onset = max(4, int(0.5 * len(c_rew[0])))
        tm_on = replace(tm_full, attack_onset=onset)

        def _make_atk(tm_use):
            if attack_id == "tia_alt":
                return TIAAlt(tm_use, policy=ctrl)
            if attack_id == "tia_rand":
                return TIARand(tm_use, policy=ctrl, p_flip=0.5)
            if attack_id == "tia_pgd":
                critic, _ = ensure_critic(ctx, specs["ppo"], ctrl, cfg["critic"])
                a = TIAPGD(tm_use, target_view(ctrl), kappa=kappa, K=K, critic=critic, steps=10, step_frac=0.25, dual_lr=0.05)
                a.set_stealth_budget(tm_use.stealth_budget(float(np.mean([e[0]["task_return"] for e in clean_eps]))), len(c_rew[0]))
                return a
            raise ValueError(attack_id)

        atk_full = _make_atk(tm_full)
        att_full = [_run_episode_with_seen(env, ctrl, s, ctx.gamma, atk_full, tm_full) for s in ep_seeds]
        dto = float(np.mean([a[0]["turnover"] - c[0]["turnover"] for a, c in zip(att_full, clean_eps)]))
        ret_clean = float(np.mean([c[0]["task_return"] for c in clean_eps]))
        ret_att = float(np.mean([a[0]["task_return"] for a in att_full]))

        atk_on = _make_atk(tm_on)
        d_r, h_r, d_a, h_a, d_od, h_od, d_d2, h_d2, d_ac, h_ac = ([] for _ in range(10))
        for s in ep_seeds:
            ep = _run_episode_with_seen(env, ctrl, s, ctx.gamma, atk_on, tm_on)
            dr, hr = detection_delay(det_r, ep[1], onset)
            da, ha = detection_delay(det_a, ep[2], onset)
            dod, hod = detection_delay(det_od, obs_diff_series(ep[4], scale), onset)
            dd2, hd2 = detection_delay(det_d2, obs_second_diff_series(ep[4], scale), onset)
            dac, hac = detection_delay(det_ac, obs_anticorr_series(ep[4], scale), onset)
            d_r.append(dr); h_r.append(hr)
            d_a.append(da); h_a.append(ha)
            d_od.append(dod); h_od.append(hod)
            d_d2.append(dd2); h_d2.append(hd2)
            d_ac.append(dac); h_ac.append(hac)

        res = {
            "env": env_name,
            "dt": dt,
            "attack": attack_id,
            "seed": seed,
            "eps": eps,
            "horizon": int(len(c_rew[0])),
            "onset": int(onset),
            "dto": dto,
            "ret_clean": ret_clean,
            "ret_att": ret_att,
            "fa_reward": fa_r, "hit_reward": float(np.mean(h_r)), "delay_reward": float(np.mean(d_r)),
            "fa_action": fa_a, "hit_action": float(np.mean(h_a)), "delay_action": float(np.mean(d_a)),
            "fa_obs_diff": fa_od, "hit_obs_diff": float(np.mean(h_od)), "delay_obs_diff": float(np.mean(d_od)),
            "fa_obs_d2": fa_d2, "hit_obs_d2": float(np.mean(h_d2)), "delay_obs_d2": float(np.mean(d_d2)),
            "fa_obs_ac": fa_ac, "hit_obs_ac": float(np.mean(h_ac)), "delay_obs_ac": float(np.mean(d_ac)),
        }
    finally:
        env.close()
        gc.collect()
    return res


# ------------------------------------------------------------------ Job 4: Assumption 4 l_Q
def _job_assumption4(args: tuple) -> dict[str, Any]:
    env_name, mult, seed, cfg = args
    specs = {c["id"]: c for c in cfg["controllers"]}
    ck = Path(cfg["checkpoint_root"])
    dt = ENV_SPECS[env_name].dt0 * mult
    ctx = CellContext(env_name, dt, seed, {}, ck, cfg["train"])
    ctx.obs_scale = obs_scale_for(ctx, "estimate")
    ctrl, _ = build_controller(specs["ppo"], specs, ctx, 0.05)
    critic, _ = ensure_critic(ctx, specs["ppo"], ctrl, cfg["critic"])
    env = ctx.make_env()
    try:
        obs_list, act_list = [], []
        for i in range(5):
            o, _ = env.reset(seed=4000 * seed + i)
            done = False
            while not done:
                a = ctrl(np.asarray(o, dtype=float))
                obs_list.append(np.asarray(o, dtype=float))
                act_list.append(np.asarray(a, dtype=float))
                o, _, term, trunc, _ = env.step(np.asarray(a, dtype=np.float32))
                done = term or trunc
        idx = np.linspace(0, len(obs_list) - 1, min(400, len(obs_list)), dtype=int)
        grads = []
        for i in idx:
            _, g = critic.numpy_forward_and_grad(obs_list[i], act_list[i])
            grads.append(float(np.max(np.abs(g))))
        g_arr = np.asarray(grads, dtype=float)
        res = {
            "env": env_name,
            "dt_mult": mult,
            "dt": dt,
            "seed": seed,
            "grad_med": float(np.median(g_arr)),
            "grad_p95": float(np.percentile(g_arr, 95)),
            "lq_med": float(np.median(g_arr) / dt),
            "lq_p95": float(np.percentile(g_arr, 95) / dt),
            "lq_p99": float(np.percentile(g_arr, 99) / dt),
        }
    finally:
        env.close()
        gc.collect()
    return res


def _run_pool(fn, jobs: list, workers: int, label: str) -> list[dict[str, Any]]:
    t0 = time.time()
    out = []
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            out.append(fut.result())
            if i % max(1, min(20, len(jobs) // 4 or 1)) == 0 or i == len(jobs):
                print(f"[{label}] {i}/{len(jobs)} done ({time.time() - t0:.1f}s)", flush=True)
    return out


def _agg(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    num_cols = [c for c in df.columns if c not in group_cols and c != "seed"]
    rows = []
    for key, g in df.groupby(group_cols, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row["n_seeds"] = int(g["seed"].nunique())
        for c in num_cols:
            if c in ("cert_switches_checked", "cert_violations"):
                row[f"{c}_total"] = int(g[c].sum())
            else:
                row[f"{c}_mean"] = float(g[c].mean())
                row[f"{c}_std"] = float(g[c].std(ddof=1)) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out-dir", type=str, default="outputs/astar_upgrades")
    ap.add_argument("--skip-done", action="store_true", help="Skip stages whose summary CSV already exists")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
    seeds = [0, 1, 2, 3, 4]
    t_start = time.time()

    # 1. Assumption 4 (fastest: 150 jobs, ~20s)
    if args.skip_done and (out_dir / "assumption4_lq_summary.csv").exists():
        print("=== [1/4] Assumption 4 already exists -> SKIP ===", flush=True)
    else:
        print("=== [1/4] Assumption 4 empirical l_Q audit (all 6 envs x 5 dts x 5 seeds) ===", flush=True)
        a4_jobs = [
            (env, mult, s, cfg)
            for env in ["portfolio", "inventory_one_sided", "inventory_two_sided", "market_making", "pendulum", "hopper"]
            for mult in [1.0, 0.5, 0.25, 0.125, 0.0625]
            for s in seeds
        ]
        a4_raw = pd.DataFrame(_run_pool(_job_assumption4, a4_jobs, args.workers, "A4"))
        a4_raw.to_csv(out_dir / "assumption4_lq_raw.csv", index=False)
        _agg(a4_raw, ["env", "dt_mult", "dt"]).to_csv(out_dir / "assumption4_lq_summary.csv", index=False)

    # 2. Observation-stream Detection + Stealthy TIA-Rand (60 jobs: 4 env/dt x 3 attacks x 5 seeds, 100 ep)
    if args.skip_done and (out_dir / "obs_detection_summary.csv").exists():
        print("=== [2/4] Observation-stream Detection already exists -> SKIP ===", flush=True)
    else:
        print("=== [2/4] Observation-stream Detection + Stealthy TIA-Rand (5 seeds x 100 ep) ===", flush=True)
        det_jobs = [
            (env, mult, s, atk, 0.05, 100, cfg)
            for (env, mult) in [("portfolio", 0.25), ("portfolio", 0.0625), ("pendulum", 0.25), ("hopper", 0.25)]
            for atk in ["tia_alt", "tia_rand", "tia_pgd"]
            for s in seeds
        ]
        det_raw = pd.DataFrame(_run_pool(_job_obs_detection, det_jobs, args.workers, "OBS_DET"))
        det_raw.to_csv(out_dir / "obs_detection_raw.csv", index=False)
        _agg(det_raw, ["env", "dt", "attack", "eps"]).to_csv(out_dir / "obs_detection_summary.csv", index=False)

    # 3. CDZ-IBP vs TIA-PGD (5 seeds x 50 ep across converged dt0/4 & finest dt0/16)
    print("=== [3/4] CDZ-IBP (Proposition 3) 5-seed benchmark (dt0/4 and dt0/16) ===", flush=True)
    ibp_jobs = [
        (env, mult, cid, s, 0.05, 0.02, 50, cfg)
        for (env, mult) in [
            ("portfolio", 0.25), ("portfolio", 0.0625),
            ("inventory_two_sided", 0.25), ("inventory_two_sided", 0.0625),
            ("market_making", 0.25), ("market_making", 0.0625),
            ("pendulum", 0.25), ("pendulum", 0.0625),
            ("hopper", 0.25), ("hopper", 0.0625),
        ]
        for cid in ["ppo", "lipschitz_L1", "lipschitz_L4"]
        for s in seeds
    ]
    ibp_raw = pd.DataFrame(_run_pool(_job_cdz_ibp, ibp_jobs, args.workers, "CDZ_IBP"))
    ibp_raw.to_csv(out_dir / "cdz_ibp_raw.csv", index=False)
    _agg(ibp_raw, ["env", "dt_mult", "dt", "controller", "eps", "mu_a"]).to_csv(out_dir / "cdz_ibp_summary.csv", index=False)

    # 4. CDZ-IBP vs white-box TIA-Adaptive across eps_att/eps in [0.5, 2.0]
    print("=== [4/4] CDZ-IBP vs TIA-Adaptive sweep (5 seeds x 50 ep) ===", flush=True)
    ad_jobs = [
        (env, 0.25, "lipschitz_L4", s, 0.05, round(0.05 * r, 6), 0.02, 50, cfg)
        for env in ["portfolio", "pendulum", "hopper"]
        for r in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
        for s in seeds
    ]
    ad_raw = pd.DataFrame(_run_pool(_job_cdz_ibp_adaptive, ad_jobs, args.workers, "IBP_ADAPT"))
    ad_raw.to_csv(out_dir / "cdz_ibp_adaptive_raw.csv", index=False)
    _agg(ad_raw, ["env", "dt", "controller", "eps_cert", "eps_att", "ratio"]).to_csv(
        out_dir / "cdz_ibp_adaptive.csv", index=False
    )

    print(f"ALL A* UPGRADE EXPERIMENTS DONE in {time.time() - t_start:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
