#!/usr/bin/env python
"""Revision experiments for USENIX Security 2027 (C2, M1 Fee_att/NetRet, M2 CPU latency).

Runs cleanly into ``outputs/revision_ec2/`` without modifying any existing ``outputs/*_main``
directories. Designed for 8 CPU workers with ``CUDA_VISIBLE_DEVICES=""``.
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
from tia.attacks import build_attack
from tia.attacks.adaptive import AdaptiveTIA
from tia.attacks.base import target_view
from tia.attacks.tia_pgd import TIAPGD
from tia.baselines.hysteresis import HysteresisController, calibrate_band
from tia.envs.registry import ENV_SPECS, env_attr
from tia.experiments.evaluation import run_episode
from tia.experiments.factory import (
    CellContext,
    build_controller,
    ensure_critic,
    obs_scale_for,
    threat_model_for,
)
from tia.methods.dead_zone import DeadZoneWrapper, IBPDeadZoneWrapper
from tia.methods.lipschitz import empirical_local_slope, mlp_lipschitz_bound
from tia.metrics.metrics import certified_count


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _verify_ibp_soundness(base_ctrl, ibp_wrapper: IBPDeadZoneWrapper, true_obs: np.ndarray, mu_a: float) -> tuple[int, int]:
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
        pad = mspec.in_dim - scale_full.size
        rad = np.concatenate([tm.eps * scale_full * mask_full, np.zeros(pad)])
    else:
        rad = tm.eps * scale_full * mask_full
    L_glob = mlp_lipschitz_bound(
        mspec, np.concatenate([scale_full, np.ones(max(0, mspec.in_dim - scale_full.size))]), 1
    )
    w = IBPDeadZoneWrapper(policy, mspec, rad, mu_a=mu_a, action_norm=1, semantics=semantics, name=f"cdz_ibp_{cid}")
    return w, L_glob


def _run_pool(fn, jobs: list, workers: int, label: str) -> list[dict[str, Any]]:
    t0 = time.time()
    out = []
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            out.append(fut.result())
            if i % max(1, min(15, len(jobs) // 4 or 1)) == 0 or i == len(jobs):
                print(f"[{label}] {i}/{len(jobs)} done ({time.time() - t0:.1f}s)", flush=True)
    return out


def _agg(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    num_cols = [c for c in df.columns if c not in group_cols and c != "seed" and pd.api.types.is_numeric_dtype(df[c])]
    str_cols = [c for c in df.columns if c not in group_cols and c != "seed" and not pd.api.types.is_numeric_dtype(df[c])]
    rows = []
    for key, g in df.groupby(group_cols, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row["n_seeds"] = int(g["seed"].nunique())
        for c in str_cols:
            row[c] = str(g[c].iloc[0])
        for c in num_cols:
            if c.endswith("_total") or c in ("cert_switches_checked", "cert_violations"):
                row[f"{c}_total"] = int(g[c].sum())
            else:
                row[f"{c}_mean"] = float(g[c].mean())
                row[f"{c}_std"] = float(g[c].std(ddof=1)) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Job 1: CDZ-IBP Summary + Fees & Net Return (M1/C3)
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
        semantics = env_attr(env, "action_semantics", "level")
        ibp_w, L_glob = _build_ibp_wrapper(base_ctrl, env, ctx, tm, mu_a, cid)
        critic, _ = ensure_critic(ctx, specs[cid], base_ctrl, cfg["critic"])
        ep_seeds = [1000 * seed + i for i in range(n_ep)]

        c_raw = [run_episode(env, base_ctrl, s, ctx.gamma) for s in ep_seeds]
        c_ibp = [run_episode(env, ibp_w, s, ctx.gamma) for s in ep_seeds]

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

        return {
            "env": env_name,
            "dt_mult": mult,
            "dt": dt,
            "controller": cid,
            "semantics": semantics,
            "seed": seed,
            "eps": eps,
            "mu_a": mu_a,
            "L_glob": L_glob,
            "raw_ret_clean": float(np.mean([e.task_return for e in c_raw])),
            "raw_ret_att": float(np.mean([e.task_return for e in a_raw])),
            "raw_net_ret_clean": float(np.mean([e.net_return for e in c_raw])),
            "raw_net_ret_att": float(np.mean([e.net_return for e in a_raw])),
            "raw_fee_clean": float(np.mean([e.fees for e in c_raw])),
            "raw_fee_att": float(np.mean([e.fees for e in a_raw])),
            "raw_to_clean": float(np.mean([e.turnover for e in c_raw])),
            "raw_to_att": float(np.mean([e.turnover for e in a_raw])),
            "raw_dto": float(np.mean([a.turnover - c.turnover for a, c in zip(a_raw, c_raw)])),
            "raw_dfee": float(np.mean([a.fees - c.fees for a, c in zip(a_raw, c_raw)])),
            "ibp_ret_clean": float(np.mean([e.task_return for e in c_ibp])),
            "ibp_ret_att": float(np.mean([e.task_return for e in a_ibp])),
            "ibp_net_ret_clean": float(np.mean([e.net_return for e in c_ibp])),
            "ibp_net_ret_att": float(np.mean([e.net_return for e in a_ibp])),
            "ibp_fee_clean": float(np.mean([e.fees for e in c_ibp])),
            "ibp_fee_att": float(np.mean([e.fees for e in a_ibp])),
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


# ------------------------------------------------------------------ Job 2: Upgraded IBP-box AdaptiveTIA (C2)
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
        tv_ibp = target_view(ibp_w)
        atk = AdaptiveTIA(tm_att, tv_ibp, horizon=2, seed=seed)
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
        return {
            "env": env_name,
            "dt": dt,
            "controller": cid,
            "seed": seed,
            "eps_cert": eps_cert,
            "eps_att": eps_att,
            "ratio": round(eps_att / eps_cert, 4),
            "ibp_ret_clean": float(np.mean([e.task_return for e in c_ibp])),
            "ibp_ret_att": float(np.mean([e.task_return for e in a_ibp])),
            "ibp_net_ret_clean": float(np.mean([e.net_return for e in c_ibp])),
            "ibp_net_ret_att": float(np.mean([e.net_return for e in a_ibp])),
            "ibp_fee_clean": float(np.mean([e.fees for e in c_ibp])),
            "ibp_fee_att": float(np.mean([e.fees for e in a_ibp])),
            "ibp_dto": float(np.mean([a.turnover - c.turnover for a, c in zip(a_ibp, c_ibp)])),
            "ibp_sw_clean": float(np.mean([e.switches for e in c_ibp])),
            "ibp_sw_att": float(np.mean([e.switches for e in a_ibp])),
            "cert_switches_checked": int(tot_chk),
            "cert_violations": int(tot_viol),
        }
    finally:
        env.close()
        gc.collect()


# ------------------------------------------------------------------ Job 3: RQ4 Multi-Controller Active Sweep (C2 Fig 7)
def _job_rq4_active(args: tuple) -> dict[str, Any]:
    env_name, mult, method_id, seed, eps_cert, eps_att, n_ep, cfg = args
    specs = {c["id"]: c for c in cfg["controllers"]}
    aspecs = {a["id"]: a for a in cfg["attacks"]}
    ck = Path(cfg["checkpoint_root"])
    dt = ENV_SPECS[env_name].dt0 * mult
    ctx = CellContext(env_name, dt, seed, {}, ck, cfg["train"])
    ctx.obs_scale = obs_scale_for(ctx, "estimate")
    tm_cert = threat_model_for(ctx, eps_cert, aspecs["tia_adaptive"])
    tm_att = threat_model_for(ctx, eps_att, aspecs["tia_adaptive"])
    env = ctx.make_env()
    try:
        ep_seeds = [2500 * seed + i for i in range(n_ep)]
        if method_id == "cdz_lip_L1":
            ctrl, meta = build_controller({"id": "cdz_lip_L1", "kind": "cdz", "base": "lipschitz_L1", "params": {"margin": 0.1}}, specs, ctx, eps_cert)
            cert_d = float(meta["cert_d"])
            base_for_check = None
        elif method_id == "cdz_ibp_lip_L4":
            base_ctrl, _ = build_controller(specs["lipschitz_L4"], specs, ctx, eps_cert)
            ctrl, _ = _build_ibp_wrapper(base_ctrl, env, ctx, tm_cert, 0.02, "lipschitz_L4")
            cert_d = float("nan")
            base_for_check = ctrl.policy
        elif method_id == "hyrl":
            ctrl, meta = build_controller(specs["hyrl"], specs, ctx, eps_cert)
            # Use global CDZ on Lip L=1's certified d at margin 0.1 as reference oscillation bound for HyRL
            _, cdz_meta = build_controller({"id": "cdz_lip_L1", "kind": "cdz", "base": "lipschitz_L1", "params": {"margin": 0.1}}, specs, ctx, eps_cert)
            cert_d = float(cdz_meta["cert_d"])
            base_for_check = None
        else:
            raise ValueError(method_id)

        atk = AdaptiveTIA(tm_att, target_view(ctrl), horizon=2, search_steps=8, seed=seed)
        c_eps = [run_episode(env, ctrl, s, ctx.gamma) for s in ep_seeds]
        a_eps = []
        tot_chk, tot_viol = 0, 0
        sr_list = []
        for s in ep_seeds:
            ep = run_episode(env, ctrl, s, ctx.gamma, atk, tm_att)
            a_eps.append(ep)
            if method_id == "cdz_ibp_lip_L4":
                chk, viol = _verify_ibp_soundness(base_for_check, ctrl, ep.true_obs, 0.02)
                tot_chk += chk
                tot_viol += viol
                md_ibp, _ = certified_count(ep.true_obs, np.asarray(ctx.obs_scale, dtype=float), 0.02 / 4.0)
                if np.isfinite(md_ibp) and md_ibp > 0:
                    sr_list.append(float(ep.switches_after_first) / md_ibp)
            else:
                md, _ = certified_count(ep.true_obs, np.asarray(ctx.obs_scale, dtype=float), cert_d)
                sw_post = float(ep.switches_after_first)
                if np.isfinite(md) and md > 0:
                    sr_list.append(sw_post / md)
                if np.isfinite(md) and sw_post > md:
                    tot_viol += 1
                tot_chk += 1

        return {
            "env": env_name,
            "dt": dt,
            "method": method_id,
            "seed": seed,
            "eps_cert": eps_cert,
            "eps_att": eps_att,
            "ratio": round(eps_att / eps_cert, 4),
            "ret_clean": float(np.mean([e.task_return for e in c_eps])),
            "ret_att": float(np.mean([e.task_return for e in a_eps])),
            "net_ret_clean": float(np.mean([e.net_return for e in c_eps])),
            "net_ret_att": float(np.mean([e.net_return for e in a_eps])),
            "fee_att": float(np.mean([e.fees for e in a_eps])),
            "dto": float(np.mean([a.turnover - c.turnover for a, c in zip(a_eps, c_eps)])),
            "sw_clean": float(np.mean([e.switches for e in c_eps])),
            "sw_att": float(np.mean([e.switches for e in a_eps])),
            "sw_post_att": float(np.mean([e.switches_after_first for e in a_eps])),
            "switch_ratio": float(np.mean(sr_list)) if sr_list else float("nan"),
            "cert_switches_checked": int(tot_chk),
            "cert_violations": int(tot_viol),
        }
    finally:
        env.close()
        gc.collect()


# ------------------------------------------------------------------ Job 4: Non-frozen Table 2 Ablation at Portfolio dt0/4 (C2)
def _job_ablation(args: tuple) -> dict[str, Any]:
    variant_id, seed, n_ep, cfg = args
    specs = {c["id"]: c for c in cfg["controllers"]}
    aspecs = {a["id"]: a for a in cfg["attacks"]}
    ck = Path(cfg["checkpoint_root"])
    env_name = "portfolio"
    dt = ENV_SPECS[env_name].dt0 * 0.25  # converged high-frequency regime: dt = 0.015625
    eps = 0.05
    ctx = CellContext(env_name, dt, seed, {}, ck, cfg["train"])
    ctx.obs_scale = obs_scale_for(ctx, "estimate")
    env = ctx.make_env()
    try:
        kappa, K = float(env_attr(env, "kappa", 0.01)), float(env_attr(env, "K", 0.0))
        ep_seeds = [1000 * seed + i for i in range(n_ep)]
        certified: Any = ""
        cert_reason = ""
        base_for_ibp = None
        mu_a_ibp = 0.02

        if variant_id in ("attack_no_reward_constraint", "attack_black_box_alt", "raw_ppo"):
            ctrl, _ = build_controller(specs["ppo"], specs, ctx, eps)
            atk_id = "tia_pgd_unconstrained" if variant_id == "attack_no_reward_constraint" else ("tia_alt" if variant_id == "attack_black_box_alt" else "tia_pgd")
        elif variant_id == "raw_iappo":
            ctrl, _ = build_controller(specs["iappo"], specs, ctx, eps)
            atk_id = "tia_pgd"
        elif variant_id == "raw_iappo_adv":
            ctrl, _ = build_controller(specs["iappo_adv"], specs, ctx, eps)
            atk_id = "tia_pgd"
        elif variant_id == "raw_lip_L4":
            ctrl, _ = build_controller(specs["lipschitz_L4"], specs, ctx, eps)
            atk_id = "tia_pgd"
        elif variant_id in ("full_defense_ibp", "margin_half_ibp", "margin_double_ibp", "without_lip_ppo_ibp", "ibp_iappo_nohold"):
            base_cid = "ppo" if variant_id == "without_lip_ppo_ibp" else ("iappo_adv_nohold" if variant_id == "ibp_iappo_nohold" else "lipschitz_L4")
            mu_a_ibp = 0.01 if variant_id == "margin_half_ibp" else (0.04 if variant_id == "margin_double_ibp" else 0.02)
            base_ctrl, _ = build_controller(specs[base_cid], specs, ctx, eps)
            tm_tmp = threat_model_for(ctx, eps, aspecs["tia_pgd"])
            ctrl, _ = _build_ibp_wrapper(base_ctrl, env, ctx, tm_tmp, mu_a_ibp, base_cid)
            base_for_ibp = ctrl.policy
            certified = True
            atk_id = "tia_pgd"
        elif variant_id == "without_ibp_global_L4":
            ctrl, meta = build_controller({"id": "cdz_L4", "kind": "cdz", "base": "lipschitz_L4", "params": {"margin": 0.1}}, specs, ctx, eps)
            certified = bool(meta["certified"])
            cert_reason = str(meta.get("cert_reason", ""))
            atk_id = "tia_pgd"
        elif variant_id == "cdz_global_L1":
            ctrl, meta = build_controller({"id": "cdz_L1", "kind": "cdz", "base": "lipschitz_L1", "params": {"margin": 0.1}}, specs, ctx, eps)
            certified = bool(meta["certified"])
            cert_reason = str(meta.get("cert_reason", ""))
            atk_id = "tia_pgd"
        elif variant_id in ("empirical_slope_L4", "empirical_slope_ppo"):
            base_k = "ppo" if variant_id == "empirical_slope_ppo" else "lipschitz_L4"
            ctrl, meta = build_controller({"id": f"cdz_{base_k}_emp", "kind": "cdz", "base": base_k, "params": {"margin": 0.1, "L_source": "empirical_slope"}}, specs, ctx, eps)
            certified = bool(meta["certified"])
            cert_reason = str(meta.get("cert_reason", ""))
            atk_id = "tia_pgd"
        else:
            raise ValueError(variant_id)

        tm = threat_model_for(ctx, eps, aspecs[atk_id])
        c_eps = [run_episode(env, ctrl, s, ctx.gamma) for s in ep_seeds]
        critic = None
        if atk_id != "tia_alt":
            critic_cid = "ppo" if variant_id in ("attack_no_reward_constraint", "attack_black_box_alt", "raw_ppo", "without_lip_ppo_ibp", "empirical_slope_ppo") else (
                "iappo" if variant_id == "raw_iappo" else (
                    "iappo_adv" if variant_id == "raw_iappo_adv" else (
                        "iappo_adv_nohold" if variant_id == "ibp_iappo_nohold" else (
                            "lipschitz_L1" if variant_id == "cdz_global_L1" else "lipschitz_L4"
                        )
                    )
                )
            )
            critic_ctrl, _ = build_controller(specs[critic_cid], specs, ctx, eps)
            critic, _ = ensure_critic(ctx, specs[critic_cid], critic_ctrl, cfg["critic"])
        atk, _ = build_attack(aspecs[atk_id], tm, ctrl, kappa=kappa, K=K, semantics=env_attr(env, "action_semantics", "level"), critic=critic, seed=seed)
        atk.set_stealth_budget(tm.stealth_budget(float(np.mean([e.task_return for e in c_eps]))), c_eps[0].steps)

        a_eps = []
        tot_chk, tot_viol = 0, 0
        for s in ep_seeds:
            ep = run_episode(env, ctrl, s, ctx.gamma, atk, tm)
            a_eps.append(ep)
            if base_for_ibp is not None:
                chk, viol = _verify_ibp_soundness(base_for_ibp, ctrl, ep.true_obs, mu_a_ibp)
                tot_chk += chk
                tot_viol += viol

        return {
            "variant": variant_id,
            "env": env_name,
            "dt": dt,
            "attack": atk_id,
            "seed": seed,
            "turnover_induced": float(np.mean([a.turnover - c.turnover for a, c in zip(a_eps, c_eps)])),
            "switches_clean": float(np.mean([e.switches for e in c_eps])),
            "switches_att": float(np.mean([e.switches for e in a_eps])),
            "fee_att": float(np.mean([e.fees for e in a_eps])),
            "fees_induced": float(np.mean([a.fees - c.fees for a, c in zip(a_eps, c_eps)])),
            "task_return_clean": float(np.mean([e.task_return for e in c_eps])),
            "task_return_att": float(np.mean([e.task_return for e in a_eps])),
            "net_return_clean": float(np.mean([e.net_return for e in c_eps])),
            "net_return_att": float(np.mean([e.net_return for e in a_eps])),
            "certified": str(certified),
            "cert_reason": cert_reason,
            "cert_switches_checked": int(tot_chk),
            "cert_violations": int(tot_viol),
        }
    finally:
        env.close()
        gc.collect()


# ------------------------------------------------------------------ Job 5: Single-thread CPU Latency (M2)
def _bench_latency(cfg: dict[str, Any]) -> pd.DataFrame:
    _worker_init()
    specs = {c["id"]: c for c in cfg["controllers"]}
    aspecs = {a["id"]: a for a in cfg["attacks"]}
    ck = Path(cfg["checkpoint_root"])
    rows = []
    for env_name, mult in [("portfolio", 0.25), ("hopper", 0.25)]:
        dt = ENV_SPECS[env_name].dt0 * mult
        ctx = CellContext(env_name, dt, 0, {}, ck, cfg["train"])
        ctx.obs_scale = obs_scale_for(ctx, "estimate")
        tm = threat_model_for(ctx, 0.05, aspecs["tia_pgd"])
        env = ctx.make_env()
        try:
            obs, _ = env.reset(seed=0)
            obs_arr = np.asarray(obs, dtype=float)
            obs_batch = np.tile(obs_arr, (1, 1)) + np.random.default_rng(0).normal(0, 0.01, size=(10000, obs_arr.size))

            raw_ctrl, _ = build_controller(specs["lipschitz_L4"], specs, ctx, 0.05)
            cdz_ctrl, _ = build_controller({"id": "cdz_L4", "kind": "cdz", "base": "lipschitz_L4", "params": {"margin": 0.1}}, specs, ctx, 0.05)
            ibp_ctrl, _ = _build_ibp_wrapper(raw_ctrl, env, ctx, tm, 0.02, "lipschitz_L4")

            for name, fn in [("raw_mlp", raw_ctrl), ("global_cdz", cdz_ctrl), ("cdz_ibp", ibp_ctrl)]:
                if hasattr(fn, "reset"):
                    fn.reset()
                for i in range(500):
                    fn(obs_batch[i])
                times_us = []
                for i in range(10000):
                    t0 = time.perf_counter_ns()
                    fn(obs_batch[i])
                    times_us.append((time.perf_counter_ns() - t0) / 1000.0)
                arr = np.asarray(times_us, dtype=float)
                rows.append({
                    "env": env_name,
                    "dt": dt,
                    "freq_hz": round(1.0 / dt, 1),
                    "budget_us": round(dt * 1e6, 1),
                    "controller": name,
                    "mean_us": float(arr.mean()),
                    "median_us": float(np.median(arr)),
                    "p95_us": float(np.percentile(arr, 95)),
                    "p99_us": float(np.percentile(arr, 99)),
                })
        finally:
            env.close()
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", type=str, default="outputs/revision_ec2")
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
    seeds = [0, 1, 2, 3, 4]
    t_start = time.time()

    # 1. Latency benchmark (single-thread CPU, fast ~5s)
    if args.skip_done and (out_dir / "latency_benchmark.csv").exists():
        print("=== [1/4] latency_benchmark.csv already exists -> SKIP ===", flush=True)
    else:
        print("=== [1/4] Single-thread CPU latency benchmark (M2) ===", flush=True)
        lat_df = _bench_latency(cfg)
        lat_df.to_csv(out_dir / "latency_benchmark.csv", index=False)
        print(lat_df.to_string(index=False), flush=True)

    # 2. RQ4 Multi-controller active sweep (C2.1 + C2.2 Fig 7, deduplicated)
    if args.skip_done and (out_dir / "rq4_adaptive_multi_v2.csv").exists() and (out_dir / "cdz_ibp_adaptive_v2.csv").exists():
        print("=== [2/4] rq4_adaptive_multi_v2.csv & cdz_ibp_adaptive_v2.csv already exist -> SKIP ===", flush=True)
    else:
        print("=== [2/4] RQ4 Multi-controller + IBP-box AdaptiveTIA sweep (C2.1 & C2.2) ===", flush=True)
        rq4_jobs = [
            (env, 0.25, mid, s, 0.05, round(0.05 * r, 6), 50, cfg)
            for env in ["portfolio", "market_making", "pendulum", "hopper"]
            for mid in ["cdz_lip_L1", "cdz_ibp_lip_L4", "hyrl"]
            for r in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
            for s in seeds
        ]
        rq4_raw = pd.DataFrame(_run_pool(_job_rq4_active, rq4_jobs, args.workers, "RQ4_ACTIVE"))
        rq4_raw.to_csv(out_dir / "rq4_adaptive_multi_v2_raw.csv", index=False)
        _agg(rq4_raw, ["env", "dt", "method", "eps_cert", "eps_att", "ratio"]).to_csv(
            out_dir / "rq4_adaptive_multi_v2.csv", index=False
        )
        # Derive cdz_ibp_adaptive_v2 directly from cdz_ibp_lip_L4 rows (no duplicate evaluation!)
        ibp_ad_raw = rq4_raw[rq4_raw["method"] == "cdz_ibp_lip_L4"].copy()
        ibp_ad_raw["controller"] = "lipschitz_L4"
        ibp_ad_raw = ibp_ad_raw.drop(columns=["method"])
        ibp_ad_raw.to_csv(out_dir / "cdz_ibp_adaptive_v2_raw.csv", index=False)
        _agg(ibp_ad_raw, ["env", "dt", "controller", "eps_cert", "eps_att", "ratio"]).to_csv(
            out_dir / "cdz_ibp_adaptive_v2.csv", index=False
        )

    # 3. Non-frozen Ablation Table 2 at Portfolio dt0/4 (C2.3)
    if args.skip_done and (out_dir / "ablation_v2.csv").exists():
        print("=== [3/4] ablation_v2.csv already exists -> SKIP ===", flush=True)
    else:
        print("=== [3/4] Non-frozen Portfolio dt0/4 ablation (C2.3) ===", flush=True)
        variants = [
            "attack_no_reward_constraint",
            "attack_black_box_alt",
            "raw_ppo",
            "raw_iappo",
            "raw_iappo_adv",
            "raw_lip_L4",
            "full_defense_ibp",
            "without_ibp_global_L4",
            "without_lip_ppo_ibp",
            "cdz_global_L1",
            "ibp_iappo_nohold",
            "margin_half_ibp",
            "margin_double_ibp",
            "empirical_slope_L4",
            "empirical_slope_ppo",
        ]
        ab_jobs = [(v, s, 100, cfg) for v in variants for s in seeds]
        ab_raw = pd.DataFrame(_run_pool(_job_ablation, ab_jobs, args.workers, "ABLATION_V2"))
        ab_raw.to_csv(out_dir / "ablation_v2_raw.csv", index=False)
        _agg(ab_raw, ["variant", "env", "dt", "attack"]).to_csv(out_dir / "ablation_v2.csv", index=False)

    # 4. CDZ-IBP Summary with Fees & Net Return (M1/C3)
    if args.skip_done and (out_dir / "cdz_ibp_summary_v2.csv").exists():
        print("=== [4/4] cdz_ibp_summary_v2.csv already exists -> SKIP ===", flush=True)
    else:
        print("=== [4/4] CDZ-IBP summary with Fee_att & Net Return (M1/C3) ===", flush=True)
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
        ibp_raw = pd.DataFrame(_run_pool(_job_cdz_ibp, ibp_jobs, args.workers, "CDZ_IBP_V2"))
        ibp_raw.to_csv(out_dir / "cdz_ibp_summary_v2_raw.csv", index=False)
        _agg(ibp_raw, ["env", "dt_mult", "dt", "controller", "semantics", "eps", "mu_a"]).to_csv(
            out_dir / "cdz_ibp_summary_v2.csv", index=False
        )

    print(f"ALL REVISION EC2 EXPERIMENTS DONE in {time.time() - t_start:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
