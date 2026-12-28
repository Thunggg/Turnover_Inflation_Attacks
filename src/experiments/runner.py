"""Generic research-question runner with three resumable stages.

* ``prepare``: observation scales, trained checkpoints (shared across configs) and, when an
  attack needs it, the task-reward critic of each controller;
* ``run``: one job per cell (env, dt, seed, controller, attack, eps); each writes
  ``rows/<cell>.csv`` with one row per evaluation episode; existing files are skipped, so an
  interrupted run resumes;
* ``evaluate``: concatenates rows into ``raw_results.csv`` and aggregates over episodes and
  seeds into ``summary.csv`` (mean, std, bootstrap CI).

Every run directory gets ``run_record.json`` (``tia.utils.provenance``). Jobs can run in
parallel processes (``workers``); each process uses one torch thread.
"""

from __future__ import annotations

import concurrent.futures as cf
import gc
import hashlib
import json
import logging
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..envs.registry import ENV_SPECS, decision_grid, env_attr
from ..metrics.statistics import aggregate_seeds
from ..utils.io import ensure_dir, write_json
from ..utils.provenance import RunRecord, load_run_record
from ..utils.seeding import eval_seed, set_global_seed
from ..utils.validation import ConfigError, require_keys
from . import factory as F
from .evaluation import evaluate_pairs

log = logging.getLogger(__name__)
SUMMARY_METRICS = [
    "task_return_clean",
    "task_return_att",
    "task_return_induced",
    "net_return_clean",
    "net_return_att",
    "turnover_clean",
    "turnover_att",
    "turnover_induced",
    "switches_clean",
    "switches_att",
    "switches_induced",
    "fees_clean",
    "fees_att",
    "fees_induced",
    "reward_loss",
    "task_return_disc_clean",
    "task_return_disc_att",
    "cert_Md_att",
    "cert_switches_att",
    "switch_ratio_att",
    "max_scaled_perturbation_att",
    "det_fa_reward",
    "det_fa_action",
    "det_delay_reward",
    "det_delay_action",
    "det_hit_reward",
    "det_hit_action",
]


# ----------------------------------------------------------------- config handling
def validate_config(cfg: dict[str, Any]) -> None:
    require_keys(cfg, ["rq", "result_type", "envs", "controllers", "attacks", "seeds", "eval", "train"])
    ids = [c["id"] for c in cfg["controllers"]]
    if len(ids) != len(set(ids)):
        raise ConfigError("controller ids must be unique")
    for c in cfg["controllers"]:
        if c["kind"] in F.WRAPPERS and c.get("base") not in ids:
            raise ConfigError(f"controller {c['id']}: base {c.get('base')!r} not defined")
    for alias, ecfg in cfg["envs"].items():
        name = (ecfg or {}).get("name", alias)
        if name not in ENV_SPECS:
            raise ConfigError(f"unknown environment {name} (entry {alias})")
    for key, pool in (
        ("evaluate_envs", list(cfg["envs"])),
        ("evaluate_controllers", ids),
        ("evaluate_attacks", [a["id"] for a in cfg["attacks"]]),
    ):
        missing = [x for x in (cfg.get(key) or []) if x not in pool]
        if missing:
            raise ConfigError(f"{key}: undefined ids {missing}")
    for v in cfg.get("variants") or []:
        if v["controller"] not in ids or v["attack"] not in [a["id"] for a in cfg["attacks"]]:
            raise ConfigError(f"variant {v['id']}: undefined controller or attack")
    if "variants" not in cfg:
        require_keys(cfg, ["eps"])


def env_dts(alias: str, ecfg: dict[str, Any]) -> list[float]:
    name = ecfg.get("name", alias)
    dts = ecfg.get("dts", "grid")
    grid = decision_grid(name, int(ecfg.get("n_dts", 5)), ecfg.get("dt0")) if dts == "grid" else [float(d) for d in dts]
    sel = ecfg.get("dt_select", "all")
    if sel == "finest":
        return [min(grid)]
    if sel == "coarsest":
        return [max(grid)]
    return grid


def cell_list(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Cartesian product of envs x dts x seeds x controllers x attacks x eps, or the explicit
    ``variants`` (Table 2) x envs x dts x seeds."""
    cells = []
    only = set(cfg.get("only_variants") or [])
    env_sel = cfg.get("evaluate_envs") or list(cfg["envs"])
    ctrl_sel = set(cfg.get("evaluate_controllers") or [c["id"] for c in cfg["controllers"]])
    att_sel = set(cfg.get("evaluate_attacks") or [a["id"] for a in cfg["attacks"]])
    for env_name in env_sel:
        ecfg = cfg["envs"][env_name] or {}
        for dt in env_dts(env_name, ecfg):
            for seed in cfg["seeds"]:
                if "variants" in cfg:
                    for v in cfg["variants"]:
                        if only and v["id"] not in only:
                            continue
                        for eps in v.get("eps", cfg.get("eps", [0.05])):
                            cells.append(
                                dict(
                                    env=env_name,
                                    dt=dt,
                                    seed=seed,
                                    controller=v["controller"],
                                    attack=v["attack"],
                                    eps=float(eps),
                                    variant=v["id"],
                                )
                            )
                    continue
                for c in cfg["controllers"]:
                    if c["id"] not in ctrl_sel or env_name in (c.get("skip_envs") or []):
                        continue
                    for a in cfg["attacks"]:
                        if a["id"] not in att_sel:
                            continue
                        for eps in cfg["eps"]:
                            cells.append(
                                dict(
                                    env=env_name,
                                    dt=dt,
                                    seed=seed,
                                    controller=c["id"],
                                    attack=a["id"],
                                    eps=float(eps),
                                    variant="",
                                )
                            )
    return cells


def cell_key(cell: dict[str, Any]) -> str:
    raw = json.dumps(cell, sort_keys=True)
    readable = (
        f"{cell['env']}_dt{cell['dt']:.6g}_s{cell['seed']}_{cell['controller']}_{cell['attack']}_e{cell['eps']:g}"
    )
    return f"{readable}_{hashlib.sha1(raw.encode()).hexdigest()[:8]}"


def make_context(cfg: dict[str, Any], env_alias: str, dt: float, seed: int) -> F.CellContext:
    ecfg = cfg["envs"][env_alias] or {}
    ctx = F.CellContext(
        ecfg.get("name", env_alias),
        dt,
        seed,
        dict(ecfg.get("kwargs") or {}),
        Path(cfg["checkpoint_root"]),
        cfg["train"],
    )
    ctx.obs_scale = F.obs_scale_for(ctx, cfg.get("obs_scale", "estimate"))
    return ctx


def _specs(cfg: dict[str, Any]) -> tuple[dict[str, dict], dict[str, dict]]:
    return {c["id"]: c for c in cfg["controllers"]}, {a["id"]: a for a in cfg["attacks"]}


def _needs_critic(attack_spec: dict[str, Any]) -> bool:
    p = attack_spec.get("params") or {}
    return attack_spec["kind"] == "return_attack" or (
        attack_spec["kind"] in ("tia_pgd", "tia_fd") and p.get("stealth_fraction") is not None
    )


def _trainables_of(spec_id: str, specs: dict[str, dict]) -> list[dict]:
    spec = specs[spec_id]
    if spec["kind"] in F.TRAINABLE:
        return [spec]
    if spec["kind"] in F.WRAPPERS:
        return _trainables_of(spec["base"], specs)
    return []


def _critic_owner(spec_id: str, specs: dict[str, dict]) -> dict:
    """The controller whose behaviour the critic evaluates: the base of a wrapper."""
    spec = specs[spec_id]
    return _critic_owner(spec["base"], specs) if spec["kind"] in F.WRAPPERS else spec


# ----------------------------------------------------------------- jobs (top level: picklable)
def _init_worker() -> None:
    try:
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except ImportError:
        pass


def _train_job(cfg: dict[str, Any], env_name: str, dt: float, seed: int, spec: dict[str, Any]) -> tuple[str, int]:
    ctx = make_context(cfg, env_name, dt, seed)
    path, steps = F.ensure_trained(ctx, spec, float(cfg["train"].get("eps_train", 0.05)))
    return str(path), steps


def _critic_job(cfg: dict[str, Any], env_name: str, dt: float, seed: int, owner_id: str) -> int:
    ctx = make_context(cfg, env_name, dt, seed)
    cspecs, _ = _specs(cfg)
    controller, _ = F.build_controller(cspecs[owner_id], cspecs, ctx, 0.0)
    _, steps = F.ensure_critic(ctx, cspecs[owner_id], controller, cfg.get("critic") or {})
    return int(steps)


def _eval_job(cfg: dict[str, Any], cell: dict[str, Any], rows_dir: str) -> tuple[str, int]:
    from ..attacks import build_attack

    out = Path(rows_dir) / f"{cell_key(cell)}.csv"
    if out.exists():
        return str(out), 0
    set_global_seed(cell["seed"])
    ctx = make_context(cfg, cell["env"], cell["dt"], cell["seed"])
    cspecs, aspecs = _specs(cfg)
    cspec, aspec = cspecs[cell["controller"]], aspecs[cell["attack"]]
    controller, info = F.build_controller(cspec, cspecs, ctx, cell["eps"])
    tm = F.threat_model_for(ctx, cell["eps"], aspec)
    env = ctx.make_env()
    try:
        kappa = float(env_attr(env, "kappa", 0.0))
        K = float(env_attr(env, "K", 0.0))
        sem = env_attr(env, "action_semantics", "level")
    finally:
        env.close()
    critic = None
    if _needs_critic(aspec):
        owner = _critic_owner(cspec["id"], cspecs)
        owner_ctrl, _ = F.build_controller(owner, cspecs, ctx, cell["eps"])
        critic, _ = F.ensure_critic(ctx, owner, owner_ctrl, cfg.get("critic") or {})
    attack, impl = build_attack(
        aspec,
        tm,
        controller,
        kappa,
        K,
        sem,
        critic=critic,
        seed=cell["seed"] * 1000 + 17,
    )
    ecfg = cfg["eval"]
    seeds = [eval_seed(cell["seed"], e) for e in range(int(ecfg["episodes"]))]
    cert_d = info.get("cert_d") if ecfg.get("certificate", False) else None
    rows = evaluate_pairs(
        ctx.make_env,
        controller,
        attack if aspec["kind"] != "none" else None,
        tm,
        seeds,
        ctx.gamma,
        certificate_d=cert_d,
        detection=ecfg.get("detection"),
    )
    df = pd.DataFrame(rows)
    assert ctx.obs_scale is not None
    for k, v in {
        **cell,
        **info,
        "attack_impl": impl,
        "obs_scale": json.dumps(np.round(ctx.obs_scale, 6).tolist()),
        "gamma": ctx.gamma,
        "result_type": cfg["result_type"],
    }.items():
        df[k] = v
    ensure_dir(out.parent)
    df.to_csv(out, index=False)
    steps = int(df.get("steps_clean", pd.Series([0])).sum() + df.get("steps_att", pd.Series([0])).sum())
    del df, rows
    gc.collect()
    return str(out), steps


def _map(fn, jobs: list[tuple], workers: int) -> list[Any]:
    if not jobs:
        return []
    if workers <= 1:
        out = []
        total = len(jobs)
        for i, j in enumerate(jobs, 1):
            out.append(fn(*j))
            if i % 25 == 0 or i == total:
                log.info("progress (%s): %d/%d", fn.__name__, i, total)
        return out
    pool_kwargs: dict[str, Any] = {
        "max_workers": workers,
        "initializer": _init_worker,
        "mp_context": multiprocessing.get_context("spawn"),
    }
    out: list[Any] = []
    total = len(jobs)
    with cf.ProcessPoolExecutor(**pool_kwargs) as ex:
        futures = [ex.submit(fn, *j) for j in jobs]
        for i, f in enumerate(cf.as_completed(futures), 1):
            out.append(f.result())
            if i % 25 == 0 or i == total:
                log.info("progress (%s): %d/%d", fn.__name__, i, total)
    return out


# ----------------------------------------------------------------- stages
def plan_jobs(cfg: dict[str, Any]) -> tuple[list[dict], list[tuple], list[tuple]]:
    """Cells, unique training jobs and unique critic jobs of a config (no work done)."""
    cspecs, aspecs = _specs(cfg)
    cells = cell_list(cfg)
    train_jobs, seen = [], set()
    critic_jobs, seen_c = [], set()
    for c in cells:
        for spec in _trainables_of(c["controller"], cspecs):
            key = (c["env"], c["dt"], c["seed"], F.spec_key(spec))
            if key not in seen:
                seen.add(key)
                train_jobs.append((cfg, c["env"], c["dt"], c["seed"], spec))
        if _needs_critic(aspecs[c["attack"]]):
            owner = _critic_owner(c["controller"], cspecs)
            key2 = (c["env"], c["dt"], c["seed"], owner["id"])
            if key2 not in seen_c:
                seen_c.add(key2)
                critic_jobs.append((cfg, c["env"], c["dt"], c["seed"], owner["id"]))
    return cells, train_jobs, critic_jobs


def plan_summary(cfg: dict[str, Any]) -> dict[str, Any]:
    """Counts used to size an EC2 run: cells, PPO trainings, critics, PPO timesteps and
    evaluation episodes (each episode is run clean and attacked)."""
    validate_config(cfg)
    cells, train_jobs, critic_jobs = plan_jobs(cfg)
    total_ts = int(cfg["train"].get("total_timesteps", 0))
    return {
        "cells": len(cells),
        "training_jobs": len(train_jobs),
        "critic_jobs": len(critic_jobs),
        "ppo_timesteps": len(train_jobs) * total_ts,
        "eval_episode_pairs": len(cells) * int(cfg["eval"]["episodes"]),
        "envs": sorted({c["env"] for c in cells}),
        "dts": {e: sorted({c["dt"] for c in cells if c["env"] == e}) for e in sorted({c["env"] for c in cells})},
    }


def stage_prepare(cfg: dict[str, Any], workers: int = 1) -> int:
    cells, train_jobs, critic_jobs = plan_jobs(cfg)
    # observation scales first (cached, avoids races between workers)
    for env_name, dt in sorted({(c["env"], c["dt"]) for c in cells}):
        make_context(cfg, env_name, dt, 0)
    log.info("prepare: %d training jobs, %d critic jobs", len(train_jobs), len(critic_jobs))
    steps = sum(s for _, s in _map(_train_job, train_jobs, workers))
    steps += sum(_map(_critic_job, critic_jobs, workers))
    return steps


def stage_run(cfg: dict[str, Any], run_dir: Path, workers: int = 1) -> int:
    rows_dir = ensure_dir(run_dir / "rows")
    cells = cell_list(cfg)
    log.info("run: %d cells", len(cells))
    results = _map(_eval_job, [(cfg, c, str(rows_dir)) for c in cells], workers)
    return sum(s for _, s in results)


def stage_evaluate(cfg: dict[str, Any], run_dir: Path) -> list[Path]:
    files = sorted((run_dir / "rows").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no result rows in {run_dir / 'rows'}; run the 'run' stage first")
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw_path = run_dir / "raw_results.csv"
    raw.to_csv(raw_path, index=False)
    group = ["env", "dt", "controller", "attack", "eps", "variant"]
    raw["variant"] = raw["variant"].fillna("")
    summary = aggregate_seeds(raw, group, SUMMARY_METRICS)
    first = raw.groupby(group, dropna=False).first().reset_index()
    keep = [
        c
        for c in (
            "tau",
            "L_hat",
            "L_used",
            "L_source",
            "eps_cert",
            "cert_d",
            "certified",
            "cert_reason",
            "cert_exogenous_state",
            "band",
            "attack_impl",
            "reimplementation",
            "controller_kind",
            "result_type",
        )
        if c in first.columns
    ]
    summary = summary.merge(first[group + keep], on=group, how="left")
    sum_path = run_dir / "summary.csv"
    summary.to_csv(sum_path, index=False)
    return [raw_path, sum_path]


def run_config(
    cfg: dict[str, Any], run_dir: Path, stage: str = "all", workers: int = 1, config_path: str | None = None
) -> Path:
    validate_config(cfg)
    run_dir = ensure_dir(run_dir)
    cfg = dict(cfg)
    cfg.setdefault("checkpoint_root", "outputs/checkpoints")
    record_path = run_dir / "run_record.json"
    seeds = list(cfg["seeds"])
    prev = load_run_record(run_dir) if record_path.exists() else {}
    steps0 = int(prev.get("environment_steps", 0))
    record = RunRecord(
        run_id=run_dir.name,
        result_type=cfg["result_type"],
        config=cfg,
        seeds=seeds,
        solver_settings={
            "ppo": cfg["train"].get("ppo", {}),
            "total_timesteps": cfg["train"].get("total_timesteps"),
            "eval": cfg["eval"],
        },
        notes=f"config: {config_path}" if config_path else "",
    )
    if prev.get("start_time"):
        record.start_time = prev["start_time"]
    done = list(prev.get("solver_settings", {}).get("stages_completed", []))
    write_json(run_dir / "resolved_config.json", cfg)
    t0 = time.time()
    steps = steps0
    if stage in ("prepare", "all"):
        steps += stage_prepare(cfg, workers)
    if stage in ("run", "all"):
        steps += stage_run(cfg, run_dir, workers)
    outputs: list[Path] = []
    if stage in ("evaluate", "all"):
        outputs = stage_evaluate(cfg, run_dir)
    record.environment_steps = steps
    done += [s for s in (("prepare", "run", "evaluate") if stage == "all" else (stage,)) if s not in done]
    record.solver_settings["stages_completed"] = done
    record.finish([p.relative_to(run_dir).as_posix() for p in outputs] or prev.get("outputs") or None)
    record.notes = (record.notes + f"; stage={stage}; wall_time_s={time.time() - t0:.1f}").strip("; ")
    record.write(run_dir)
    return run_dir
