"""Shared command line of the ``run_rq*``, ``run_ablation`` and ``run_sensitivity`` modules."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..utils.io import load_config, resolve_under_outputs
from ..utils.logging import configure
from .runner import run_config

REPO = Path(__file__).resolve().parents[3]


def main_for(config: str, run_id: str, smoke_config: str | None, argv: list[str] | None, doc: str) -> int:
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--config", default=None, help=f"default {config}")
    ap.add_argument("--smoke", action="store_true", help=f"use the tiny smoke config ({smoke_config})")
    ap.add_argument("--stage", choices=["prepare", "run", "evaluate", "all"], default="all")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--outputs", default="outputs")
    a = ap.parse_args(argv)
    configure()
    if a.smoke and not smoke_config:
        ap.error("no smoke config for this entry point")
    path: str = a.config or (smoke_config if a.smoke and smoke_config else config)
    path_p = Path(path) if Path(path).exists() else REPO / path
    cfg = load_config(path_p)
    cfg["checkpoint_root"] = str(resolve_under_outputs(cfg.get("checkpoint_root", "outputs/checkpoints"), a.outputs))
    rid = a.run_id or (f"smoke_{run_id}" if a.smoke else run_id)
    run_config(cfg, Path(a.outputs) / rid, stage=a.stage, workers=a.workers, config_path=path)
    return 0
