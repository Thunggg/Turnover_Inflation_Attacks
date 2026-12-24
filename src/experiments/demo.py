"""Synthetic end-to-end demo and the output-folder integrity scan.

The demo runs every stage of the pipeline on tiny settings (CPU, no torch needed, under a
minute): the numerical theory checks, a reduced theory validation, the scripted-controller
smoke grid (simulators, attacks, defenses, certificate, detection, aggregation) and the
matplotlib previews. Every folder it writes is labelled ``synthetic_smoke_test``.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from ..utils.io import load_config, resolve_under_outputs
from ..utils.provenance import (
    RUN_RECORD,
    SYNTHETIC_LABEL,
    RunRecord,
    label_synthetic_csv,
    load_run_record,
    validate_run_record,
)

log = logging.getLogger(__name__)
_SKIP_DIRS = ("checkpoints",)


def _step(kind: str, step: dict[str, Any], cfg_dir: Path, run_dir: Path, outputs: Path) -> list[Path]:
    if kind == "verify_theory":
        from .verify_theory import verify_theory

        path, ok = verify_theory(run_dir, fast=bool(step.get("fast", True)), seed=int(step.get("seed", 0)))
        if not ok:
            log.warning("a theory check failed; see %s", path.with_suffix(".md"))
        return [path]
    if kind == "theory_validation":
        from .theory_validation import run_theory_validation

        cfg = load_config(cfg_dir / step["config"])
        if cfg["result_type"] != "synthetic_smoke_test":
            raise ValueError("demo steps must use synthetic_smoke_test configs")
        rec = RunRecord(run_id=run_dir.name, result_type="synthetic_smoke_test", config=cfg,
                        seeds=list(cfg["theory_validation"]["thm_a"]["seeds"]), notes=f"config: {step['config']}")
        run_dir.mkdir(parents=True, exist_ok=True)
        paths = run_theory_validation(cfg["theory_validation"], run_dir)
        for p in paths:
            label_synthetic_csv(p)
        rec.finish([p.name for p in paths])
        rec.write(run_dir)
        return paths
    if kind == "run":
        from .runner import run_config

        cfg = load_config(cfg_dir / step["config"])
        if cfg["result_type"] != "synthetic_smoke_test":
            raise ValueError("demo steps must use synthetic_smoke_test configs")
        cfg["checkpoint_root"] = str(resolve_under_outputs(cfg.get("checkpoint_root", "outputs/checkpoints"), outputs))
        run_config(cfg, run_dir, stage="all", workers=int(step.get("workers", 1)), config_path=step["config"])
        return [run_dir / "summary.csv"]
    raise ValueError(f"unknown demo step {kind!r}")


def run_demo(config_path: Path, outputs: Path, run_id: str | None = None) -> list[Path]:
    """Run the demo described by ``config_path``; return the files it wrote."""
    config_path = Path(config_path)
    cfg = load_config(config_path)
    if cfg.get("result_type") != "synthetic_smoke_test":
        raise ValueError("the demo config must declare result_type: synthetic_smoke_test")
    root = Path(outputs) / (run_id or cfg.get("demo_id", "synthetic_demo"))
    if root.exists():
        if not (root / RUN_RECORD).exists() or load_run_record(root).get("result_type") != "synthetic_smoke_test":
            raise FileExistsError(f"{root} exists and is not a synthetic demo folder; refusing to overwrite")
        shutil.rmtree(root)
    root.mkdir(parents=True)
    record = RunRecord(run_id=root.name, result_type="synthetic_smoke_test", config=cfg, seeds=[],
                       notes=f"config: {config_path.name}; synthetic demo of the full pipeline")
    written: list[Path] = []
    for step in cfg["steps"]:
        sub = root / step["name"]
        log.info("demo step %s (%s)", step["name"], step["kind"])
        written += _step(step["kind"], step, config_path.parent, sub, Path(outputs))
        if cfg.get("plots", True) and step["kind"] in ("theory_validation", "run"):
            from .plot_previews import make_previews

            written += make_previews(sub, sub / "plots")
    record.finish([p.relative_to(root).as_posix() for p in written])
    record.write(root)
    readme = root / "README.txt"
    readme.write_text(f"{SYNTHETIC_LABEL}\n\nEvery number in this folder comes from tiny synthetic settings that "
                      "test the code path. None of it is a paper result.\n")
    return [*written, root / RUN_RECORD, readme]


def scan_outputs(outputs: Path) -> list[str]:
    """Problems with result folders under ``outputs``: every folder that holds a result file
    (csv, json, png, tex) must sit inside a folder with a complete run record, and synthetic
    records must carry the synthetic label."""
    outputs = Path(outputs)
    problems: list[str] = []
    if not outputs.exists():
        return problems
    for rec_path in outputs.rglob(RUN_RECORD):
        try:
            rec = load_run_record(rec_path.parent)
        except (OSError, ValueError) as exc:
            problems.append(f"{rec_path}: unreadable ({exc})")
            continue
        problems += [f"{rec_path.parent}: {p}" for p in validate_run_record(rec)]
    for f in outputs.rglob("*"):
        if not f.is_file() or f.suffix not in (".csv", ".json", ".png", ".tex"):
            continue
        rel = f.relative_to(outputs)
        if rel.parts and any(rel.parts[0].startswith(s) for s in _SKIP_DIRS):
            continue
        if not any((parent / RUN_RECORD).exists() for parent in f.parents if outputs in (parent, *parent.parents)):
            problems.append(f"{f}: result file outside any run folder with {RUN_RECORD}")
    return problems
