"""Command-line interface.

Draining the Fee Budget: Turnover-Inflation Attacks on Reinforcement-Learning Controllers
and Certified Dead Zones (artifact code).

  python -m tia.cli demo --config configs/synthetic_demo.yaml
  python -m tia.cli run --config configs/rq1.yaml --stage all --run-id rq1_main --workers 8
  python -m tia.cli theory-validate --config configs/theory_validation.yaml --run-id theory_main
  python -m tia.cli verify-theory [--full]
  python -m tia.cli aggregate --input outputs/rq1_main
  python -m tia.cli plots --input outputs/rq1_main --output outputs/rq1_main/plots
  python -m tia.cli export --input outputs/theory_main outputs/rq2_main --paper-dir ../paper_copy
  python -m tia.cli plan --config configs/rq*.yaml
  python -m tia.cli check-outputs
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from . import PAPER_TITLE
from .utils.io import load_config, resolve_under_outputs
from .utils.logging import configure
from .utils.provenance import RUN_RECORD, RunRecord, load_run_record, make_run_id, validate_run_record

log = logging.getLogger("tia.cli")


def _run_dir(outputs: str, run_id: str | None, prefix: str) -> Path:
    return Path(outputs) / (run_id or make_run_id(prefix))


def cmd_theory_validate(args: argparse.Namespace) -> int:
    from .experiments.theory_validation import run_theory_validation

    cfg = load_config(args.config)
    run_dir = _run_dir(args.outputs, args.run_id, "theory_validation")
    record = RunRecord(run_id=run_dir.name, result_type=cfg["result_type"], config=cfg,
                       seeds=list(cfg["theory_validation"]["thm_a"]["seeds"]),
                       solver_settings={"scheme": "Euler", "thm_a": cfg["theory_validation"]["thm_a"],
                                        "thm_b": cfg["theory_validation"]["thm_b"]},
                       notes=f"config: {args.config}")
    t0 = time.time()
    paths = run_theory_validation(cfg["theory_validation"], run_dir)
    if cfg["result_type"] == "synthetic_smoke_test":
        from .utils.provenance import label_synthetic_csv

        for p in paths:
            label_synthetic_csv(p)
    record.finish([p.name for p in paths])
    record.notes += f"; wall_time_s={time.time() - t0:.1f}"
    record.write(run_dir)
    print(run_dir)
    return 0


def cmd_verify_theory(args: argparse.Namespace) -> int:
    from .experiments.verify_theory import verify_theory

    run_dir = _run_dir(args.outputs, args.run_id, "theory_checks")
    path, ok = verify_theory(run_dir, fast=not args.full, seed=args.seed)
    print(path)
    if not ok:
        print("WARNING: at least one theory check failed; see theory_checks.md (possible paper inconsistency)")
    return 0 if ok else 1


def cmd_run(args: argparse.Namespace) -> int:
    from .experiments.runner import run_config

    cfg = load_config(args.config)
    cfg["checkpoint_root"] = str(resolve_under_outputs(cfg.get("checkpoint_root", "outputs/checkpoints"), args.outputs))
    run_dir = _run_dir(args.outputs, args.run_id, str(cfg.get("rq", "run")))
    run_config(cfg, run_dir, stage=args.stage, workers=args.workers, config_path=args.config)
    print(run_dir)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    import json

    from .experiments.runner import plan_summary

    for path in args.config:
        print(path, json.dumps(plan_summary(load_config(path))))
    return 0


def cmd_aggregate(args: argparse.Namespace) -> int:
    from .experiments.runner import run_config

    rec = load_run_record(args.input)
    run_config(rec["config"], Path(args.input), stage="evaluate")
    print(Path(args.input) / "summary.csv")
    return 0


def cmd_plots(args: argparse.Namespace) -> int:
    from .experiments.plot_previews import make_previews

    for p in make_previews(Path(args.input), Path(args.output or Path(args.input) / "plots")):
        print(p)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .experiments.export_paper_data import ExportRefused, export_runs

    try:
        written = export_runs([Path(p) for p in args.input], Path(args.paper_dir),
                              args.table1_envs.split(",") if args.table1_envs else None, args.rq4_env)
    except ExportRefused as exc:
        print(f"export refused: {exc}", file=sys.stderr)
        return 2
    for p in written:
        print(p)
    return 0


def cmd_check_outputs(args: argparse.Namespace) -> int:
    from .experiments.demo import scan_outputs

    problems = scan_outputs(Path(args.outputs))
    for p in problems:
        print(p)
    return 1 if problems else 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .experiments.demo import run_demo

    for p in run_demo(Path(args.config), Path(args.outputs)):
        print(p)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tia", description=PAPER_TITLE + " (artifact code)")
    p.add_argument("--outputs", default="outputs", help="output root (default: outputs)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("demo", help="synthetic demo (smoke test, labelled as such)")
    s.add_argument("--config", default="configs/synthetic_demo.yaml")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("run", help="run a research-question config")
    s.add_argument("--config", required=True)
    s.add_argument("--stage", choices=["prepare", "run", "evaluate", "all"], default="all")
    s.add_argument("--run-id", default=None, help="fixed id makes the run resumable")
    s.add_argument("--workers", type=int, default=1)
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("plan", help="count cells, trainings and timesteps of configs (no work done)")
    s.add_argument("--config", nargs="+", required=True)
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("theory-validate", help="numerical validation (Figs. 3, 5, 6, Table 4)")
    s.add_argument("--config", default="configs/theory_validation.yaml")
    s.add_argument("--run-id", default=None)
    s.set_defaults(func=cmd_theory_validate)

    s = sub.add_parser("verify-theory", help="numerical checks of every formal result")
    s.add_argument("--full", action="store_true", help="more Monte Carlo paths")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--run-id", default=None)
    s.set_defaults(func=cmd_verify_theory)

    s = sub.add_parser("aggregate", help="re-run the evaluate stage of a run directory")
    s.add_argument("--input", required=True)
    s.set_defaults(func=cmd_aggregate)

    s = sub.add_parser("plots", help="matplotlib previews of a run")
    s.add_argument("--input", required=True)
    s.add_argument("--output", default=None)
    s.set_defaults(func=cmd_plots)

    s = sub.add_parser("export", help="write paper files from real_experiment runs")
    s.add_argument("--input", nargs="+", required=True)
    s.add_argument("--paper-dir", required=True, help="a COPY of the paper folder")
    s.add_argument("--table1-envs", default=None)
    s.add_argument("--rq4-env", default="portfolio")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("check-outputs", help="every output folder has a valid run record")
    s.set_defaults(func=cmd_check_outputs)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure(logging.DEBUG if args.verbose else logging.INFO)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

__all__ = ["RUN_RECORD", "build_parser", "main", "validate_run_record"]
