#!/usr/bin/env python
"""Run one research-question config in resumable stages.

    python scripts/run_experiment.py --config configs/rq1.yaml --stage prepare --run-id rq1_main
    python scripts/run_experiment.py --config configs/rq1.yaml --stage run --run-id rq1_main --workers 16
    python scripts/run_experiment.py --config configs/rq1.yaml --stage evaluate --run-id rq1_main

A config with ``experiment: theory_validation`` runs the numerical validation instead
(``--stage`` is ignored). Use the same ``--run-id`` for all stages; an interrupted ``run``
stage resumes where it stopped.
"""

from __future__ import annotations

import argparse
import sys

from tia.cli import main
from tia.utils.io import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["prepare", "run", "evaluate", "all"], default="all")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--outputs", default="outputs")
    a = ap.parse_args()
    if load_config(a.config).get("experiment") == "theory_validation":
        argv = ["--outputs", a.outputs, "theory-validate", "--config", a.config]
    else:
        argv = ["--outputs", a.outputs, "run", "--config", a.config, "--stage", a.stage, "--workers", str(a.workers)]
    if a.run_id:
        argv += ["--run-id", a.run_id]
    sys.exit(main(argv))
