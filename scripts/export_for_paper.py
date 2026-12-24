#!/usr/bin/env python
"""Write the paper's data files from finished real_experiment runs.

    python scripts/export_for_paper.py --input outputs/theory_main outputs/rq2_main --paper-dir ../paper_copy

Refuses synthetic_smoke_test runs and runs with an incomplete run record. Point
--paper-dir at a COPY of the paper folder; the draft itself is never modified by this tool.
"""

from __future__ import annotations

import argparse
import sys

from tia.cli import main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--paper-dir", required=True)
    ap.add_argument("--table1-envs", default=None)
    ap.add_argument("--rq4-env", default="portfolio")
    a = ap.parse_args()
    argv = ["export", "--input", *a.input, "--paper-dir", a.paper_dir, "--rq4-env", a.rq4_env]
    if a.table1_envs:
        argv += ["--table1-envs", a.table1_envs]
    sys.exit(main(argv))
