#!/usr/bin/env python
"""Synthetic demo of the whole pipeline (CPU, no torch, under a minute).

    python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml

Writes outputs/synthetic_demo/ ; every file there is synthetic smoke-test output, not a paper result.
"""

from __future__ import annotations

import argparse
import sys

from tia.cli import main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/synthetic_demo.yaml")
    ap.add_argument("--outputs", default="outputs")
    a = ap.parse_args()
    sys.exit(main(["--outputs", a.outputs, "demo", "--config", a.config]))
