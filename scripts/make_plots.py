#!/usr/bin/env python
"""Matplotlib previews of a run folder (synthetic runs are labelled in the title and file name).

    python scripts/make_plots.py --input outputs/synthetic_demo/scripted_grid --output outputs/synthetic_demo/plots
"""

from __future__ import annotations

import argparse
import sys

from tia.cli import main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=None)
    a = ap.parse_args()
    argv = ["plots", "--input", a.input] + (["--output", a.output] if a.output else [])
    sys.exit(main(argv))
