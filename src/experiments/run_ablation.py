"""One row of Table 2 (Sec. 8.6) alone: ``--name`` is a file of configs/ablations/.

    python -m tia.experiments.run_ablation --name without_gate [--stage ...] [--workers N]

The full table is configs/rq5.yaml (python -m tia.experiments.run_rq5).
"""

from __future__ import annotations

import argparse

from ._entry import main_for


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--name", required=True)
    known, rest = ap.parse_known_args(argv)
    return main_for(f"configs/ablations/{known.name}.yaml", f"ablation_{known.name}", None, rest, __doc__ or "")


if __name__ == "__main__":
    raise SystemExit(main())
