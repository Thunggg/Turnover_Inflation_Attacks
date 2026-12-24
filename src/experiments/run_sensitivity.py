"""Sensitivity studies (App. B): ``--name`` is eps_grid, margin, fee_ratio or eta (configs/sensitivity/).

    python -m tia.experiments.run_sensitivity --name margin [--stage ...] [--workers N]
"""

from __future__ import annotations

import argparse

from ._entry import main_for


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--name", required=True, choices=["eps_grid", "margin", "fee_ratio", "eta"])
    known, rest = ap.parse_known_args(argv)
    return main_for(f"configs/sensitivity/{known.name}.yaml", f"sens_{known.name}", None, rest, __doc__ or "")


if __name__ == "__main__":
    raise SystemExit(main())
