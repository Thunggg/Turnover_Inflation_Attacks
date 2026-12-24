"""RQ5, ablations and detectability (Sec. 8.6, Table 2): one variant per row, CUSUM at matched false-alarm rate.

    python -m tia.experiments.run_rq5 [--smoke] [--stage prepare|run|evaluate|all] [--workers N]
"""

from __future__ import annotations

from ._entry import main_for

CONFIG = "configs/rq5.yaml"
SMOKE_CONFIG = "configs/smoke/rq5_smoke.yaml"


def main(argv: list[str] | None = None) -> int:
    return main_for(CONFIG, "rq5_main", SMOKE_CONFIG, argv, __doc__ or "")


if __name__ == "__main__":
    raise SystemExit(main())
