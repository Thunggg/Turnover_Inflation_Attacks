"""RQ1, scaling of the attack (Sec. 8.2): induced turnover and fees of TIA versus dt and eps, undefended PPO.

    python -m tia.experiments.run_rq1 [--smoke] [--stage prepare|run|evaluate|all] [--workers N]
"""

from __future__ import annotations

from ._entry import main_for

CONFIG = "configs/rq1.yaml"
SMOKE_CONFIG = "configs/smoke/rq1_smoke.yaml"


def main(argv: list[str] | None = None) -> int:
    return main_for(CONFIG, "rq1_main", SMOKE_CONFIG, argv, __doc__ or "")


if __name__ == "__main__":
    raise SystemExit(main())
