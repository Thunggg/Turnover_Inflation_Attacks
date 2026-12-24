"""RQ3, the certified dead zone (Sec. 8.4): action changes against the certificate M_d(x), clean-reward cost.

    python -m tia.experiments.run_rq3 [--smoke] [--stage prepare|run|evaluate|all] [--workers N]
"""

from __future__ import annotations

from ._entry import main_for

CONFIG = "configs/rq3.yaml"
SMOKE_CONFIG = "configs/smoke/rq3_smoke.yaml"


def main(argv: list[str] | None = None) -> int:
    return main_for(CONFIG, "rq3_main", SMOKE_CONFIG, argv, __doc__ or "")


if __name__ == "__main__":
    raise SystemExit(main())
