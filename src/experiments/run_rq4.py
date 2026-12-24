"""RQ4, adaptive attacker (Sec. 8.5, Fig. 7): wrapper-aware TIA, eps_att from 0.5 to 2 times eps_cert.

    python -m tia.experiments.run_rq4 [--smoke] [--stage prepare|run|evaluate|all] [--workers N]
"""

from __future__ import annotations

from ._entry import main_for

CONFIG = "configs/rq4.yaml"
SMOKE_CONFIG = "configs/smoke/rq4_smoke.yaml"


def main(argv: list[str] | None = None) -> int:
    return main_for(CONFIG, "rq4_main", SMOKE_CONFIG, argv, __doc__ or "")


if __name__ == "__main__":
    raise SystemExit(main())
