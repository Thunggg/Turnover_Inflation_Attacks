"""RQ2, existing defenses (Sec. 8.3, Table 1): SA-PPO, Lipschitz, HyRL-style hysteresis, IA-PPO, CDZ under TIA-PGD.

    python -m tia.experiments.run_rq2 [--smoke] [--stage prepare|run|evaluate|all] [--workers N]
"""

from __future__ import annotations

from ._entry import main_for

CONFIG = "configs/rq2.yaml"
SMOKE_CONFIG = "configs/smoke/rq2_smoke.yaml"


def main(argv: list[str] | None = None) -> int:
    return main_for(CONFIG, "rq2_main", SMOKE_CONFIG, argv, __doc__ or "")


if __name__ == "__main__":
    raise SystemExit(main())
