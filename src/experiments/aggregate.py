"""Aggregation helpers shared by the runner, the exporter and the tests.

``summarise_rows`` averages per-episode rows within each seed, then gives mean, std (ddof 0,
the draft's "mean +- std over seeds") and a bootstrap CI over seeds
(``tia.metrics.statistics.aggregate_seeds``)."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from ..metrics.statistics import aggregate_seeds

CELL_KEYS = ("variant", "env", "dt", "controller", "attack", "eps")


def summarise_rows(rows: pd.DataFrame, metrics: Sequence[str], keys: Sequence[str] = CELL_KEYS) -> pd.DataFrame:
    keys = [k for k in keys if k in rows.columns]
    metrics = [m for m in metrics if m in rows.columns]
    return aggregate_seeds(rows, keys, metrics)
