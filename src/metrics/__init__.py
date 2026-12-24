"""Metrics, seed statistics and CUSUM detection."""

from .detection import CusumDetector, calibrate, cusum, detection_delay
from .metrics import (
    EPISODE_METRICS,
    certified_count,
    discounted_return,
    fees,
    paired_difference,
    switch_count,
    tracking_loss,
    turnover,
)
from .statistics import aggregate_seeds, bootstrap_ci, iqm, mean_std, stratified_bootstrap_iqm

__all__ = [
    "EPISODE_METRICS", "CusumDetector", "aggregate_seeds", "bootstrap_ci", "calibrate", "certified_count",
    "cusum", "detection_delay", "discounted_return", "fees", "iqm", "mean_std", "paired_difference",
    "stratified_bootstrap_iqm", "switch_count", "tracking_loss", "turnover",
]
