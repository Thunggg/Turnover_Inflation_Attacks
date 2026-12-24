"""Metrics on hand-computed cases; seed statistics; CUSUM detector."""

import numpy as np
import pandas as pd
import pytest

from tia.metrics.detection import calibrate, cusum, detection_delay
from tia.metrics.metrics import (
    certified_count,
    discounted_return,
    fees,
    paired_difference,
    switch_count,
    tracking_loss,
    turnover,
)
from tia.metrics.statistics import aggregate_seeds, bootstrap_ci, iqm, mean_std, stratified_bootstrap_iqm


def test_turnover_switches_fees_level():
    a = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.0], [0.2, 0.1]])
    assert turnover(a) == pytest.approx(0.5 + 0.0 + 0.4)
    assert switch_count(a) == 2
    assert fees(0.9, 2, kappa=0.01, K=0.5) == pytest.approx(0.009 + 1.0)


def test_turnover_switches_impulse():
    orders = np.array([0.0, 2.0, 0.0, -1.0])
    assert turnover(orders, "impulse") == 3.0 and switch_count(orders, "impulse") == 2


def test_tracking_loss_and_discounting():
    assert tracking_loss(np.array([1.0, 2.0]), np.array([0.0, 0.0]), 0.5) == pytest.approx(2.5)
    assert discounted_return([1.0, 1.0, 1.0], 0.5) == pytest.approx(1.75)


def test_paired_difference():
    d = paired_difference({"turnover": 5.0, "fees": 1.0}, {"turnover": 2.0, "fees": 0.5}, ("turnover", "fees"))
    assert d == {"turnover_induced": 3.0, "fees_induced": 0.5}


def test_certified_count_exact_and_greedy():
    x = np.array([0.0, 1.0, 0.0, 1.0])
    assert certified_count(x[:, None], np.ones(1), 0.9) == (3.0, "exact")
    v, method = certified_count(x[:, None], np.ones(1), 0.9, exact_limit=2)
    assert method == "greedy_upper" and v >= 3
    assert np.isnan(certified_count(x[:, None], np.ones(1), float("nan"))[0])


def test_mean_std_population_and_nan_safe():
    m, s = mean_std([1.0, 3.0, np.nan])
    assert m == 2.0 and s == 1.0                # ddof = 0
    assert np.isnan(mean_std([np.nan])[0])


def test_bootstrap_and_iqm():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 1, 50)
    lo, hi = bootstrap_ci(x, rng, 500)
    assert lo < x.mean() < hi
    assert iqm([1, 2, 3, 4, 100, -100, 2.5, 3.5]) == pytest.approx(np.mean([2, 2.5, 3, 3.5]))
    point, lo, hi = stratified_bootstrap_iqm(rng.normal(size=(5, 20)), rng, 200)
    assert lo <= point <= hi


def test_aggregate_seeds_means_episodes_first():
    df = pd.DataFrame({"cell": ["a"] * 4, "seed": [0, 0, 1, 1], "m": [1.0, 3.0, 5.0, 5.0]})
    out = aggregate_seeds(df, ["cell"], ["m"], n_boot=50)
    assert out.loc[0, "m_mean"] == pytest.approx(3.5) and out.loc[0, "m_std"] == pytest.approx(1.5)
    assert out.loc[0, "n_seeds"] == 2


def test_cusum_hand_case():
    s = cusum(np.array([0.0, 2.0, 2.0, -5.0]), mu0=0.0, sd0=1.0, k_ref=0.5)
    assert np.allclose(s, [0.0, 1.5, 3.0, 0.0])


def test_cusum_calibration_and_delay():
    rng = np.random.default_rng(0)
    clean = [rng.normal(0, 1, 200) for _ in range(200)]
    det = calibrate(clean, alpha=0.05)
    fa = np.mean([det.first_alarm(s) >= 0 for s in clean])
    assert fa <= 0.05 + 1e-9
    shifted = np.concatenate([rng.normal(0, 1, 100), rng.normal(3, 1, 100)])
    delay, hit = detection_delay(det, shifted, onset=100)
    assert hit and delay < 30
    delay, hit = detection_delay(det, rng.normal(0, 1, 200) * 0, onset=100)
    assert not hit and delay == 100
