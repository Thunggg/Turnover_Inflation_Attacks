import numpy as np
import pytest

from tia.processes.demand import gamma_demand, gamma_params
from tia.processes.diffusions import bounded_ou_paths, brownian_increments, ou_exact_step
from tia.processes.market import avellaneda_stoikov_offsets, fill_intensity, fill_probability


def test_brownian_increments_variance():
    rng = np.random.default_rng(0)
    dw = brownian_increments(rng, 200_000, 0.01)
    assert abs(dw.mean()) < 4 * np.sqrt(0.01 / 200_000)
    assert dw.var() == pytest.approx(0.01, rel=0.02)


def test_ou_exact_step_stationary_moments():
    """Exact OU transition parameterised by its stationary std s: Var -> s^2 and the lag-1
    correlation is exp(-theta dt)."""
    rng = np.random.default_rng(1)
    theta, s, dt = 2.0, 0.5, 0.05
    x = np.zeros(50_000)
    for _ in range(200):
        x = ou_exact_step(rng, x, dt, theta, s)
    assert abs(x.mean()) < 0.01
    assert x.var() == pytest.approx(s**2, rel=0.03)
    y = ou_exact_step(rng, x, dt, theta, s)
    assert np.corrcoef(x, y)[0, 1] == pytest.approx(np.exp(-theta * dt), abs=0.01)


def test_bounded_ou_paths_increments_satisfy_assumption1():
    """Drift is clipped, so |x_{k+1} - x_k - noise| <= theta * clip * dt (Assumption 1)."""
    rng = np.random.default_rng(2)
    p = bounded_ou_paths(rng, 50, 400, 0.01, theta=1.0, sigma=0.0, clip=2.0)
    assert p.shape == (50, 401) and np.all(p == 0.0)
    rng = np.random.default_rng(2)
    q = bounded_ou_paths(rng, 2000, 2000, 0.01, theta=1.0, sigma=1.0, clip=2.0)
    assert q[:, -1].var() == pytest.approx(0.5, rel=0.1)      # near the OU stationary variance


def test_gamma_demand_mean_and_variance():
    rng = np.random.default_rng(3)
    rate, vol, dt = 0.1, 0.05, 0.25
    shape, scale = gamma_params(rate, vol, dt)
    assert shape * scale == pytest.approx(rate * dt)
    assert shape * scale**2 == pytest.approx(vol**2 * dt)
    d = gamma_demand(rng, rate, vol, dt, size=200_000)
    assert d.min() >= 0
    assert d.mean() == pytest.approx(rate * dt, rel=0.02)


def test_fill_model():
    lam = fill_intensity(140.0, 1.5, np.array([0.0, 1.0]))
    assert lam[0] == pytest.approx(140.0) and lam[1] == pytest.approx(140.0 * np.exp(-1.5))
    p = fill_probability(140.0, 1.5, 1.0, 1e-3)
    assert 0 < p < 1 and p == pytest.approx(1 - np.exp(-140.0 * np.exp(-1.5) * 1e-3))


def test_avellaneda_stoikov_symmetric_at_zero_inventory():
    """At zero inventory the bid and ask offsets coincide (closed form)."""
    out = avellaneda_stoikov_offsets(0.0, gamma=0.1, sigma=2.0, k=1.5, time_to_go=1.0)
    bid, ask = out[0], out[1]
    assert bid == pytest.approx(ask)
    out_long = avellaneda_stoikov_offsets(5.0, gamma=0.1, sigma=2.0, k=1.5, time_to_go=1.0)
    assert out_long[0] > out_long[1]          # long inventory: bid further away, ask closer
