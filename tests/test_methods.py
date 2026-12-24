"""Core methods: CDZ (Algorithm 1), Lipschitz bounds and IBP, IA-PPO gating, band policies,
hysteresis, oscillation count (Definition 1)."""

import numpy as np
import pytest

from tia.baselines.scripted import LinearController
from tia.methods.band_policy import ResetBandController, SSController, reset_band_interventions
from tia.methods.dead_zone import DeadZoneWrapper, action_distance, dead_zone_path
from tia.methods.iappo import GatedActionEnv, GatedController, split_gated_action
from tia.methods.lipschitz import (
    MLPSpec,
    empirical_local_slope,
    ibp_local_change_bound,
    ibp_output_box,
    mlp_lipschitz_bound,
    project_rows_linf,
)
from tia.theory.bounds import thmC_d, thmC_threshold
from tia.theory.oscillation import (
    brute_force_oscillation_count,
    greedy_lower_bound,
    greedy_upper_bound,
    oscillation_count,
)


def random_mlp(rng, dims=(3, 16, 16, 2), scale=None):
    W = [rng.normal(0, 0.5, (dims[i + 1], dims[i])) for i in range(len(dims) - 1)]
    b = [rng.normal(0, 0.1, dims[i + 1]) for i in range(len(dims) - 1)]
    return MLPSpec(W, b, "tanh", input_scale=scale)


# ---------------------------------------------------------------- Algorithm 1
def test_algorithm1_threshold_and_certificate():
    pi = LinearController(np.array([[1.0]]))
    w = DeadZoneWrapper(pi, L_hat=1.0, eps=0.05, margin=0.1)
    assert w.tau == pytest.approx(thmC_threshold(1.0, 0.05, 0.1)) == pytest.approx(0.2)
    assert w.certificate.certified and w.certificate.d == pytest.approx(0.1) == pytest.approx(thmC_d(0.2, 1.0, 0.05))


def test_algorithm1_hold_and_switch():
    pi = LinearController(np.array([[1.0]]))
    w = DeadZoneWrapper(pi, L_hat=1.0, eps=0.0, margin=0.5)        # tau = 0.5
    seq = [0.0, 0.3, -0.4, 0.6, 0.7, 0.0, 0.05]
    out = [float(w(np.array([x]))[0]) for x in seq]
    assert out == [0.0, 0.0, 0.0, 0.6, 0.6, 0.0, 0.0]
    assert w.n_switches == 2
    w.reset()
    assert w.held is None and w.n_switches == 0


def test_dead_zone_path_matches_wrapper():
    rng = np.random.default_rng(0)
    raw = np.cumsum(rng.normal(0, 0.1, (5, 200)), axis=1)
    held, sw = dead_zone_path(raw, 0.25)
    for p in range(5):
        pi = LinearController(np.array([[1.0]]))
        w = DeadZoneWrapper(pi, L_hat=1.0, eps=0.0, margin=0.25)
        out = np.array([w(np.array([x]))[0] for x in raw[p]])
        assert np.allclose(out, held[p]) and w.n_switches == sw[p]


def test_wrapper_uncertified_cases():
    pi = LinearController(np.array([[1.0]]))
    assert not DeadZoneWrapper(pi, 1.0, 0.05, 0.1, L_source="empirical_slope").certificate.certified
    assert not DeadZoneWrapper(pi, 1.0, 0.05, 0.1, stateless=False).certificate.certified
    assert not DeadZoneWrapper(pi, 1.0, 0.05, 0.1, semantics="impulse").certificate.certified
    assert not DeadZoneWrapper(pi, 1.0, 0.05, 0.1, tau=0.1).certificate.certified   # tau = 2 L eps
    with pytest.raises(ValueError):
        DeadZoneWrapper(pi, 0.0, 0.05, 0.1)


def test_wrapper_impulse_mode_places_large_orders_only():
    pi = LinearController(np.array([[1.0]]))
    w = DeadZoneWrapper(pi, 1.0, 0.0, 0.5, semantics="impulse")
    assert w(np.array([0.3]))[0] == 0.0 and w(np.array([0.8]))[0] == pytest.approx(0.8)


def test_theorem3_pathwise_on_linear_policy():
    """SW_N(CDZ) <= M_d(x) on every path, under a worst-case alternating attack."""
    rng = np.random.default_rng(4)
    L, eps, mu = 1.0, 0.05, 0.1
    for _ in range(20):
        x = np.cumsum(rng.normal(0, 0.05, 400))
        att = x + eps * (-1.0) ** np.arange(400)
        held, sw = dead_zone_path((L * att)[None, :], thmC_threshold(L, eps, mu))
        assert sw[0] <= oscillation_count(x, mu)


def test_action_distance_norms():
    a, b = np.array([1.0, -2.0]), np.zeros(2)
    assert action_distance(a, b, 1) == 3.0 and action_distance(a, b, "inf") == 2.0
    assert action_distance(a, b, 2) == pytest.approx(np.sqrt(5))


# ---------------------------------------------------------------- Lipschitz bounds
def test_lipschitz_bound_is_sound_on_samples():
    rng = np.random.default_rng(1)
    spec = random_mlp(rng, scale=np.array([1.0, 2.0, 0.5]))
    scale = np.array([0.5, 1.0, 2.0])
    L = mlp_lipschitz_bound(spec, scale, action_norm=1)
    for _ in range(500):
        x = rng.normal(0, 2, 3)
        d = rng.uniform(-1, 1, 3) * scale * 0.05
        assert np.abs(spec(x + d) - spec(x)).sum() <= L * 0.05 + 1e-12


def test_lipschitz_bound_linear_exact():
    spec = MLPSpec([np.array([[2.0, -1.0]])], [np.zeros(1)], "tanh")
    assert mlp_lipschitz_bound(spec) == pytest.approx(3.0)


def test_ibp_contains_samples_and_bounds_change():
    rng = np.random.default_rng(2)
    spec = random_mlp(rng)
    x, r = rng.normal(size=3), np.full(3, 0.1)
    lo, hi = ibp_output_box(spec, x - r, x + r)
    for _ in range(300):
        y = spec(x + rng.uniform(-1, 1, 3) * r)
        assert np.all(y >= lo - 1e-12) and np.all(y <= hi + 1e-12)
    assert ibp_local_change_bound(spec, x, r) <= mlp_lipschitz_bound(spec) * 0.1 * 2 + 1e-9


def test_empirical_slope_is_below_sound_bound():
    rng = np.random.default_rng(3)
    spec = random_mlp(rng)
    est = empirical_local_slope(spec, rng.normal(size=(20, 3)), np.ones(3), 0.05, rng)
    assert 0 < est <= mlp_lipschitz_bound(spec, np.ones(3)) + 1e-9


def test_project_rows_linf():
    W = np.array([[3.0, -1.0], [0.1, 0.2]])
    P = project_rows_linf(W, 2.0)
    assert np.abs(P).sum(axis=1).max() <= 2.0 + 1e-12
    assert np.allclose(P[1], W[1])


# ---------------------------------------------------------------- IA-PPO
def test_split_gated_action():
    g, t = split_gated_action(np.array([0.3, 1.0, -2.0]))
    assert g == 0.3 and np.allclose(t, [1.0, -2.0])


def test_gated_controller_hold_and_shift():
    outs = iter([np.array([1.0, 0.5]), np.array([-1.0, 0.9]), np.array([0.2, -0.3])])
    c = GatedController(lambda o: next(outs), act_dim=1, observe_held=True)
    assert c(np.zeros(1))[0] == 0.5      # gate > 0: shift
    assert c(np.zeros(1))[0] == 0.5      # gate < 0: hold
    assert c(np.zeros(1))[0] == -0.3
    assert c.full_obs(np.zeros(1)).shape == (2,)          # held action appended


def test_gated_action_env_holds_and_observes_held():
    from tia.envs.registry import make_env

    env = GatedActionEnv(make_env("portfolio", T=1.0), observe_held=True)
    obs, info = env.reset(seed=0)
    assert env.action_space.shape == (2,) and obs.shape[0] == env.unwrapped.observation_space.shape[0] + 1
    obs, r, *_ , info = env.step(np.array([1.0, 0.5], dtype=np.float32))
    a1 = info["executed_action"].copy()
    obs, r, *_ , info = env.step(np.array([-1.0, -0.5], dtype=np.float32))
    assert np.allclose(info["executed_action"], a1) and info["fee"] == 0.0
    assert obs[-1] == pytest.approx(a1[0])


# ---------------------------------------------------------------- bands
def test_reset_band_and_ss_policies():
    band = ResetBandController(0.5)
    assert band(np.array([0.4]))[0] == 0.0 and band(np.array([0.6]))[0] == pytest.approx(-0.6)
    ss = SSController(1.0, 3.0)
    assert ss(np.array([0.5]))[0] == pytest.approx(2.5) and ss(np.array([1.5]))[0] == 0.0
    with pytest.raises(ValueError):
        SSController(2.0, 1.0)


def test_band_phase_transition_small_instance():
    """Theorem 2 on a small instance (dt = 1e-3, 2000 steps): below 2 eps = w the outward push
    adds few interventions; above it, ping-pong on most steps."""
    rng = np.random.default_rng(0)
    below = reset_band_interventions(rng, 2.0, 0.001, 0.5, 0.1, 1.0, 50).mean()
    above = reset_band_interventions(rng, 2.0, 0.001, 0.5, 0.3, 1.0, 50).mean()
    assert above > 0.9 * 2000 and below < 0.05 * 2000


# ---------------------------------------------------------------- Definition 1
@pytest.mark.parametrize("seed", range(6))
def test_oscillation_count_dp_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 1, 12))
    for d in (0.5, 1.0, 2.0):
        exact = oscillation_count(x, d)
        assert exact == brute_force_oscillation_count(x, d)
        assert greedy_lower_bound(x, d) <= exact <= greedy_upper_bound(x, d)


def test_oscillation_count_simple_cases():
    assert oscillation_count(np.array([0.0, 1.0, 0.0, 1.0]), 0.9) == 3
    assert oscillation_count(np.array([0.0, 0.5, 0.0]), 0.9) == 0
    # Definition 1 counts moves larger than d, not alternations: a monotone ramp of range 10
    # sampled every 10/49 has 9 disjoint moves larger than 1
    assert oscillation_count(np.linspace(0, 10, 50), 1.0) == 9
