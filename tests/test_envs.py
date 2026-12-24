import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from tia.envs.base import INFO_KEYS, check_info_contract, switching_cost
from tia.envs.registry import ENV_SPECS, decision_grid, env_attr, estimate_obs_scale, make_env

FAST = {"T": 1.0}
SIM_ENVS = ["controlled_diffusion", "portfolio", "inventory_one_sided", "inventory_two_sided", "market_making"]


def test_switching_cost_eq1():
    """Eq. (1): kappa * ||u||_1 + K * 1{u != 0}; level vs impulse semantics."""
    to, sw, fee = switching_cost(np.array([0.2, 0.0]), np.array([0.5, -0.1]), kappa=0.002, K=0.0005)
    assert to == pytest.approx(0.4) and sw == 1.0 and fee == pytest.approx(0.002 * 0.4 + 0.0005)
    assert switching_cost(np.array([0.3]), np.array([0.3]), 1.0, 1.0) == (0.0, 0.0, 0.0)
    to, sw, fee = switching_cost(np.array([5.0]), np.array([2.0]), 0.0, 1.0, semantics="impulse")
    assert (to, sw, fee) == (2.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        switching_cost(np.zeros(1), np.ones(1), 1.0, 1.0, semantics="bogus")


def test_decision_grids_halve():
    for name, spec in ENV_SPECS.items():
        g = decision_grid(name)
        assert len(g) == 5 and g[0] == pytest.approx(spec.dt0)
        assert np.allclose(np.array(g[1:]) / np.array(g[:-1]), 0.5)


@pytest.mark.parametrize("name", SIM_ENVS)
def test_gymnasium_check_env(name):
    env = make_env(name, **FAST)
    check_env(env.unwrapped, skip_render_check=True)


@pytest.mark.parametrize("name", SIM_ENVS)
def test_info_contract_and_fee_accounting(name):
    """Every step reports the INFO_KEYS; the fee equals Eq. (1) on the executed actions."""
    env = make_env(name, **FAST)
    obs, info = env.reset(seed=0)
    kappa, K = env_attr(env, "kappa"), env_attr(env, "K")
    sem = env_attr(env, "action_semantics", "level")
    prev = np.asarray(info["executed_action"], dtype=float)
    rng = np.random.default_rng(0)
    done, n = False, 0
    while not done:
        a = env.action_space.sample() if n % 2 else np.asarray(env.action_space.low) * 0 + rng.uniform(0, 0.1)
        obs, r, term, trunc, info = env.step(np.asarray(a, dtype=env.action_space.dtype))
        check_info_contract(info)
        assert set(INFO_KEYS) <= set(info)
        new = np.asarray(info["executed_action"], dtype=float)
        if not info.get("halted", False):
            to, sw, fee = switching_cost(prev, new, kappa, K, sem)
            assert info["fee"] == pytest.approx(fee, abs=1e-12)
            assert r == pytest.approx(info["task_reward"] - info["fee"], abs=1e-12)
        prev = new
        done, n = term or trunc, n + 1
    assert n == env_attr(env, "n_steps")


@pytest.mark.parametrize("name", SIM_ENVS)
def test_seeded_reset_is_deterministic(name):
    def roll(seed):
        env = make_env(name, **FAST)
        env.reset(seed=seed)
        env.action_space.seed(seed)
        out = []
        for _ in range(10):
            obs, r, *_ = env.step(env.action_space.sample())
            out.append(np.concatenate([np.ravel(obs), [r]]))
        return np.array(out)

    assert np.array_equal(roll(3), roll(3))
    assert not np.array_equal(roll(3), roll(4))


def test_market_making_accounting_identity():
    """cash + inventory * mid - initial wealth reconciles with the trade log and fees at every step."""
    env = make_env("market_making", T=2.0, halt_on_exhaustion=False)
    env.reset(seed=11)
    rng = np.random.default_rng(0)
    for _ in range(env_attr(env, "n_steps")):
        env.step(rng.uniform(0.0, 1.0, size=env.action_space.shape).astype(env.action_space.dtype))
        assert abs(env.unwrapped.accounting_residual()) < 1e-9


def test_market_making_separate_rng_streams():
    """Order flow and mid price use separate generators: changing the quotes leaves the mid path unchanged."""
    def mids(action):
        env = make_env("market_making", T=1.0, halt_on_exhaustion=False)
        env.reset(seed=5)
        out = []
        for _ in range(20):
            env.step(np.full(env.action_space.shape, action, dtype=env.action_space.dtype))
            out.append(env.unwrapped.mid)
        return np.array(out)

    assert np.array_equal(mids(0.2), mids(0.9))


def test_dt_refinement_keeps_horizon():
    for name in ("portfolio", "controlled_diffusion"):
        coarse, fine = decision_grid(name)[0], decision_grid(name)[-1]
        e1, e2 = make_env(name, dt=coarse, T=2.0), make_env(name, dt=fine, T=2.0)
        assert env_attr(e1, "n_steps") * coarse == pytest.approx(env_attr(e2, "n_steps") * fine)


def test_obs_scale_positive():
    s = estimate_obs_scale(make_env("portfolio", T=1.0), n_episodes=2, seed=0)
    assert np.all(s > 0)


def test_external_market_simulator_adapter_is_a_stub():
    from tia.envs.market_making import ExternalMarketSimulatorAdapter

    with pytest.raises(NotImplementedError):
        ExternalMarketSimulatorAdapter()


def test_pendulum_switching_wrapper():
    env = make_env("pendulum", dt=0.05, T=1.0)
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=0)
    obs, r, term, trunc, info = env.step(np.array([0.5], dtype=np.float32))
    check_info_contract(info)


@pytest.mark.mujoco
def test_hopper_frame_skip_and_wrapper():
    from tia.envs.locomotion import hopper_frame_skip

    assert hopper_frame_skip(0.032) == 16 and hopper_frame_skip(0.004) == 2
    env = make_env("hopper", dt=0.016, T=0.5)
    obs, info = env.reset(seed=0)
    obs, r, term, trunc, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    check_info_contract(info)
    assert env_attr(env, "dt") == pytest.approx(0.016)
