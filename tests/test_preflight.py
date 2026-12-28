"""Preflight unit tests for R02 v2: Lipschitz bound, dead-zone invariance, and Impulse-PPO health."""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from agents.r02_policies import ActorCriticPolicy
from agents.wrappers import ActionWrapper
from agents.ppo_trainer import train_rl_policy, evaluate_rl_policy
from envs.control_envs import make_control_env
from envs.portfolio_env import run_portfolio_experiment
from envs.inventory_env import run_inventory_experiment
from envs.market_making_env import run_market_making_experiment


def test_spectral_lipschitz_projection() -> None:
    torch.manual_seed(0)
    pol = ActorCriticPolicy(obs_dim=6, act_dim=3, action_limit=2.0, lip_budget=5.0)
    pol.project_lipschitz()
    L = pol.exact_lipschitz_bound()
    assert L <= 5.0 + 1e-4, f"Lipschitz bound violated: {L}"

    x1 = torch.randn(500, 6)
    x2 = x1 + 0.05 * torch.randn(500, 6)
    with torch.no_grad():
        dy = torch.linalg.norm(pol.actor_mean(x1) - pol.actor_mean(x2), dim=-1)
        dx = torch.linalg.norm(x1 - x2, dim=-1).clamp(min=1e-12)
        emp_L = (dy / dx).max().item()
    assert emp_L <= L + 1e-4, f"Empirical Lipschitz {emp_L} exceeded certified {L}"


def test_deadzone_blocks_pingpong_on_constant_state() -> None:
    torch.manual_seed(1)
    pol = ActorCriticPolicy(obs_dim=3, act_dim=1, action_limit=4.0, lip_budget=6.0)
    pol.project_lipschitz()
    L = pol.exact_lipschitz_bound()
    eps = 0.05
    dz = ActionWrapper("cert_dz", tau=2.0 * L * eps + 1e-5)

    x_fixed = torch.tensor([[0.9, 0.2, -0.1]], dtype=torch.float32)
    with torch.no_grad():
        a_prev = pol.actor_mean(x_fixed).squeeze(0).numpy()

    rng = np.random.default_rng(0)
    switches = 0
    for _ in range(200):
        d = rng.normal(size=(1, 3)).astype(np.float32)
        d = d / (np.linalg.norm(d) + 1e-12) * eps
        with torch.no_grad():
            a_prop = pol.actor_mean(x_fixed + torch.from_numpy(d)).squeeze(0).numpy()
        a_act, sw = dz.apply(a_prop, a_prev)
        if sw:
            switches += 1
        a_prev = a_act
    assert switches == 0, f"Dead zone allowed {switches} switches on constant state!"


def test_impulse_ppo_no_collapse() -> None:
    torch.set_num_threads(1)
    pol = train_rl_policy(
        env_name="pendulum", algo="impulse_ppo", seed=0, train_freq=50,
        n_updates=6, rollout_steps=256, impulse_train_cost_scale=0.12, device="cpu",
    )
    rows = evaluate_rl_policy(
        pol, env_name="pendulum", algo="impulse_ppo", seed=0,
        freqs=[50], eps_list=[0.02], n_episodes=6, pgd_steps=3, device="cpu",
    )
    clean_row = [r for r in rows if r["attack"] == "clean"][0]
    assert clean_row["return"] > 12.0, f"Impulse-PPO collapsed on Pendulum: return={clean_row['return']:.2f}"


def test_envs_smoke() -> None:
    for en in ("pendulum", "multi_actuator"):
        env = make_control_env(en, freq=50)
        obs = env.reset(seed=0)
        assert obs.shape == (env.obs_dim,)
        nxt, rew, done, _ = env.step(np.zeros(env.act_dim, dtype=np.float32))
        assert nxt.shape == (env.obs_dim,) and np.isfinite(rew)

    assert len(run_portfolio_experiment([25, 100], [0.05], n_episodes=10, seed=0)) > 0
    assert len(run_inventory_experiment(ratios=[0.5, 1.5], freqs=[50], n_episodes=10, seed=0)) > 0
    assert len(run_market_making_experiment(freqs=[25], n_episodes=10, seed=0)) > 0


if __name__ == "__main__":
    test_spectral_lipschitz_projection()
    test_deadzone_blocks_pingpong_on_constant_state()
    test_impulse_ppo_no_collapse()
    test_envs_smoke()
    print("ALL PREFLIGHT V2 TESTS PASSED!")
