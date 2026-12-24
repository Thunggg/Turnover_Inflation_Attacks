"""RL agents (torch + Stable-Baselines3): every trainable variant trains on a tiny budget,
Lipschitz projection holds, SB3 policies export to a sound MLPSpec, FQE critic fits."""

import numpy as np
import pytest

pytestmark = pytest.mark.rl

KINDS = {"ppo": {}, "iappo": {}, "sa_ppo": {"alpha1": 1.0}, "lipschitz_ppo": {"L_target": 1.0},
         "iappo_adv": {"alpha1": 0.5, "alpha2": 1.0}, "ppo_adv": {"alpha2": 1.0}}


def _train(kind, params):
    from tia.agents.sb3_ppo import PPOConfig, VariantConfig, train_variant
    from tia.envs.registry import make_env
    from tia.threat_model import ThreatModel

    env = make_env("portfolio", T=1.0)
    tm = ThreatModel(eps=0.05, obs_scale=(0.1, 0.3), attackable=(True, False))
    cfg = PPOConfig(n_steps=64, batch_size=32, n_epochs=1, net_arch=(16, 16))
    return train_variant(env, VariantConfig.from_spec(kind, params), cfg, np.array([0.1, 0.3]), tm, 128, 0.99, 0)


@pytest.mark.parametrize("kind", list(KINDS))
def test_every_variant_trains(kind):
    model, meta = _train(kind, KINDS[kind])
    assert meta["kind"] == kind and meta["num_timesteps"] >= 128
    assert meta["gated"] == (kind in ("iappo", "iappo_adv"))
    assert meta["reimplementation"] == (kind in ("sa_ppo", "lipschitz_ppo"))


def test_lipschitz_projection_and_sound_export():
    from tia.agents.policies import SB3MeanController, mlp_spec_from_sb3
    from tia.methods.lipschitz import mlp_lipschitz_bound

    model, meta = _train("lipschitz_ppo", {"L_target": 1.0})
    scale = np.array(meta["input_scale"])
    spec = mlp_spec_from_sb3(model, scale, np.array([-1.0]), np.array([1.0]))
    assert mlp_lipschitz_bound(spec, scale, action_norm="inf") <= 1.0 + 1e-5
    ctrl = SB3MeanController(model, scale, np.array([-1.0]), np.array([1.0]))
    x = np.array([0.05, 0.1])
    assert np.allclose(ctrl(x), spec(x), atol=1e-5)


def test_ppo_config_from_dict_and_variant_validation():
    from tia.agents.sb3_ppo import PPOConfig, VariantConfig

    assert PPOConfig.from_dict({"net_arch": [8, 8]}).net_arch == (8, 8)
    with pytest.raises(ValueError):
        VariantConfig.from_spec("lipschitz_ppo", {})
    assert VariantConfig.from_spec("sa_ppo", {}).alpha1 == 1.0


def test_fqe_critic_fits_a_scripted_policy():
    from tia.agents.q_critic import fit_q_critic
    from tia.envs.registry import make_env

    critic, info = fit_q_critic(lambda: make_env("portfolio", T=1.0), lambda o: np.array([0.5 * o[0]]),
                                np.array([0.1, 0.3]), 0.99, n_episodes=2, iterations=3, epochs_per_iteration=2)
    v = critic.numpy(np.array([0.0, 0.0]), np.array([0.1]))
    assert np.isfinite(v) and all(np.isfinite(x) for x in info.values())


def test_rl_runner_smoke(tmp_path, repo, monkeypatch):
    """Training, critic and every RL controller/attack path of configs/smoke/rl_smoke.yaml."""
    import pandas as pd

    from tia.experiments.runner import run_config
    from tia.utils.io import load_config

    monkeypatch.chdir(repo)
    cfg = load_config("configs/smoke/rl_smoke.yaml")
    cfg["checkpoint_root"] = str(tmp_path / "ck")
    run_config(cfg, tmp_path / "run", stage="all", workers=1)
    s = pd.read_csv(tmp_path / "run" / "summary.csv")
    assert set(s["attack"]) == {"tia_pgd", "tia_adaptive", "return_attack"}
    assert (s[s["controller"] == "cdz_iappo_adv"]["certified"] == False).all()  # noqa: E712  (audit P1)
