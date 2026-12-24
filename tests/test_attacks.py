"""Attacks respect the threat model (budget, mask, onset), increase switching cost, run the
dual ascent of Eq. (3), and the adaptive attacker defeats the wrapper only beyond eps_cert."""

import numpy as np
import pytest

from tia.attacks import ATTACK_KINDS, AdaptiveTIA, NoAttack, TIAAlt, TIAFiniteDiff, build_attack, target_view
from tia.attacks.base import switching_surrogate_np
from tia.baselines.hysteresis import HysteresisController
from tia.baselines.scripted import LinearController
from tia.envs.registry import make_env
from tia.experiments.evaluation import evaluate_pairs, run_episode
from tia.methods.dead_zone import DeadZoneWrapper
from tia.threat_model import ThreatModel

TM = ThreatModel(eps=0.05, obs_scale=(1.0, 2.0), attackable=(True, False))


def linear2():
    return LinearController(np.array([[1.0, 0.0]]), low=-5.0, high=5.0)


class ConstCritic:
    def __call__(self, obs, action):
        return -float(np.sum(np.asarray(action) ** 2))


@pytest.mark.parametrize("kind", ["none", "tia_alt", "tia_fd", "tia_pgd", "tia_adaptive", "random", "outward"])
def test_every_attack_respects_budget_mask_and_onset(kind):
    tm = ThreatModel(eps=0.05, obs_scale=(1.0, 2.0), attackable=(True, False), attack_onset=3)
    ctrl = DeadZoneWrapper(linear2(), 1.0, 0.05, 0.1) if kind == "tia_adaptive" else linear2()
    att, impl = build_attack({"kind": kind}, tm, ctrl, kappa=0.01, K=0.001, seed=0)
    rng = np.random.default_rng(0)
    for k in range(40):
        obs = rng.normal(size=2)
        ctrl(obs)
        out = att(obs, np.array([0.1]), k)
        assert tm.is_admissible(obs, out)
        assert out[1] == obs[1]                       # unattackable coordinate untouched
        if k < 3:
            assert np.array_equal(out, obs)           # before onset
        assert np.max(np.abs(out - obs) / np.array([1.0, 2.0])) <= 0.05 + 1e-12


def test_threat_model_projection_and_extension():
    obs = np.array([1.0, 1.0])
    bad = obs + np.array([1.0, 1.0])
    p = TM.project(obs, bad)
    assert np.allclose(p, [1.05, 1.0]) and TM.is_admissible(obs, p) and not TM.is_admissible(obs, bad)
    ext = TM.extended(1)
    assert ext.mask(3).tolist() == [True, False, False]
    with pytest.raises(ValueError):
        ThreatModel(eps=-1.0)
    assert TM.stealth_budget(-200.0) is None
    assert ThreatModel(eps=0.05, stealth_fraction=0.01).stealth_budget(-200.0) == pytest.approx(2.0)


def test_tia_alt_alternates():
    att = TIAAlt(ThreatModel(eps=0.1), coord=0, seed=0)
    outs = [att(np.zeros(1), np.zeros(1), k)[0] for k in range(4)]
    assert np.allclose(np.abs(outs), 0.1) and outs[0] == -outs[1] == outs[2]


def test_switching_surrogate_matches_fee_away_from_zero():
    """kappa r + K (1 - exp(-r / rho)) -> kappa r + K for r >> rho."""
    v = switching_surrogate_np(np.array([1.0]), np.array([0.0]), 0.01, 0.5, 1e-3, "level", False)
    assert v == pytest.approx(0.01 + 0.5, rel=1e-6)
    assert switching_surrogate_np(np.array([0.2]), np.array([0.2]), 0.01, 0.5, 0.05, "level", False) == 0.0


def _cd_env():
    return make_env("controlled_diffusion", dt=2**-8, T=1.0)


def test_attacks_increase_turnover_of_lipschitz_policy():
    """Theorem 1 regime on a small instance: pi(x) = x, eps = 0.05 > sqrt(dt) / 4."""
    ctrl = LinearController(np.array([[1.0]]), low=-10.0, high=10.0)
    tm = ThreatModel(eps=0.05, obs_scale=(1.0,))
    clean = run_episode(_cd_env(), ctrl, seed=5, gamma=1.0).turnover
    for kind in ("tia_alt", "tia_fd"):
        att, _ = build_attack({"kind": kind}, tm, ctrl, kappa=1.0, K=0.0, seed=1)
        assert run_episode(_cd_env(), ctrl, seed=5, gamma=1.0, attack=att, tm=tm).turnover > 1.5 * clean


def test_dual_ascent_raises_lambda_when_budget_is_exceeded():
    tm = ThreatModel(eps=0.2, obs_scale=(1.0,), stealth_fraction=0.0)
    ctrl = LinearController(np.array([[1.0]]))
    att = TIAFiniteDiff(tm, target_view(ctrl), kappa=1.0, K=0.0, critic=ConstCritic(), steps=4, seed=0)
    att.set_stealth_budget(0.0, 10)
    lams = []
    for k in range(10):
        att(np.array([0.3]), np.array([0.3]), k)
        lams.append(att.lam)
    assert lams[-1] > 0 and all(b >= a for a, b in zip(lams, lams[1:]))
    att.reset(0)
    assert att.lam == 0.0
    att.set_stealth_budget(None, 10)
    att(np.array([0.3]), np.array([0.3]), 0)
    assert att.lam == 0.0                                  # unconstrained: no dual update


def test_adaptive_attacker_against_certified_wrapper():
    """Within eps_cert the wrapper's switches stay below M_d (Theorem 3); at 3 eps_cert the
    wrapper-aware attacker exceeds the certificate (RQ4 behaviour on a small instance)."""
    base = LinearController(np.array([[1.0]]), low=-10.0, high=10.0)

    def rows(eps_att):
        cdz = DeadZoneWrapper(base, 1.0, 0.05, 0.1)
        tm = ThreatModel(eps=eps_att, obs_scale=(1.0,), knows_defense=True)
        att = AdaptiveTIA(tm, target_view(cdz), horizon=2, search_steps=8, seed=0)
        return evaluate_pairs(_cd_env, cdz, att, tm, [1, 2, 3], gamma=1.0, certificate_d=cdz.certificate.d)

    within, beyond = rows(0.05), rows(0.15)
    assert all(r["cert_holds"] and r["switches_att"] <= r["cert_Md_att"] for r in within)
    assert np.mean([r["switches_att"] for r in beyond]) > np.mean([r["cert_Md_att"] for r in beyond])


def test_target_view_exposes_wrapper_internals():
    base = linear2()
    cdz = DeadZoneWrapper(base, 1.0, 0.05, 0.1)
    v = target_view(cdz)
    assert v.tau == cdz.tau and v.policy is base and v.held() is None
    hyst = HysteresisController(base, 0.3)
    assert target_view(hyst).tau == pytest.approx(0.3)


def test_return_attack_needs_critic_and_unknown_kind_fails():
    with pytest.raises(ValueError):
        build_attack({"kind": "return_attack"}, TM, linear2(), 0.0, 0.0)
    with pytest.raises(ValueError):
        build_attack({"kind": "nonsense"}, TM, linear2(), 0.0, 0.0)
    assert "tia_pgd" in ATTACK_KINDS
    assert isinstance(build_attack({"kind": "none"}, TM, linear2(), 0.0, 0.0)[0], NoAttack)


def test_tia_pgd_falls_back_without_torch_actor():
    att, impl = build_attack({"kind": "tia_pgd"}, TM, linear2(), 0.01, 0.001)
    assert impl == "TIAFiniteDiff"


@pytest.mark.rl
def test_tia_pgd_torch_increases_surrogate():
    import torch

    from tia.attacks import TIAPGD
    from tia.attacks.base import TargetView

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))

    def actor(x):
        return net(x)

    def pol(o):
        with torch.no_grad():
            return net(torch.as_tensor(o, dtype=torch.float32)).numpy().astype(float)

    view = TargetView(pol, actor)
    tm = ThreatModel(eps=0.2, obs_scale=(1.0, 1.0))
    att = TIAPGD(tm, view, kappa=1.0, K=0.0, steps=10, seed=0)
    rng = np.random.default_rng(0)
    gains = []
    for k in range(20):
        obs = rng.normal(size=2)
        held = pol(obs)
        out = att(obs, held, k)
        assert tm.is_admissible(obs, out)
        gains.append(np.abs(pol(out) - held).sum())
    assert np.mean(gains) > 0
