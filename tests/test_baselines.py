"""Directly implemented baselines, dummies (tests only) and external-adapter stubs."""

import json

import numpy as np
import pytest

from tia.baselines.base import FunctionController
from tia.baselines.dummy import RandomController, ZeroController
from tia.baselines.external_wrappers import (
    REQUIRED_META,
    HyRLReferenceAdapter,
    LipschitzNetworkReferenceAdapter,
    SAPPOReferenceAdapter,
)
from tia.baselines.hysteresis import HysteresisController, calibrate_band
from tia.baselines.scripted import AvellanedaStoikovController, LinearController
from tia.envs.registry import make_env


def test_linear_controller_and_lipschitz():
    c = LinearController(np.array([[2.0, -1.0]]), bias=np.array([0.5]), low=-1.0, high=1.0)
    assert c(np.array([0.1, 0.0]))[0] == pytest.approx(0.7)
    assert c(np.array([5.0, 0.0]))[0] == 1.0
    assert c.lipschitz(np.array([1.0, 2.0])) == pytest.approx(2.0 + 2.0)
    assert np.allclose(c.mlp_spec()(np.array([0.1, 0.0])), c(np.array([0.1, 0.0])))


def test_hysteresis_holds_within_band():
    h = HysteresisController(lambda o: np.asarray(o, dtype=float), band=0.3)
    outs = [float(h(np.array([x]))[0]) for x in (0.0, 0.2, 0.35, 0.4, 0.0)]
    assert outs == [0.0, 0.0, 0.35, 0.35, 0.0]
    with pytest.raises(ValueError):
        HysteresisController(lambda o: o, band=-1.0)


def test_hysteresis_calibration_positive():
    band = calibrate_band(lambda o: np.array([0.5 * o[0]]), lambda: make_env("portfolio", T=1.0),
                          k_noise=2.0, episodes=2, seed=0)
    assert band > 0


def test_avellaneda_stoikov_controller_outputs_valid_quotes():
    env = make_env("market_making", T=1.0)
    obs, _ = env.reset(seed=0)
    c = AvellanedaStoikovController()
    a = c(obs)
    assert env.action_space.contains(np.asarray(a, dtype=env.action_space.dtype))


def test_dummies_are_labelled_and_deterministic():
    z = ZeroController(2)
    assert np.all(z(np.zeros(3)) == 0) and "dummy" in z.name
    r1, r2 = RandomController(-np.ones(2), np.ones(2), seed=0), RandomController(-np.ones(2), np.ones(2), seed=0)
    assert np.array_equal(r1(np.zeros(3)), r2(np.zeros(3)))
    f = FunctionController(lambda o: o * 2, name="f")
    assert f(np.ones(1))[0] == 2.0


@pytest.mark.parametrize("cls", [SAPPOReferenceAdapter, LipschitzNetworkReferenceAdapter, HyRLReferenceAdapter])
def test_external_adapters_fail_clearly_without_files(cls, tmp_path):
    with pytest.raises(FileNotFoundError, match="TODO"):
        cls(None)
    with pytest.raises(FileNotFoundError):
        cls(tmp_path)


@pytest.mark.rl
def test_reference_adapter_loads_a_dummy_export(tmp_path):
    """Schema check with a dummy TorchScript export (not a real reference policy)."""
    import torch

    net = torch.jit.script(torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Tanh()))
    net.save(str(tmp_path / "policy.pt"))
    meta = {k: None for k in REQUIRED_META}
    meta.update({"obs_dim": 2, "act_dim": 1, "obs_scale": [1.0, 1.0], "reference": "dummy", "env": "portfolio",
                 "dt": 0.0625})
    (tmp_path / "policy.json").write_text(json.dumps(meta))
    ad = SAPPOReferenceAdapter(tmp_path)
    out = ad(np.zeros(2))
    assert out.shape == (1,) and abs(out[0]) <= 1.0
