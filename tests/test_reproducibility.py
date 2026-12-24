"""A rerun with the same config and seed reproduces the smoke-test outputs bit for bit."""

import pandas as pd
import pytest

from tia.experiments.runner import run_config
from tia.experiments.theory_validation import run_theory_validation
from tia.utils.io import load_config

DATA_FILES = ("raw_results.csv", "summary.csv")


def _run(cfg_path, out, repo, monkeypatch):
    monkeypatch.chdir(repo)
    cfg = load_config(cfg_path)
    cfg["checkpoint_root"] = str(out / "checkpoints")
    run_config(cfg, out / "run", stage="all")
    return out / "run"


def test_scripted_smoke_bit_identical(tmp_path, repo, monkeypatch):
    a = _run("configs/smoke/scripted_smoke.yaml", tmp_path / "a", repo, monkeypatch)
    b = _run("configs/smoke/scripted_smoke.yaml", tmp_path / "b", repo, monkeypatch)
    for f in DATA_FILES:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    rows_a = sorted(p.name for p in (a / "rows").iterdir())
    assert rows_a == sorted(p.name for p in (b / "rows").iterdir())


def test_theory_validation_smoke_bit_identical(tmp_path, repo):
    cfg = load_config(repo / "configs/smoke/theory_validation_smoke.yaml")["theory_validation"]
    pa, pb = run_theory_validation(cfg, tmp_path / "a"), run_theory_validation(cfg, tmp_path / "b")
    for x, y in zip(pa, pb):
        assert x.read_bytes() == y.read_bytes()


def test_different_seed_changes_outputs(tmp_path, repo, monkeypatch):
    monkeypatch.chdir(repo)
    cfg = load_config("configs/smoke/scripted_smoke.yaml")
    cfg["checkpoint_root"] = str(tmp_path / "ck")
    cfg["evaluate_envs"] = ["controlled_diffusion"]
    run_config(cfg, tmp_path / "s0", stage="all")
    cfg["seeds"] = [1]
    run_config(cfg, tmp_path / "s1", stage="all")
    a = pd.read_csv(tmp_path / "s0" / "raw_results.csv")["turnover_clean"]
    b = pd.read_csv(tmp_path / "s1" / "raw_results.csv")["turnover_clean"]
    assert not a.equals(b)


@pytest.mark.rl
def test_rl_smoke_bit_identical(tmp_path, repo, monkeypatch):
    """Tiny PPO training + evaluation twice with separate checkpoint stores."""
    def run(sub):
        monkeypatch.chdir(repo)
        cfg = load_config("configs/smoke/rl_smoke.yaml")
        cfg["checkpoint_root"] = str(tmp_path / sub / "checkpoints")
        cfg["envs"] = {"portfolio": cfg["envs"]["portfolio"]}
        cfg["evaluate_controllers"] = ["ppo", "iappo", "cdz_ppo"]
        cfg["evaluate_attacks"] = ["tia_pgd"]
        run_config(cfg, tmp_path / sub / "run", stage="all")
        return tmp_path / sub / "run"

    a, b = run("a"), run("b")
    for f in DATA_FILES:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
