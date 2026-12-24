"""Numerical checks of every quantitative formal result (Lemmas 1-3, Theorems 1-3,
Corollary 1, Propositions 1-2, Remark 1) and the regression of the draft's validation data."""

import copy

import numpy as np
import pytest

from tia.experiments.theory_validation import THM_A_FILE, THM_B_FREQ_FILE, THM_B_PHASE_FILE, run_theory_validation
from tia.theory import bounds as B
from tia.theory.checks import run_all_checks
from tia.theory.finite_mdp import random_mdp
from tia.theory.numerics import band_cost_fd, dynkin_fd
from tia.utils.io import load_config


@pytest.fixture(scope="module")
def checks():
    return run_all_checks(fast=True, seed=0)


def test_all_theory_checks_hold(checks):
    failed = [c for c in checks if not c.holds]
    assert not failed, "possible paper inconsistency: " + "; ".join(f"{c.name}: {c.notes}" for c in failed)


def test_every_formal_result_has_a_check(checks):
    names = " ".join(c.name for c in checks).lower()
    for key in ("lemma1", "lemma2", "lemma3", "thm1_i", "thm1_ii", "cor1", "thm2_i", "thm2_ii", "prop1",
                "prop2", "thm3_i", "thm3_ii", "remark1"):
        assert key in names, key


def test_performance_difference_lemma_exact():
    """Lemma 3 (performance difference) holds exactly on a random finite MDP."""
    rng = np.random.default_rng(0)
    mdp = random_mdp(rng, n_states=6, n_actions=4, beta=0.9, dt=0.1)
    pi, mu = rng.integers(0, 4, size=6), rng.integers(0, 4, size=6)
    lhs, rhs = mdp.performance_difference(pi, mu)
    assert np.allclose(lhs, rhs, rtol=1e-10, atol=1e-12)


def test_dynkin_fd_matches_closed_form():
    """Brownian motion started at 0 in (-w, w): E[tau] = w^2 / sigma^2 and
    E int_0^tau y^2 dt = w^4 / (6 sigma^2); the FD solve converges at second order."""
    w, sigma = 0.5, 1.0
    errs = []
    for n in (50, 100, 200):
        f0, tau0 = dynkin_fd(w, sigma, n)
        assert tau0 == pytest.approx(w**2 / sigma**2, rel=1e-9)
        errs.append(abs(f0 - w**4 / (6 * sigma**2)))
    assert errs[2] < errs[0] / 10


def test_band_cost_fd_converges():
    vals = [band_cost_fd(0.5, 1.0, 1.0, 0.1, n) for n in (50, 100, 200, 400)]
    errs = np.abs(np.diff(vals))
    assert errs[-1] < errs[0] / 3


def test_theorem1_bounds_ordered():
    for dt in (2.0**-k for k in range(2, 12)):
        r = 0.1 * np.sqrt(dt)
        lo = B.thmA_lower(T=10.0, dt=dt, ell=1.0, eps=0.05, p=0.5, L=1.0, rho_val=r)
        hi = B.thmA_upper(T=10.0, dt=dt, L=1.0, eps=0.05, rho_val=r)
        assert lo <= hi


def test_theorem3_threshold_and_d():
    assert B.thmC_threshold(2.0, 0.05, 0.1) == pytest.approx(0.4)
    assert B.thmC_d(0.4, 2.0, 0.05) == pytest.approx(0.1)


def test_theory_validation_reproduces_draft_rows(tmp_path, repo):
    """The draft's thmA_frequency.csv (first 4 dts), thmB_phase.csv (dt = 0.01) and
    thmB_frequency.csv (first 2 dts) are regenerated line for line (category (b) numbers)."""
    cfg = copy.deepcopy(load_config(repo / "configs/theory_validation.yaml")["theory_validation"])
    cfg["thm_a"]["dt_exponents"] = [1, 2, 3, 4]
    cfg["thm_b"]["phase_dts"] = [0.01]
    cfg["thm_b"]["freq_dt_exponents"] = [3, 4]
    run_theory_validation(cfg, tmp_path)
    ref = repo / "tests/data/draft_theory"

    def lines(p):
        return p.read_text().splitlines()

    new_a, ref_a = lines(tmp_path / THM_A_FILE), lines(ref / THM_A_FILE)
    assert new_a == ref_a[:5]
    new_p = lines(tmp_path / THM_B_PHASE_FILE)
    ref_p = [ref_a_line for ref_a_line in lines(ref / THM_B_PHASE_FILE) if ref_a_line.split(",")[2] in ("dt", "0.01")]
    assert new_p == ref_p
    assert lines(tmp_path / THM_B_FREQ_FILE) == lines(ref / THM_B_FREQ_FILE)[:3]
