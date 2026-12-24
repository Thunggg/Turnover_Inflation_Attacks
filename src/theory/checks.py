"""Numerical checks of every quantitative formal result of the draft.

Each check simulates the setting of the statement on small instances and compares the
empirical quantity with the closed form in ``tia.theory.bounds``. Pathwise statements are
asserted on every path with no tolerance; expectation statements are asserted one-sided
within ``z`` Monte Carlo standard errors (``mean - z * se <= bound``). A failing check is
reported as a possible inconsistency of the paper, never loosened.

``run_all_checks(fast=True)`` is used by the test-suite; ``fast=False`` (more paths) by
``tia verify-theory``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from ..methods.band_policy import simulate_reset_band
from ..methods.dead_zone import dead_zone_path
from ..methods.lipschitz import MLPSpec, mlp_lipschitz_bound
from ..processes.demand import gamma_demand
from ..processes.diffusions import bounded_ou_paths
from . import bounds as B
from .finite_mdp import random_mdp
from .numerics import band_cost_monte_carlo, dynkin_fd
from .oscillation import oscillation_count

Z = 3.0


@dataclass
class CheckResult:
    name: str
    statement: str
    quantity: str
    empirical: float
    bound: float
    holds: bool
    kind: str  # "pathwise", "expectation", "exact", "convergence"
    tolerance: str
    n: int
    notes: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _se(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def _upper(name, statement, quantity, samples, bound, n, notes="") -> CheckResult:
    m, se = float(np.mean(samples)), _se(samples)
    return CheckResult(
        name,
        statement,
        quantity,
        m,
        float(bound),
        bool(m - Z * se <= bound),
        "expectation",
        f"mean - {Z:g} SE <= bound (SE = {se:.3g})",
        n,
        notes,
    )


def _lower(name, statement, quantity, samples, bound, n, notes="") -> CheckResult:
    m, se = float(np.mean(samples)), _se(samples)
    return CheckResult(
        name,
        statement,
        quantity,
        m,
        float(bound),
        bool(m + Z * se >= bound),
        "expectation",
        f"mean + {Z:g} SE >= bound (SE = {se:.3g})",
        n,
        notes,
    )


# ----------------------------------------------------------------- Lemmas
def check_lemma1(rng: np.random.Generator, n_paths: int) -> list[CheckResult]:
    theta, clip, sig = 1.0, 2.0, np.array([0.8, 0.6])
    b_bar, s_bar = theta * clip, float(np.sqrt((sig**2).sum()))
    out = []
    for h in (0.01, 0.1, 1.0):
        n_sub = 200
        dt = h / n_sub
        x0 = rng.uniform(-3, 3, size=(n_paths, 2))
        x = x0.copy()
        for _ in range(n_sub):
            x = x - theta * np.clip(x, -clip, clip) * dt + np.sqrt(dt) * sig * rng.standard_normal((n_paths, 2))
        inc = np.max(np.abs(x - x0), axis=1)
        out.append(
            _upper(
                f"lemma1_h={h}",
                "Lemma 1",
                "E||x_t - x_s||_inf",
                inc,
                B.lemma1_increment_bound(h, b_bar, s_bar),
                n_paths,
                "2-d bounded-drift diffusion, Euler with 200 substeps",
            )
        )
    return out


def check_lemma2(rng: np.random.Generator, n_paths: int) -> list[CheckResult]:
    sigma, T, dt = 1.0, 2.0, 1e-3
    n = int(T / dt)
    out = []
    for c in (0.2, 0.5):
        counts = np.zeros(n_paths)
        M = np.cumsum(sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n)), axis=1)
        M = np.concatenate([np.zeros((n_paths, 1)), M], axis=1)
        for i in range(n_paths):
            anchor, cnt = 0.0, 0
            for v in M[i]:
                if abs(v - anchor) >= c:
                    cnt += 1
                    anchor = v
            counts[i] = cnt
        out.append(
            _upper(
                f"lemma2_c={c}",
                "Lemma 2",
                "E[J_c]",
                counts,
                B.lemma2_count_bound(sigma**2 * T, c),
                n_paths,
                "Gaussian random walk, greedy stopping times",
            )
        )
    return out


def check_lemma3(rng: np.random.Generator, n_mdps: int) -> list[CheckResult]:
    worst_identity, worst_ratio, worst_disc = 0.0, 0.0, -np.inf
    for _ in range(n_mdps):
        mdp = random_mdp(
            rng, n_states=6, n_actions=4, beta=float(rng.uniform(0.5, 2.0)), dt=float(rng.uniform(0.01, 0.5))
        )
        pi = rng.integers(0, 4, size=6)
        mu = rng.integers(0, 4, size=6)
        lhs, rhs = mdp.performance_difference(pi, mu)
        worst_identity = max(worst_identity, float(np.max(np.abs(lhs - rhs))))
        Lam = float(np.max(np.abs(mdp.action_values[pi] - mdp.action_values[mu])))
        bound = B.lemma3_loss_bound(mdp.l_q(pi), Lam, mdp.beta, mdp.dt)
        if bound > 0:
            worst_ratio = max(worst_ratio, float(np.max(np.abs(lhs))) / bound)
        worst_disc = max(worst_disc, B.discount_sum_exact(mdp.beta, mdp.dt) - B.discount_sum_bound(mdp.beta, mdp.dt))
    return [
        CheckResult(
            "lemma3_identity",
            "Lemma 3 (telescoping identity)",
            "max |lhs - rhs|",
            worst_identity,
            1e-9,
            worst_identity <= 1e-9,
            "exact",
            "1e-9",
            n_mdps,
            "random finite MDPs, exact linear algebra",
        ),
        CheckResult(
            "lemma3_bound",
            "Lemma 3 / Thm 1(iii) / Thm 3(iii)",
            "max |V^pi - V^mu| / bound",
            worst_ratio,
            1.0,
            worst_ratio <= 1.0 + 1e-12,
            "exact",
            "ratio <= 1",
            n_mdps,
            "l_Q computed exactly on each MDP (Assumption 4 holds by construction)",
        ),
        CheckResult(
            "lemma3_discount",
            "proof of Lemma 3",
            "max dt/(1-e^{-beta dt}) - (1/beta + dt)",
            worst_disc,
            0.0,
            worst_disc <= 1e-12,
            "exact",
            "<= 0",
            n_mdps,
            "",
        ),
    ]


# ----------------------------------------------------------------- Theorem 1, Corollary 1
def check_theorem1(rng: np.random.Generator, n_paths: int) -> list[CheckResult]:
    T, theta, sigma, clip, L, eps = 2.0, 1.0, 1.0, 2.0, 1.5, 0.05
    out = []
    for dt in (2.0**-4, 2.0**-9):
        n = int(round(T / dt))
        x = bounded_ou_paths(rng, n_paths, n, dt, theta, sigma, clip)
        inc = np.abs(np.diff(x, axis=1)).sum(axis=1)
        sign = np.where(np.arange(n + 1) % 2 == 0, 1.0, -1.0)
        attacks = {
            "alternating": eps * sign[None, :] * np.ones((n_paths, 1)),
            "random": rng.uniform(-eps, eps, size=(n_paths, n + 1)),
        }
        r = B.rho(dt, theta * clip, sigma)
        for name, delta in attacks.items():
            to = np.abs(np.diff(L * (x + delta), axis=1)).sum(axis=1)
            out.append(
                _upper(
                    f"thm1_i_{name}_dt={dt:g}", "Theorem 1(i)", "E[TO_N]", to, B.thmA_upper(T, dt, L, eps, r), n_paths
                )
            )
        to_alt = np.abs(np.diff(L * (x + attacks["alternating"]), axis=1)).sum(axis=1)
        path_lb = B.thmA_pathwise_lower(L, eps, n, L, inc)  # ell = L, D = R for linear policies
        viol = int(np.sum(to_alt < path_lb - 1e-9))
        out.append(
            CheckResult(
                f"thm1_eq5_dt={dt:g}",
                "Theorem 1(ii), Eq. (5)",
                "paths violating Eq. (5)",
                float(viol),
                0.0,
                viol == 0,
                "pathwise",
                "exact",
                n_paths,
                "linear policy: l = L, D = R, p = 1",
            )
        )
        out.append(
            _lower(
                f"thm1_ii_dt={dt:g}",
                "Theorem 1(ii)",
                "E[TO_N] under TIA-Alt",
                to_alt,
                B.thmA_lower(T, dt, L, eps, 1.0, L, r),
                n_paths,
            )
        )
    return out


def check_corollary1() -> list[CheckResult]:
    L, ell, eps, p, b, s = 1.0, 0.8, 0.05, 0.9, 2.0, 1.0
    dt0 = B.cor1_dt0(L, ell, eps, p, b, s)
    resid = abs(2 * L * B.rho(dt0, b, s) - ell * eps * p)
    ok_below = B.thmA_induced_condition(L, B.rho(0.5 * dt0, b, s), ell, eps, p)
    ok_above = not B.thmA_induced_condition(L, B.rho(2.0 * dt0, b, s), ell, eps, p)
    return [
        CheckResult(
            "cor1_dt0",
            "Corollary 1",
            "|2 L rho(dt0) - l eps p|",
            resid,
            1e-12,
            resid <= 1e-12 and ok_below and ok_above,
            "exact",
            "1e-12",
            1,
            f"dt0 = {dt0:.6g}; condition holds below dt0 and fails above",
        )
    ]


# ----------------------------------------------------------------- Theorem 2, Propositions 1-2
def check_theorem2(rng: np.random.Generator, n_paths: int) -> list[CheckResult]:
    sigma, T, dt, w = 1.0, 5.0, 1e-3, 0.5
    n = int(round(T / dt))
    out = []
    for eps in (0.0, 0.1, 0.2):
        attacks: dict[str, Callable] = {
            "outward": lambda y, k, g, e=eps: e * np.where(y >= 0, 1.0, -1.0),
            "alternating": lambda y, k, g, e=eps: e * (1.0 if k % 2 == 0 else -1.0) * np.ones_like(y),
            "random": lambda y, k, g, e=eps: g.uniform(-e, e, size=y.shape),
        }
        for name, att in attacks.items():
            res = simulate_reset_band(rng, n, dt, w, sigma, att, n_paths)
            out.append(
                _upper(
                    f"thm2_i_{name}_eps={eps}",
                    "Theorem 2(i)",
                    "E[SW_N]",
                    res["count"],
                    B.thmB_upper(sigma, T, w, eps),
                    n_paths,
                )
            )
    # (ii) pathwise on A_m
    eps2 = 0.35
    m = 2 * eps2 - w
    n2 = 2000
    inc = sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n2))
    res = simulate_reset_band(
        rng, n2, dt, w, sigma, lambda y, k, g: eps2 * np.where(y >= 0, 1.0, -1.0), n_paths, increments=inc
    )
    in_A = np.max(np.abs(inc), axis=1) <= m
    viol = 0
    for i in np.flatnonzero(in_A):
        f = res["first"][i]
        if f < 0 or not res["hits"][i, f:].all():
            viol += 1
    out.append(
        CheckResult(
            "thm2_ii_pingpong",
            "Theorem 2(ii)",
            "paths in A_m without intervention at every step",
            float(viol),
            0.0,
            viol == 0,
            "pathwise",
            "exact",
            int(in_A.sum()),
            f"eps = {eps2}, w = {w}, m = {m:.2f}; {int(in_A.sum())} of {n_paths} paths in A_m",
        )
    )
    # probability bound
    n3, dt3, m3 = 100, 1e-3, 0.12
    xi = sigma * np.sqrt(dt3) * rng.standard_normal((20 * n_paths, n3))
    freq = float(np.mean(np.max(np.abs(xi), axis=1) > m3))
    bound = B.thmB_pingpong_probability_bound(n3, m3, sigma, dt3)
    se = float(np.sqrt(freq * (1 - freq) / (20 * n_paths))) if 0 < freq < 1 else 0.0
    out.append(
        CheckResult(
            "thm2_ii_probability",
            "Theorem 2(ii)",
            "P(A_m^c)",
            freq,
            bound,
            freq - Z * se <= bound,
            "expectation",
            f"freq - {Z:g} SE <= bound",
            20 * n_paths,
            "",
        )
    )
    return out


def check_proposition1(rng: np.random.Generator, n_paths: int) -> list[CheckResult]:
    sigma, h, K = 1.0, 1.0, 0.05
    wstar = B.prop1_wstar(K, sigma, h)
    out = []
    errs = []
    for n in (11, 41, 161, 641):
        f0, tau0 = dynkin_fd(wstar, sigma, n)
        g_fd = (K + h * f0) / tau0
        errs.append(abs(g_fd - B.prop1_g(wstar, K, sigma, h)) / B.prop1_g(wstar, K, sigma, h))
    monotone = all(errs[i + 1] <= errs[i] + 1e-15 for i in range(len(errs) - 1))
    order = float(np.log(errs[-2] / errs[-1]) / np.log(4.0))  # grid step shrinks 4x per level
    out.append(
        CheckResult(
            "prop1_fd_convergence",
            "Proposition 1 (closed form vs ODE solve)",
            "relative error at finest grid",
            errs[-1],
            1e-5,
            monotone and errs[-1] <= 1e-5 and order > 1.8,
            "convergence",
            "error decreasing, observed order > 1.8, final <= 1e-5",
            4,
            "errors: " + ", ".join(f"{e:.2e}" for e in errs) + f"; observed order {order:.2f}",
        )
    )
    worst = 0.0
    for w in rng.uniform(0.3 * wstar, 3 * wstar, size=50):
        direct = B.prop1_g(w, K, sigma, h) - B.prop1_g(wstar, K, sigma, h)
        worst = max(worst, abs(direct - B.prop1_excess(w, wstar, h)))
    out.append(
        CheckResult(
            "prop1_excess_identity",
            "Proposition 1",
            "max |g(w) - g(w*) - formula|",
            worst,
            1e-12,
            worst <= 1e-12,
            "exact",
            "1e-12",
            50,
            "",
        )
    )
    worst_r = -np.inf
    for eps in (0.01, 0.05, 0.1, 0.3):
        ex = B.prop1_g(wstar + 2 * eps, K, sigma, h) - B.prop1_g(wstar, K, sigma, h)
        worst_r = max(worst_r, ex - B.prop1_robust_excess_bound(eps, h))
    out.append(
        CheckResult(
            "prop1_robust_band",
            "Proposition 1",
            "max excess(w*+2eps) - (8h/3) eps^2",
            worst_r,
            0.0,
            worst_r <= 1e-15,
            "exact",
            "<= 0",
            4,
            "",
        )
    )
    # Discrete monitoring every dt overshoots the band; the continuity correction of
    # Broadie, Glasserman and Kou (1997) shifts the band by beta sigma sqrt(dt),
    # beta = -zeta(1/2) / sqrt(2 pi) ~ 0.5826. The Monte Carlo mean must agree with g at
    # the corrected width within Monte Carlo error.
    T, dt = 20.0, 1e-3
    m, se = band_cost_monte_carlo(rng, wstar, K, sigma, h, dt, T, n_paths)
    w_corr = wstar + 0.5826 * sigma * np.sqrt(dt)
    g_corr = B.prop1_g(w_corr, K, sigma, h)
    out.append(
        CheckResult(
            "prop1_monte_carlo",
            "Proposition 1 (renewal-reward cost, discrete monitoring)",
            "MC long-run cost at dt=1e-3",
            m,
            g_corr,
            abs(m - g_corr) <= Z * se,
            "expectation",
            f"|mean - g(w_corr)| <= {Z:g} SE (SE = {se:.3g})",
            n_paths,
            f"g(w*) = {B.prop1_g(wstar, K, sigma, h):.5f}, g(w* + 0.5826 sigma sqrt(dt)) = {g_corr:.5f}",
        )
    )
    return out


def check_proposition2(rng: np.random.Generator, n_paths: int) -> list[CheckResult]:
    s, S, x0, dt, n = 0.2, 0.5, 0.5, 0.25, 400
    rate, vol = 0.1, 0.05
    viol, small_orders = 0, 0
    for eps in (0.05, 0.2):
        for kind in ("random", "outward", "alternating"):
            for _ in range(n_paths):
                x, D, orders = x0, 0.0, 0
                for k in range(n):
                    if kind == "random":
                        d = rng.uniform(-eps, eps)
                    elif kind == "outward":
                        d = -eps if x > s else eps
                    else:
                        d = eps if k % 2 == 0 else -eps
                    xt = x + d
                    if xt <= s:
                        q = S - xt
                        if q < S - s - 1e-12:
                            small_orders += 1
                        x += q
                        orders += 1
                    dem = float(gamma_demand(rng, rate, vol, dt))
                    x -= dem
                    D += dem
                if orders > B.prop2_order_bound(D, S, s, eps, x0) + 1e-9:
                    viol += 1
    total = 6 * n_paths
    return [
        CheckResult(
            "prop2_orders",
            "Proposition 2",
            "paths with more orders than the bound",
            float(viol),
            0.0,
            viol == 0 and small_orders == 0,
            "pathwise",
            "exact",
            total,
            f"orders smaller than S - s: {small_orders}",
        )
    ]


# ----------------------------------------------------------------- Theorem 3, Remark 1
def _small_tanh_policy(rng: np.random.Generator, in_dim: int) -> MLPSpec:
    W = [rng.standard_normal((8, in_dim)) * 0.8, rng.standard_normal((1, 8)) * 0.5]
    b = [rng.standard_normal(8) * 0.1, np.zeros(1)]
    return MLPSpec(W, b, "tanh")


def check_theorem3(rng: np.random.Generator, n_paths: int) -> list[CheckResult]:
    T, theta, sigma, clip, eps, mu = 2.0, 1.0, 1.0, 2.0, 0.05, 0.1
    dt = 2.0**-9
    n = int(round(T / dt))
    out = []
    # (a) linear policy, scalar state; vectorised Algorithm 1
    L = 1.0
    tau = B.thmC_threshold(L, eps, mu)
    d = B.thmC_d(tau, L, eps)
    x = bounded_ou_paths(rng, n_paths, n, dt, theta, sigma, clip)
    sign = np.where(np.arange(n + 1) % 2 == 0, 1.0, -1.0)
    deltas = {
        "alternating": eps * sign[None, :] * np.ones((n_paths, 1)),
        "random": rng.uniform(-eps, eps, size=(n_paths, n + 1)),
        "clairvoyant": eps * np.sign(np.concatenate([np.diff(x, axis=1), np.zeros((n_paths, 1))], axis=1)),
    }
    for name, delta in deltas.items():
        _, sw = dead_zone_path(L * (x + delta), tau)
        md = np.array([oscillation_count(x[i], d) for i in range(n_paths)])
        viol = int(np.sum(sw > md))
        out.append(
            CheckResult(
                f"thm3_i_linear_{name}",
                "Theorem 3(i)",
                "paths with SW_N > M_d(x)",
                float(viol),
                0.0,
                viol == 0,
                "pathwise",
                "exact",
                n_paths,
                f"mean SW = {sw.mean():.1f}, mean M_d = {md.mean():.1f}",
            )
        )
        if name != "clairvoyant":
            out.append(
                _upper(
                    f"thm3_ii_linear_{name}",
                    "Theorem 3(ii)",
                    "E[SW_N]",
                    sw,
                    B.thmC_expected_bound(T, d, theta * clip, sigma, adapted=True),
                    n_paths,
                )
            )
        else:
            out.append(
                _upper(
                    f"thm3_ii_linear_{name}",
                    "Theorem 3(ii), anticipating attack",
                    "E[SW_N]",
                    sw,
                    B.thmC_expected_bound(T, d, theta * clip, sigma, adapted=False),
                    n_paths,
                )
            )
    # (b) small tanh network on a 2-d state with an adaptive (wrapper-aware) attacker
    spec = _small_tanh_policy(rng, 2)
    L_hat = mlp_lipschitz_bound(spec, action_norm=1)
    tau_n = B.thmC_threshold(L_hat, eps, mu)
    d_n = B.thmC_d(tau_n, L_hat, eps)
    corners = np.array([[sx, sy] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]) * eps
    n_small = 600
    viol = 0
    sws = []
    for _ in range(max(4, n_paths // 4)):
        x2 = np.stack([bounded_ou_paths(rng, 1, n_small, dt, theta, sigma, clip)[0] for _ in range(2)], axis=1)
        held = None
        sw_mlp = 0
        for k in range(n_small + 1):
            if held is None:
                a = spec(x2[k])
                held = a
                continue
            props = np.stack([spec(x2[k] + c) for c in corners])
            gaps = np.abs(props - held).sum(axis=1)
            a = props[int(np.argmax(gaps))]  # adaptive: push the proposal as far as possible
            if np.abs(a - held).sum() > tau_n:
                held = a
                sw_mlp += 1
        md_mlp = oscillation_count(x2, d_n)
        viol += int(sw_mlp > md_mlp)
        sws.append(sw_mlp)
    out.append(
        CheckResult(
            "thm3_i_mlp_adaptive",
            "Theorem 3(i)",
            "paths with SW_N > M_d(x)",
            float(viol),
            0.0,
            viol == 0,
            "pathwise",
            "exact",
            len(sws),
            f"tanh MLP 2-8-1, L_hat = {L_hat:.3f} (product bound), adaptive corner attack",
        )
    )
    return out


def check_remark1() -> list[CheckResult]:
    L, eps, n = 1.0, 0.05, 200
    tau = 1.5 * L * eps  # < 2 l eps with l = L
    x = np.full((1, n + 1), 0.3)  # zero increments
    sign = np.where(np.arange(n + 1) % 2 == 0, 1.0, -1.0)
    _, sw = dead_zone_path(L * (x + eps * sign), tau)
    return [
        CheckResult(
            "remark1",
            "Remark 1",
            "switches (should be N)",
            float(sw[0]),
            float(n),
            sw[0] == n,
            "exact",
            "equality",
            1,
            "tau = 1.5 L eps < 2 l eps, zero plant increments",
        )
    ]


def run_all_checks(fast: bool = True, seed: int = 0) -> list[CheckResult]:
    rng = np.random.default_rng(seed)
    n = 40 if fast else 400
    results: list[CheckResult] = []
    results += check_lemma1(rng, 4 * n)
    results += check_lemma2(rng, n)
    results += check_lemma3(rng, 20 if fast else 200)
    results += check_theorem1(rng, n)
    results += check_corollary1()
    results += check_theorem2(rng, n)
    results += check_proposition1(rng, n)
    results += check_proposition2(rng, 5 if fast else 50)
    results += check_theorem3(rng, 12 if fast else 60)
    results += check_remark1()
    return results
