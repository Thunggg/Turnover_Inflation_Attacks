"""Closed forms of the formal results of the draft (``sections/theory.tex``,
``appendix/proofs.tex``). Each function cites the statement it implements. These are
used by the tests, the numerical checks and the experiment outputs (e.g. the column
``boundC`` of ``thmA_frequency.csv``); none of them encodes a measured result."""

from __future__ import annotations

import math
from typing import Any


# ----------------------------------------------------------------- Assumption 1, Lemmas
def rho(dt: float, b_bar: float, sigma_bar: float) -> float:
    """Assumption 1: rho(dt) = b_bar dt + sigma_bar sqrt(dt)."""
    return b_bar * dt + sigma_bar * math.sqrt(dt)


def lemma1_increment_bound(h: float, b_bar: float, sigma_bar: float) -> float:
    """Lemma 1: E||x_t - x_s||_inf <= b_bar (t - s) + sigma_bar sqrt(t - s), h = t - s."""
    return b_bar * h + sigma_bar * math.sqrt(h)


def lemma2_count_bound(V: float, c: float) -> float:
    """Lemma 2: E[J_c] <= V / c^2 for moves of size >= c of an L2 martingale with
    E||M_T - M_0||^2 <= V."""
    if c <= 0:
        raise ValueError("c must be positive")
    return V / c**2


def discount_sum_exact(beta: float, dt: float) -> float:
    """dt / (1 - exp(-beta dt)) = dt * sum_k gamma^k with gamma = exp(-beta dt)."""
    return dt / (1.0 - math.exp(-beta * dt))


def discount_sum_bound(beta: float, dt: float) -> float:
    """Proof of Lemma 3: dt / (1 - exp(-beta dt)) <= 1/beta + dt."""
    return 1.0 / beta + dt


def lemma3_loss_bound(l_q: float, Lam: float, beta: float, dt: float) -> float:
    """Lemma 3: V^pi(x_0) - E[G] <= l_Q Lambda (1/beta + dt)."""
    return l_q * Lam * discount_sum_bound(beta, dt)


# ----------------------------------------------------------------- Theorem 1, Corollary 1
def thmA_upper(T: float, dt: float, L: float, eps: float, rho_val: float) -> float:
    """Theorem 1(i): E[TO_N] <= (T/dt) L (2 eps + rho(dt))."""
    return (T / dt) * L * (2.0 * eps + rho_val)


def thmA_clean_upper(T: float, dt: float, L: float, rho_val: float) -> float:
    """Theorem 1(ii), clean turnover: at most (T/dt) L rho(dt)."""
    return (T / dt) * L * rho_val


def thmA_lower(T: float, dt: float, ell: float, eps: float, p: float, L: float, rho_val: float) -> float:
    """Theorem 1(ii): E[TO_N] >= (T/dt)(2 l eps p - L rho(dt)) under TIA-Alt."""
    return (T / dt) * (2.0 * ell * eps * p - L * rho_val)


def thmA_induced_lower(T: float, dt: float, ell: float, eps: float, p: float) -> float:
    """Theorem 1(ii): induced turnover >= l eps p T / dt whenever 2 L rho(dt) <= l eps p."""
    return ell * eps * p * T / dt


def thmA_induced_condition(L: float, rho_val: float, ell: float, eps: float, p: float) -> bool:
    return 2.0 * L * rho_val <= ell * eps * p


def thmA_pathwise_lower(ell: float, eps: float, n_in_D: Any, L: float, sum_increments: Any) -> Any:
    """Eq. (5) (proof of Theorem 1(ii)), pathwise:
    TO_N >= 2 l eps #{k <= N: x_k in D} - L sum_k ||x_k - x_{k-1}||_inf."""
    return 2.0 * ell * eps * n_in_D - L * sum_increments


def thmA_reward_bound(l_q: float, L: float, eps: float, beta: float, dt: float) -> float:
    """Theorem 1(iii): expected task-return loss <= l_Q L eps (1/beta + dt)."""
    return lemma3_loss_bound(l_q, L * eps, beta, dt)


def cor1_dt0(L: float, ell: float, eps: float, p: float, b_bar: float, sigma_bar: float) -> float:
    """Corollary 1: largest dt_0 with 2 L rho(dt_0) <= l eps p (rho increasing in dt).
    With u = sqrt(dt): 2 L b u^2 + 2 L sigma u - l eps p = 0."""
    target = ell * eps * p
    if b_bar == 0:
        if sigma_bar == 0:
            return math.inf
        u = target / (2.0 * L * sigma_bar)
    else:
        a, b, c = 2.0 * L * b_bar, 2.0 * L * sigma_bar, -target
        u = (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)
    return u * u


def cor1_max_gain(B: float, dt: float, eps: float, T: float) -> float:
    """Corollary 1: a policy meets the induced-turnover budget B at dt <= dt_0 only if
    l p <= B dt / (eps T)."""
    return B * dt / (eps * T)


# ----------------------------------------------------------------- Theorem 2, Propositions 1-2
def thmB_upper(sigma: float, T: float, w: float, eps: float) -> float:
    """Theorem 2(i): E[SW_N] <= 1 + sigma^2 T / (w - 2 eps)^2 if 2 eps < w (else inf)."""
    if 2.0 * eps >= w:
        return math.inf
    return 1.0 + sigma**2 * T / (w - 2.0 * eps) ** 2


def thmB_pingpong_probability_bound(N: int, m: float, sigma: float, dt: float) -> float:
    """Theorem 2(ii): P(A_m^c) <= 2 N exp(-m^2 / (2 sigma^2 dt)) for Gaussian increments."""
    return min(1.0, 2.0 * N * math.exp(-(m**2) / (2.0 * sigma**2 * dt)))


def thmB_lower_count(N: int, kappa0: int) -> int:
    """Theorem 2(ii): on A_m, SW_N >= N - kappa_0 + 1 (kappa_0 = first intervention step,
    1-based)."""
    return N - kappa0 + 1


def prop1_g(w: float, K: float, sigma: float, h: float) -> float:
    """Proposition 1: long-run average cost of the reset band, K sigma^2/w^2 + h w^2/6."""
    return K * sigma**2 / w**2 + h * w**2 / 6.0


def prop1_wstar(K: float, sigma: float, h: float) -> float:
    """Proposition 1: w* = (6 K sigma^2 / h)^(1/4)."""
    return (6.0 * K * sigma**2 / h) ** 0.25


def prop1_excess(w: float, wstar: float, h: float) -> float:
    """Proposition 1: g(w) - g(w*) = (h/6) (w^2 - w*^2)^2 / w^2."""
    return (h / 6.0) * (w**2 - wstar**2) ** 2 / w**2


def prop1_robust_excess_bound(eps: float, h: float) -> float:
    """Proposition 1: the band w* + 2 eps has clean excess cost at most (8h/3) eps^2."""
    return 8.0 * h * eps**2 / 3.0


def prop2_order_bound(D_T: float, S: float, s: float, eps: float, x0: float) -> float:
    """Proposition 2: number of orders <= (D_T + (S + eps - x_0)_+) / (S - s)."""
    return (D_T + max(S + eps - x0, 0.0)) / (S - s)


# ----------------------------------------------------------------- Theorem 3, Remark 1
def thmC_threshold(L: float, eps: float, margin: float) -> float:
    """Algorithm 1, line 1: tau = 2 L eps + L mu."""
    return 2.0 * L * eps + L * margin


def thmC_d(tau: float, L: float, eps: float) -> float:
    """Theorem 3: d = tau / L - 2 eps (> 0 iff tau > 2 L eps)."""
    return tau / L - 2.0 * eps


def thmC_expected_bound(T: float, d: float, b_bar: float, sigma_bar: float, adapted: bool = True) -> float:
    """Theorem 3(ii): E[SW_N] <= 2 b T/d + 4 sigma^2 T/d^2 (adapted attack) or
    4 b T/d + 16 sigma^2 T/d^2 (attack that may anticipate the noise)."""
    if d <= 0:
        return math.inf
    c1, c2 = (2.0, 4.0) if adapted else (4.0, 16.0)
    return c1 * b_bar * T / d + c2 * sigma_bar**2 * T / d**2


def thmC_speed_bound(v: float, T: float, d: float) -> float:
    """Theorem 3(i): SW_N <= v T / d if ||dx/dt||_inf <= v."""
    return v * T / d


def thmC_reward_bound(l_q: float, tau: float, L: float, eps: float, beta: float, dt: float) -> float:
    """Theorem 3(iii): loss <= l_Q (tau + L eps)(1/beta + dt)."""
    return lemma3_loss_bound(l_q, tau + L * eps, beta, dt)


def remark1_condition(tau: float, ell: float, eps: float) -> bool:
    """Remark 1: tau < 2 l eps allows TIA-Alt to force a switch at every step."""
    return tau < 2.0 * ell * eps
