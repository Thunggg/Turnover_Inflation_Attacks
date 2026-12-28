"""Algorithm 1: certified dead-zone wrapper (CDZ), Sec. 5.4 and Theorem 3.

Line numbers in comments refer to the algorithmic block of Algorithm 1 in
``sections/method.tex``. The certificate of Theorem 3 holds when

* the wrapped map ``pi`` is a fixed (stateless) function of the current observation,
* ``L_hat`` is a sound upper bound on its Lipschitz constant from (R^n, l_inf over
  scaled coordinates) to (R^m, ``action_norm``), and
* ``tau > 2 L_hat eps`` (strict), with ``eps`` the certified budget in scaled units.

``certified`` is ``True`` only if all three hold; otherwise the wrapper still runs and
the bound is reported as NaN (see ``audits/math_to_code_audit.md``, P1 and P2).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..theory.bounds import thmC_d, thmC_threshold

Policy = Callable[[np.ndarray], np.ndarray]


def action_distance(a: np.ndarray, b: np.ndarray, norm: float | str = 1) -> float:
    d = np.asarray(a, dtype=float).ravel() - np.asarray(b, dtype=float).ravel()
    if norm in (np.inf, "inf"):
        return float(np.max(np.abs(d))) if d.size else 0.0
    return float(np.linalg.norm(d, ord=float(norm)))  # type: ignore[arg-type]


@dataclass(frozen=True)
class Certificate:
    """What Theorem 3 certifies for one wrapper configuration."""

    tau: float
    eps_cert: float
    L_hat: float
    d: float
    certified: bool
    L_source: str
    reason: str = ""


class DeadZoneWrapper:
    """Hold the previous action unless the proposed one differs by more than tau.

    Args:
        policy: deterministic policy mean, raw observation -> action.
        L_hat: Lipschitz bound of ``policy`` in scaled l_inf -> ``action_norm``.
        eps: certified attack budget (scaled units).
        margin: mu > 0; Algorithm 1 line 1 sets ``tau = 2 L_hat eps + L_hat mu`` so that
            ``d = tau / L_hat - 2 eps = mu``.
        action_norm: norm of ``||a_k - a_bar_{k-1}||`` (1 for portfolio turnover).
        semantics: ``"level"`` (Algorithm 1) or ``"impulse"`` (E2: an order is placed only
            if its size exceeds tau, otherwise no order; not covered by Theorem 3).
        L_source: ``"product_bound"`` or ``"constructed"`` (sound) or
            ``"empirical_slope"`` (a lower bound: ablation only, never certified).
        stateless: whether ``policy`` depends on the current observation only.
        tau: optional explicit threshold (overrides line 1).
    """

    def __init__(self, policy: Policy, L_hat: float, eps: float, margin: float,
                 action_norm: float | str = 1, semantics: str = "level", L_source: str = "product_bound",
                 stateless: bool = True, tau: float | None = None, name: str = "cdz") -> None:
        if L_hat <= 0 or not np.isfinite(L_hat):
            raise ValueError("L_hat must be positive and finite")
        if margin <= 0 and tau is None:
            raise ValueError("margin must be positive")
        self.policy, self.action_norm, self.semantics, self.name = policy, action_norm, semantics, name
        # Algorithm 1, line 1: tau <- 2 L_hat eps + L_hat mu
        self.tau = float(tau) if tau is not None else thmC_threshold(L_hat, eps, margin)
        sound = L_source in ("product_bound", "constructed")
        reasons = []
        if not sound:
            reasons.append(f"L_hat from {L_source} is not a sound upper bound")
        if not stateless:
            reasons.append("wrapped map reads internal state (Theorem 3 needs a stateless pi)")
        if semantics != "level":
            reasons.append("impulse semantics (Theorem 3 assumes held level actions)")
        if not self.tau > 2.0 * L_hat * eps:
            reasons.append("tau <= 2 L_hat eps")
        certified = not reasons
        d = thmC_d(self.tau, L_hat, eps) if self.tau > 2.0 * L_hat * eps else float("nan")
        self.certificate = Certificate(self.tau, float(eps), float(L_hat), d, certified, L_source,
                                       "; ".join(reasons))
        self.held: np.ndarray | None = None
        self.n_switches = 0

    @property
    def is_stateful(self) -> bool:
        return True

    def reset(self) -> None:
        self.held = None
        self.n_switches = 0
        if hasattr(self.policy, "reset"):
            self.policy.reset()  # type: ignore[attr-defined]

    def proposed(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(self.policy(obs), dtype=float)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        a = self.proposed(obs)  # line 4: a_k <- pi(x_tilde_k)
        if self.semantics == "impulse":
            if action_distance(a, np.zeros_like(a), self.action_norm) > self.tau:
                self.n_switches += 1
                return a
            return np.zeros_like(a)
        if self.held is None:  # line 2: a_bar_0 <- pi(x_tilde_0)
            self.held = a.copy()
            return self.held.copy()
        if action_distance(a, self.held, self.action_norm) > self.tau:  # line 5
            self.held = a.copy()  # line 6: switch
            self.n_switches += 1
        # line 8: otherwise hold
        return self.held.copy()  # line 10: execute a_bar_k


def dead_zone_path(raw: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Algorithm 1 for scalar actions on many paths at once.

    ``raw`` has shape (n_paths, n_steps + 1) and holds pi(x_tilde_k). Returns the held
    (executed) actions and the switch counts per path. Ported from the scaffold
    (``theory_sim.py::dead_zone``) with identical arithmetic.
    """
    held = np.empty_like(raw)
    held[:, 0] = raw[:, 0]
    switches = np.zeros(raw.shape[0])
    cur = raw[:, 0].copy()
    for k in range(1, raw.shape[1]):
        sw = np.abs(raw[:, k] - cur) > tau
        cur = np.where(sw, raw[:, k], cur)
        switches += sw
        held[:, k] = cur
    return held, switches


def interval_gap(lo1: np.ndarray, hi1: np.ndarray, lo2: np.ndarray, hi2: np.ndarray,
                 action_norm: float | str = 1) -> float:
    """Minimum distance inf_{u in [lo1,hi1], v in [lo2,hi2]} ||u - v||_norm."""
    sep = np.maximum(0.0, np.maximum(lo1 - hi2, lo2 - hi1))
    if action_norm in (np.inf, "inf"):
        return float(np.max(sep)) if sep.size else 0.0
    return float(np.linalg.norm(sep, ord=float(action_norm)))  # type: ignore[arg-type]


class IBPDeadZoneWrapper:
    """Box-separated local certified dead zone (CDZ-IBP, Proposition 3).

    Instead of a single global product-of-norms threshold ``2 L_hat eps + L_hat mu``,
    computes the sound Interval Bound Propagation (IBP) box
    ``I_k = [lo_k, hi_k] >= pi(B_eps(x_tilde_k))`` around each observed state and
    switches only when ``gap(I_k, I_held) > mu_a``.

    Soundness: for any admissible attack ``||x_tilde_k - x_k||_{inf,scale} <= eps``,
    ``pi(x_k) in I_k`` and ``pi(x_{k_j}) in I_{k_j}``, so every switch guarantees
    ``||pi(x_{k_{j+1}}) - pi(x_{k_j})|| >= gap(I_{k_{j+1}}, I_{k_j}) > mu_a`` on the
    true policy output (hence ``SW_N <= M_{mu_a / L}(x)`` for every valid Lipschitz
    constant ``L``, independent of dt).
    """

    def __init__(self, policy: Policy, mlp_spec: object, obs_radius: np.ndarray, mu_a: float = 0.02,
                 action_norm: float | str = 1, semantics: str = "level", name: str = "cdz_ibp") -> None:
        from .lipschitz import MLPSpec

        if not isinstance(mlp_spec, MLPSpec):
            raise TypeError("mlp_spec must be an MLPSpec")
        if mu_a <= 0:
            raise ValueError("mu_a must be positive")
        self.policy = policy
        self.mlp_spec = mlp_spec
        self.obs_radius = np.asarray(obs_radius, dtype=float)
        self.mu_a = float(mu_a)
        self.action_norm = action_norm
        self.semantics = semantics
        self.name = name
        self.held: np.ndarray | None = None
        self.held_lo: np.ndarray | None = None
        self.held_hi: np.ndarray | None = None
        self.n_switches = 0
        self.switch_steps: list[int] = []
        self._step = 0

    @property
    def is_stateful(self) -> bool:
        return True

    def reset(self) -> None:
        self.held = None
        self.held_lo = None
        self.held_hi = None
        self.n_switches = 0
        self.switch_steps = []
        self._step = 0
        if hasattr(self.policy, "reset"):
            self.policy.reset()  # type: ignore[attr-defined]

    def proposed(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(self.policy(obs), dtype=float)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        from .lipschitz import ibp_output_box

        obs_arr = np.asarray(obs, dtype=float)
        a = self.proposed(obs_arr)
        lo, hi = ibp_output_box(self.mlp_spec, obs_arr - self.obs_radius, obs_arr + self.obs_radius)
        k = self._step
        self._step += 1
        if self.semantics == "impulse":
            zeros = np.zeros_like(lo)
            if interval_gap(lo, hi, zeros, zeros, self.action_norm) > self.mu_a:
                self.n_switches += 1
                self.switch_steps.append(k)
                return a
            return np.zeros_like(a)
        if self.held is None:
            self.held, self.held_lo, self.held_hi = a.copy(), lo, hi
            self.switch_steps.append(k)
            return self.held.copy()
        assert self.held_lo is not None and self.held_hi is not None
        if interval_gap(lo, hi, self.held_lo, self.held_hi, self.action_norm) > self.mu_a:
            self.held, self.held_lo, self.held_hi = a.copy(), lo, hi
            self.n_switches += 1
            self.switch_steps.append(k)
        return self.held.copy()


__all__ = [
    "Certificate",
    "DeadZoneWrapper",
    "IBPDeadZoneWrapper",
    "action_distance",
    "dead_zone_path",
    "interval_gap",
    "thmC_d",
]
