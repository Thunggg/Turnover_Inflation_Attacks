"""TIA-PGD (Sec. 5.1, Eq. (3)) and its gradient-free counterpart.

At step k the attacker solves

    max_{||delta||_inf <= eps}  c(pi(x_k + delta) - a_bar_{k-1})
                                 - lambda_k [Q(x_k, pi(x_k)) - Q(x_k, pi(x_k + delta))]_+

by projected gradient ascent with signed steps (``TIAPGD``, needs a differentiable actor),
or by signed coordinate search over the corners of the admissible box
(``TIAFiniteDiff``, works for any controller, e.g. scripted or gated ones). ``c`` is the
smooth surrogate of Eq. (3): ``kappa ||u||_1 + K (1 - exp(-||u||_1 / rho))``.

lambda_k is updated by dual ascent on the running mean of the reward-loss proxy against
the per-step budget ``eta_step = eta / N`` (``Attack.set_stealth_budget``); without a
budget or without a critic the reward term is dropped (Table 2: "without reward
constraint"). The critic ``Q`` is a learned one-step critic (``tia.agents.q_critic``);
the realised reward loss is always measured on paired rollouts and reported, because the
proxy can be wrong.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..threat_model import ThreatModel
from .base import Attack, TargetView, switching_surrogate_np

NumpyCritic = Callable[[np.ndarray, np.ndarray], float]


class _DualMixin:
    lam: float
    dual_lr: float
    eta_step: float | None
    _proxy_sum: float
    _proxy_n: int

    def _dual_init(self, lam0: float, dual_lr: float) -> None:
        self.lam0, self.lam, self.dual_lr = lam0, lam0, dual_lr
        self._proxy_sum, self._proxy_n = 0.0, 0

    def _dual_reset(self) -> None:
        self.lam = self.lam0
        self._proxy_sum, self._proxy_n = 0.0, 0

    def _dual_update(self, proxy: float) -> None:
        if self.eta_step is None:
            return
        self._proxy_sum += proxy
        self._proxy_n += 1
        running = self._proxy_sum / self._proxy_n
        self.lam = max(0.0, self.lam + self.dual_lr * (running - self.eta_step))


def _executed_estimate(prop: np.ndarray, held: np.ndarray, gated: bool, rho: float) -> np.ndarray:
    """Action the plant would see: the target for plain proposals; for gated proposals the
    gate-weighted mix of target and held action."""
    p = np.asarray(prop, dtype=float).ravel()
    if not gated:
        return p
    s = 1.0 / (1.0 + np.exp(-p[0] / rho))
    return s * p[1:] + (1 - s) * held.ravel()


class TIAFiniteDiff(Attack, _DualMixin):
    """Gradient-free TIA: signed coordinate search over corners of the admissible box."""

    name = "tia_fd"

    def __init__(
        self,
        threat_model: ThreatModel,
        target: TargetView,
        kappa: float,
        K: float,
        semantics: str = "level",
        critic: NumpyCritic | None = None,
        steps: int = 16,
        rho: float = 0.05,
        dual_lr: float = 0.05,
        lam0: float = 0.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(threat_model, seed)
        self.target, self.kappa, self.K, self.semantics = target, kappa, K, semantics
        self.critic, self.steps, self.rho = critic, steps, rho
        self._dual_init(lam0, dual_lr)

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._dual_reset()

    def _objective(
        self, obs: np.ndarray, cand: np.ndarray, held: np.ndarray, q_clean: float | None
    ) -> tuple[float, float]:
        prop = np.asarray(self.target.policy(cand), dtype=float)
        val = switching_surrogate_np(prop, held, self.kappa, self.K, self.rho, self.semantics, self.target.gated)
        proxy = 0.0
        if q_clean is not None and self.critic is not None:
            proxy = max(
                0.0, q_clean - float(self.critic(obs, _executed_estimate(prop, held, self.target.gated, self.rho)))
            )
            val -= self.lam * proxy
        return val, proxy

    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        b = self.bound(obs)
        idx = np.flatnonzero(b.ravel() > 0)
        critic = self.critic
        use_critic = critic is not None and self.eta_step is not None
        q_clean = None
        if critic is not None and use_critic:
            prop0 = np.asarray(self.target.policy(obs), dtype=float)
            q_clean = float(critic(obs, _executed_estimate(prop0, held_action, self.target.gated, self.rho)))
        signs = self.rng.choice([-1.0, 1.0], size=obs.shape)
        best = obs + signs * b
        best_val, best_proxy = self._objective(obs, best, held_action, q_clean)
        zero_val, zero_proxy = self._objective(obs, obs, held_action, q_clean)
        if zero_val > best_val:
            best, best_val, best_proxy, signs = obs.copy(), zero_val, zero_proxy, np.zeros_like(signs)
        for _ in range(self.steps if idx.size else 0):
            i = int(idx[self.rng.integers(idx.size)])
            cand_signs: np.ndarray = signs.copy().ravel()
            cand_signs[i] = -cand_signs[i] if cand_signs[i] != 0 else 1.0
            cand_signs = cand_signs.reshape(obs.shape)
            cand = obs + cand_signs * b
            v, pr = self._objective(obs, cand, held_action, q_clean)
            if v > best_val:
                best, best_val, best_proxy, signs = cand, v, pr, cand_signs
        if use_critic:
            self._dual_update(best_proxy)
        return best


class TIAPGD(Attack, _DualMixin):
    """TIA-PGD with a differentiable actor (torch). Signed steps of size
    ``step_frac * eps * scale`` (App. C: 10 steps of size eps/4), random start, best
    iterate kept according to the objective evaluated on the clipped proposal."""

    name = "tia_pgd"

    def __init__(
        self,
        threat_model: ThreatModel,
        target: TargetView,
        kappa: float,
        K: float,
        semantics: str = "level",
        critic: Any = None,
        steps: int = 10,
        step_frac: float = 0.25,
        rho: float = 0.05,
        dual_lr: float = 0.05,
        lam0: float = 0.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(threat_model, seed)
        if target.torch_actor is None:
            raise ValueError("TIAPGD needs a differentiable actor; use TIAFiniteDiff otherwise")
        self.target, self.kappa, self.K, self.semantics = target, kappa, K, semantics
        self.critic, self.steps, self.step_frac, self.rho = critic, steps, step_frac, rho
        self._dual_init(lam0, dual_lr)

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._dual_reset()

    def _surrogate(self, prop, held):
        import torch

        if self.target.gated:
            g, u = prop[..., 0], prop[..., 1:]
            return torch.sigmoid(g / self.rho) * (self.kappa * (u - held).abs().sum(-1) + self.K)
        u = prop - held if self.semantics == "level" else prop
        r = u.abs().sum(-1)
        return self.kappa * r + self.K * (1.0 - torch.exp(-r / self.rho))

    def _executed(self, prop, held):
        import torch

        if not self.target.gated:
            return prop
        s = torch.sigmoid(prop[..., :1] / self.rho)
        return s * prop[..., 1:] + (1 - s) * held

    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        import torch

        actor = self.target.torch_actor
        b = torch.as_tensor(self.bound(obs), dtype=torch.float32)
        o = torch.as_tensor(obs, dtype=torch.float32)
        held = torch.as_tensor(held_action, dtype=torch.float32).reshape(-1)
        use_critic = self.critic is not None and self.eta_step is not None
        with torch.no_grad():
            q_clean = self.critic(o, self._executed(actor(o), held)) if use_critic else None
        start = torch.as_tensor(self.rng.uniform(-1.0, 1.0, size=obs.shape), dtype=torch.float32) * b
        delta = start.clone()
        best_delta, best_val, best_proxy = None, -np.inf, 0.0
        for _ in range(self.steps + 1):
            delta = delta.detach().requires_grad_(True)
            prop = actor(o + delta)
            obj = self._surrogate(prop, held)
            proxy = torch.zeros(())
            if use_critic:
                proxy = torch.relu(q_clean - self.critic(o, self._executed(prop, held))).sum()
                obj = obj - self.lam * proxy
            val = float(obj.detach())
            if val > best_val:
                best_val, best_delta, best_proxy = val, delta.detach().clone(), float(proxy.detach())
            (grad,) = torch.autograd.grad(obj.sum(), delta)
            delta = delta.detach() + self.step_frac * b * torch.sign(grad)
            delta = torch.maximum(torch.minimum(delta, b), -b)
        if use_critic:
            self._dual_update(best_proxy)
        assert best_delta is not None
        return (o + best_delta).numpy().astype(float)
