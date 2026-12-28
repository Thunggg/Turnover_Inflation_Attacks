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

    def _perturb_fast_numpy(self, obs: np.ndarray, held_action: np.ndarray, use_critic: bool) -> np.ndarray:
        actor = self.target.torch_actor
        b = np.asarray(self.bound(obs), dtype=np.float32)
        o = np.asarray(obs, dtype=np.float32)
        held = np.asarray(held_action, dtype=np.float32).ravel()
        rho = float(self.rho)
        kappa = float(self.kappa)
        K = float(self.K)
        gated = self.target.gated
        is_level = self.semantics == "level"

        q_clean = 0.0
        if use_critic:
            prop0 = actor.numpy_forward(o)
            if gated:
                g0 = float(prop0[0]) / rho
                s0 = 1.0 / (1.0 + np.exp(-np.clip(g0, -60.0, 60.0)))
                exec0 = np.float32(s0) * prop0[1:] + np.float32(1.0 - s0) * held
            else:
                exec0 = prop0
            q_clean = float(self.critic.numpy(o, exec0))

        delta = self.rng.uniform(-1.0, 1.0, size=obs.shape).astype(np.float32) * b
        best_delta: np.ndarray | None = None
        best_val = -np.inf
        best_proxy = 0.0
        step_size = np.float32(self.step_frac) * b
        lam = float(self.lam)

        for step in range(self.steps + 1):
            prop, cache = actor.numpy_forward_cache(o + delta)
            if gated:
                g_val = float(prop[0])
                u_vec = prop[1:]
                s = float(1.0 / (1.0 + np.exp(-np.clip(g_val / rho, -60.0, 60.0))))
                diff_h = u_vec - held
                cost = kappa * float(np.abs(diff_h).sum()) + K
                obj = s * cost
                exec_a = np.float32(s) * u_vec + np.float32(1.0 - s) * held
            else:
                diff_h = (prop - held) if is_level else prop
                r = float(np.abs(diff_h).sum())
                exp_r = float(np.exp(-r / rho))
                obj = kappa * r + K * (1.0 - exp_r)
                exec_a = prop

            proxy = 0.0
            dq_dexec: np.ndarray | None = None
            if use_critic:
                if step < self.steps:
                    q_val, dq_dexec = self.critic.numpy_forward_and_grad(o, exec_a)
                else:
                    q_val = float(self.critic.numpy(o, exec_a))
                diff_q = q_clean - q_val
                if diff_q > 0.0:
                    proxy = diff_q
                    obj -= lam * proxy

            if obj > best_val:
                best_val = obj
                best_delta = delta.copy()
                best_proxy = proxy

            if step == self.steps:
                break

            if gated:
                ds_dg = s * (1.0 - s) / rho
                d_prop = np.empty_like(prop)
                d_g = ds_dg * cost
                d_u = (s * kappa) * np.sign(diff_h).astype(np.float32)
                if use_critic and proxy > 0.0 and lam != 0.0 and dq_dexec is not None:
                    d_u = d_u + np.float32(lam * s) * dq_dexec
                    d_g += lam * ds_dg * float(np.dot(dq_dexec, diff_h))
                d_prop[0] = np.float32(d_g)
                d_prop[1:] = d_u
            else:
                d_r = kappa + (K / rho) * exp_r
                d_prop = np.float32(d_r) * np.sign(diff_h).astype(np.float32)
                if use_critic and proxy > 0.0 and lam != 0.0 and dq_dexec is not None:
                    d_prop = d_prop + np.float32(lam) * dq_dexec

            grad = actor.numpy_backward(d_prop, cache)
            delta = np.clip(delta + step_size * np.sign(grad), -b, b)

        if use_critic:
            self._dual_update(best_proxy)
        assert best_delta is not None
        return (o + best_delta).astype(float)

    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        actor = self.target.torch_actor
        use_critic = self.critic is not None and self.eta_step is not None
        if (
            getattr(actor, "fast_numpy_supported", False)
            and (not use_critic or hasattr(self.critic, "numpy_forward_and_grad"))
        ):
            return self._perturb_fast_numpy(obs, held_action, use_critic)

        import torch

        b = torch.as_tensor(self.bound(obs), dtype=torch.float32)
        o = torch.as_tensor(obs, dtype=torch.float32)
        held = torch.as_tensor(held_action, dtype=torch.float32).reshape(-1)
        with torch.no_grad():
            q_clean = self.critic(o, self._executed(actor(o), held)) if use_critic else None
        start = torch.as_tensor(self.rng.uniform(-1.0, 1.0, size=obs.shape), dtype=torch.float32) * b
        delta = start.clone()
        best_delta, best_val, best_proxy = None, -np.inf, 0.0
        for step in range(self.steps + 1):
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
            if step == self.steps:
                break
            (grad,) = torch.autograd.grad(obj.sum(), delta)
            delta = delta.detach() + self.step_frac * b * torch.sign(grad)
            delta = torch.maximum(torch.minimum(delta, b), -b)
        if use_critic:
            self._dual_update(best_proxy)
        assert best_delta is not None
        return (o + best_delta).numpy().astype(float)
