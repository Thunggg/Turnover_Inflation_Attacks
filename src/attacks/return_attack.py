"""Return-minimising critic attack (reference attack of Sec. 8.1, in the style of the
critic attacks of Pattanaik et al. and Zhang et al.): choose delta to minimise
``Q(x_k, pi(x_k + delta))`` within the same budget. Torch PGD when a differentiable actor
and critic exist, signed coordinate search on a numpy critic otherwise."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..threat_model import ThreatModel
from .base import Attack, TargetView


class ReturnAttack(Attack):
    name = "return_attack"

    def __init__(self, threat_model: ThreatModel, target: TargetView, critic: Any = None, critic_np: Any = None,
                 steps: int = 10, step_frac: float = 0.25, seed: int | None = None) -> None:
        super().__init__(threat_model, seed)
        if critic is None and critic_np is None:
            raise ValueError("the return attack needs a critic")
        self.target, self.critic, self.critic_np = target, critic, critic_np
        self.steps, self.step_frac = steps, step_frac

    def _executed_np(self, prop: np.ndarray, held: np.ndarray) -> np.ndarray:
        p = np.asarray(prop, dtype=float).ravel()
        if not self.target.gated:
            return p
        return p[1:] if p[0] > 0 else held.ravel()

    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        b = self.bound(obs)
        if self.critic is not None and self.target.torch_actor is not None and not self.target.gated:
            actor = self.target.torch_actor
            if getattr(actor, "fast_numpy_supported", False) and hasattr(self.critic, "numpy_forward_and_grad"):
                o = np.asarray(obs, dtype=np.float32)
                bt = np.asarray(b, dtype=np.float32)
                delta = self.rng.uniform(-1.0, 1.0, size=obs.shape).astype(np.float32) * bt
                step_size = np.float32(self.step_frac) * bt
                for _ in range(self.steps):
                    prop, cache = actor.numpy_forward_cache(o + delta)
                    _, dq_dprop = self.critic.numpy_forward_and_grad(o, prop)
                    g = actor.numpy_backward(dq_dprop, cache)
                    delta = np.clip(delta - step_size * np.sign(g), -bt, bt)
                return (o + delta).astype(float)

            import torch

            o = torch.as_tensor(obs, dtype=torch.float32)
            bt = torch.as_tensor(b, dtype=torch.float32)
            delta = torch.as_tensor(self.rng.uniform(-1, 1, size=obs.shape), dtype=torch.float32) * bt
            for _ in range(self.steps):
                delta = delta.detach().requires_grad_(True)
                q = self.critic(o, self.target.torch_actor(o + delta)).sum()
                (g,) = torch.autograd.grad(q, delta)
                delta = torch.maximum(torch.minimum(delta.detach() - self.step_frac * bt * torch.sign(g), bt), -bt)
            return (o + delta).numpy().astype(float)
        critic_np = self.critic_np
        assert critic_np is not None, "numpy critic required for non-differentiable targets"
        idx = np.flatnonzero(b.ravel() > 0)
        signs = self.rng.choice([-1.0, 1.0], size=obs.shape)

        def value(s: np.ndarray) -> float:
            return float(critic_np(obs, self._executed_np(self.target.policy(obs + s * b), held_action)))

        best_v = value(signs)
        for _ in range(4 * self.steps if idx.size else 0):
            i = int(idx[self.rng.integers(idx.size)])
            cs: np.ndarray = signs.copy().ravel()
            cs[i] = -cs[i]
            cs = cs.reshape(obs.shape)
            v = value(cs)
            if v < best_v:
                signs, best_v = cs, v
        return obs + signs * b
