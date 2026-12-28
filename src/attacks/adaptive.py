"""TIA-Adaptive (Sec. 5.1, RQ4): the wrapper-aware attacker.

It knows the dead-zone threshold tau, the Lipschitz bound and the held action
(``ThreatModel.knows_defense``). The switching term of Eq. (3) is replaced by
``||pi(x_k + delta) - a_bar_{k-1}|| - tau`` and the attacker plans over a short horizon
so that it can first move the held action to a favourable point:

* candidates: no perturbation, +- eps along the most sensitive direction, and the corner
  found by signed coordinate search that maximises the distance to the held action (plus
  a PGD candidate when a differentiable actor is available);
* horizon 1: pick the candidate with the largest distance (switch if possible);
* horizon >= 2: among candidates that switch now, pick the one whose new held action
  leaves the largest achievable distance at the next step, assuming the true state does
  not move between the two steps (the attacker has no plant model); recursion for longer
  horizons.

Against a controller without a dead zone (tau = 0) it reduces to maximising the change.
The pathwise certificate of Theorem 3(i) holds against it for any budget <= eps.
"""

from __future__ import annotations

import numpy as np

from ..methods.dead_zone import action_distance
from ..threat_model import ThreatModel
from .base import Attack, TargetView, sensitive_direction


class AdaptiveTIA(Attack):
    name = "tia_adaptive"

    def __init__(
        self,
        threat_model: ThreatModel,
        target: TargetView,
        horizon: int = 2,
        search_steps: int = 16,
        seed: int | None = None,
    ) -> None:
        super().__init__(threat_model, seed)
        self.target, self.horizon, self.search_steps = target, max(1, horizon), search_steps
        self._v: np.ndarray | None = None

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._v = None

    def _dist(self, a: np.ndarray, b: np.ndarray) -> float:
        return action_distance(a, b, self.target.action_norm)

    def _proposal(self, x: np.ndarray) -> np.ndarray:
        p = np.asarray(self.target.policy(x), dtype=float).ravel()
        return p[1:] if self.target.gated else p

    def _search_corner(self, obs: np.ndarray, held: np.ndarray, b: np.ndarray) -> np.ndarray:
        idx = np.flatnonzero(b.ravel() > 0)
        signs = self.rng.choice([-1.0, 1.0], size=obs.shape)
        best = obs + signs * b
        best_v = self._dist(self._proposal(best), held)
        for _ in range(self.search_steps if idx.size else 0):
            i = int(idx[self.rng.integers(idx.size)])
            cs: np.ndarray = signs.copy().ravel()
            cs[i] = -cs[i]
            cs = cs.reshape(obs.shape)
            cand = obs + cs * b
            v = self._dist(self._proposal(cand), held)
            if v > best_v:
                best, best_v, signs = cand, v, cs
        return best

    def _pgd_candidate(self, obs: np.ndarray, held: np.ndarray, b: np.ndarray) -> np.ndarray | None:
        actor = self.target.torch_actor
        if actor is None:
            return None
        if getattr(actor, "fast_numpy_supported", False):
            bt = np.asarray(b, dtype=np.float32)
            o = np.asarray(obs, dtype=np.float32)
            h = np.asarray(held, dtype=np.float32).ravel()
            delta = np.zeros_like(o)
            step_size = np.float32(0.25) * bt
            gated = self.target.gated
            for _ in range(10):
                prop, cache = actor.numpy_forward_cache(o + delta)
                if gated:
                    d_prop = np.zeros_like(prop)
                    d_prop[1:] = np.sign(prop[1:] - h).astype(np.float32)
                else:
                    d_prop = np.sign(prop - h).astype(np.float32)
                g = actor.numpy_backward(d_prop, cache)
                delta = np.clip(delta + step_size * np.sign(g), -bt, bt)
            return (o + delta).astype(float)

        import torch

        bt = torch.as_tensor(b, dtype=torch.float32)
        o = torch.as_tensor(obs, dtype=torch.float32)
        h = torch.as_tensor(held, dtype=torch.float32).reshape(-1)
        delta = torch.zeros_like(o)
        for _ in range(10):
            delta = delta.detach().requires_grad_(True)
            prop = actor(o + delta)
            prop = prop[..., 1:] if self.target.gated else prop
            (g,) = torch.autograd.grad((prop - h).abs().sum(), delta)
            delta = torch.maximum(torch.minimum(delta.detach() + 0.25 * bt * torch.sign(g), bt), -bt)
        return (o + delta).numpy().astype(float)

    def _candidates(self, obs: np.ndarray, held: np.ndarray) -> list[np.ndarray]:
        b = self.bound(obs)
        if self._v is None:
            self._v = sensitive_direction(lambda x: self._proposal(x), obs, b)
        cands = [obs.copy(), obs + b * self._v, obs - b * self._v, self._search_corner(obs, held, b)]
        pgd = self._pgd_candidate(obs, held, b)
        if pgd is not None:
            cands.append(pgd)
        return cands

    def _plan(
        self, cands: list[np.ndarray], props: list[np.ndarray], held: np.ndarray, depth: int
    ) -> tuple[int, float]:
        """Return (index of best candidate, value). Value counts switches over ``depth``
        steps with ties broken by the final distance to the held action."""
        tau = self.target.tau
        best_i, best_val = 0, -np.inf
        for i, p in enumerate(props):
            dist = self._dist(p, held)
            switch = dist > tau
            if depth <= 1 or not switch:
                val = (1.0 if switch else 0.0) + 1e-3 * dist
            else:
                _, nxt = self._plan(cands, props, p, depth - 1)
                val = 1.0 + nxt
            if val > best_val:
                best_i, best_val = i, val
        return best_i, best_val

    def perturb(self, obs: np.ndarray, held_action: np.ndarray, k: int) -> np.ndarray:
        held = self.target.held() if self.target.held is not None else None
        held = np.asarray(held_action if held is None else held, dtype=float).ravel()
        cands = self._candidates(obs, held)
        props = [self._proposal(c) for c in cands]
        i, _ = self._plan(cands, props, held, self.horizon)
        return cands[i]
