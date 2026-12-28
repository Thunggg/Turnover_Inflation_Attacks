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

from ..methods.dead_zone import action_distance, interval_gap
from ..methods.lipschitz import ibp_output_box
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
        spec = target.ibp_spec
        if spec is not None and target.ibp_radius is not None:
            self._ibp_rad = np.asarray(target.ibp_radius, dtype=float)
            self._ibp_in_sc = None if spec.input_scale is None else np.asarray(spec.input_scale, dtype=float)
            self._ibp_w = [np.asarray(w, dtype=float) for w in spec.weights]
            self._ibp_aw = [np.abs(w) for w in self._ibp_w]
            self._ibp_b = [np.asarray(bi, dtype=float) for bi in spec.biases]
            self._ibp_is_relu = spec.activation == "relu"
            self._ibp_alow = None if spec.action_low is None else np.asarray(spec.action_low, dtype=float)
            self._ibp_ahigh = None if spec.action_high is None else np.asarray(spec.action_high, dtype=float)
            self._ibp_out_dim = int(spec.out_dim)
        else:
            self._ibp_rad = None

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._v = None

    def _dist(self, a: np.ndarray, b: np.ndarray) -> float:
        return action_distance(a, b, self.target.action_norm)

    def _proposal(self, x: np.ndarray) -> np.ndarray:
        p = np.asarray(self.target.policy(x), dtype=float).ravel()
        return p[1:] if self.target.gated else p

    def _ibp_box(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        spec = self.target.ibp_spec
        rad = np.asarray(self.target.ibp_radius, dtype=float)
        return ibp_output_box(spec, x - rad, x + rad)

    def _ibp_score(self, lo: np.ndarray, hi: np.ndarray, held_lo: np.ndarray, held_hi: np.ndarray) -> float:
        gap = interval_gap(lo, hi, held_lo, held_hi, self.target.action_norm)
        if gap > 0.0:
            return gap
        return float(np.max(np.maximum(lo - held_hi, held_lo - hi)))

    def _search_corner_ibp(
        self, obs: np.ndarray, held_lo: np.ndarray, held_hi: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        idx = np.flatnonzero(b.ravel() > 0)
        signs = self.rng.choice([-1.0, 1.0], size=obs.shape)
        best = obs + signs * b
        lo, hi = self._ibp_box(best)
        best_v = self._ibp_score(lo, hi, held_lo, held_hi)
        for _ in range(self.search_steps if idx.size else 0):
            i = int(idx[self.rng.integers(idx.size)])
            cs: np.ndarray = signs.copy().ravel()
            cs[i] = -cs[i]
            cs = cs.reshape(obs.shape)
            cand = obs + cs * b
            lo_c, hi_c = self._ibp_box(cand)
            v = self._ibp_score(lo_c, hi_c, held_lo, held_hi)
            if v > best_v:
                best, best_v, signs = cand, v, cs
        return best

    def _pgd_ibp_candidates(
        self, obs: np.ndarray, held_lo: np.ndarray, held_hi: np.ndarray, b: np.ndarray
    ) -> list[np.ndarray]:
        rad = self._ibp_rad
        assert rad is not None
        in_sc = self._ibp_in_sc
        weights, abs_weights, biases = self._ibp_w, self._ibp_aw, self._ibp_b
        is_relu = self._ibp_is_relu
        alow, ahigh = self._ibp_alow, self._ibp_ahigh
        step_size = 0.4 * b
        n_layers = len(weights)
        modes = ("up", "down") if self._ibp_out_dim == 1 else ("up", "down", "max")

        out: list[np.ndarray] = []
        for mode in modes:
            delta = np.zeros_like(obs, dtype=float)
            for _ in range(5):
                x = obs + delta
                lo = (x - rad) / in_sc if in_sc is not None else (x - rad)
                hi = (x + rad) / in_sc if in_sc is not None else (x + rad)
                caches = []
                for li in range(n_layers):
                    W, aW, bi = weights[li], abs_weights[li], biases[li]
                    c = W @ ((lo + hi) * 0.5) + bi
                    r = aW @ ((hi - lo) * 0.5)
                    lo_pre, hi_pre = c - r, c + r
                    if li < n_layers - 1:
                        if is_relu:
                            lo_a = np.maximum(0.0, lo_pre)
                            hi_a = np.maximum(0.0, hi_pre)
                        else:
                            lo_a = np.tanh(lo_pre)
                            hi_a = np.tanh(hi_pre)
                        caches.append((W, aW, lo_a, hi_a))
                        lo, hi = lo_a, hi_a
                    else:
                        caches.append((W, aW, lo_pre, hi_pre))
                        lo, hi = lo_pre, hi_pre
                lo_c = np.clip(lo, alow, ahigh) if alow is not None else lo
                hi_c = np.clip(hi, alow, ahigh) if ahigh is not None else hi
                if mode == "up":
                    glo = np.ones_like(lo)
                    ghi = np.zeros_like(hi)
                elif mode == "down":
                    glo = np.zeros_like(lo)
                    ghi = -np.ones_like(hi)
                else:
                    up_m = (lo_c - held_hi) >= (held_lo - hi_c)
                    glo = up_m.astype(float)
                    ghi = -(~up_m).astype(float)
                if alow is not None and ahigh is not None:
                    glo = glo * ((lo >= alow) & (lo <= ahigh))
                    ghi = ghi * ((hi >= alow) & (hi <= ahigh))
                for li in range(n_layers - 1, -1, -1):
                    W, aW, lo_a, hi_a = caches[li]
                    if li < n_layers - 1:
                        if is_relu:
                            glo = glo * (lo_a > 0.0)
                            ghi = ghi * (hi_a > 0.0)
                        else:
                            glo = glo * (1.0 - lo_a * lo_a)
                            ghi = ghi * (1.0 - hi_a * hi_a)
                    gc = 0.5 * (glo + ghi)
                    gr = 0.5 * (ghi - glo)
                    g_sum = W.T @ gc
                    g_diff = aW.T @ gr
                    glo = g_sum - g_diff
                    ghi = g_sum + g_diff
                gx = glo + ghi
                if in_sc is not None:
                    gx = gx / in_sc
                delta = np.clip(delta + step_size * np.sign(gx), -b, b)
            out.append((obs + delta).astype(float))
        return out

    def _plan_ibp(
        self,
        boxes: list[tuple[np.ndarray, np.ndarray]],
        held_lo: np.ndarray,
        held_hi: np.ndarray,
        depth: int,
    ) -> tuple[int, float]:
        mu_a = self.target.tau
        best_i, best_val = 0, -np.inf
        for i, (lo, hi) in enumerate(boxes):
            gap = interval_gap(lo, hi, held_lo, held_hi, self.target.action_norm)
            switch = gap > mu_a
            score = self._ibp_score(lo, hi, held_lo, held_hi)
            if depth <= 1 or not switch:
                val = (1.0 if switch else 0.0) + 1e-3 * score
            else:
                _, nxt = self._plan_ibp(boxes, lo, hi, depth - 1)
                val = 1.0 + nxt
            if val > best_val:
                best_i, best_val = i, val
        return best_i, best_val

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
        if self.target.ibp_spec is not None and self.target.held_box is not None:
            box = self.target.held_box()
            if box is not None:
                held_lo, held_hi = box
                b = self.bound(obs)
                if self._v is None:
                    self._v = sensitive_direction(lambda x: self._proposal(x), obs, b)
                cands = [
                    obs.copy(),
                    obs + b * self._v,
                    obs - b * self._v,
                    self._search_corner_ibp(obs, held_lo, held_hi, b),
                    *self._pgd_ibp_candidates(obs, held_lo, held_hi, b),
                ]
                boxes = [self._ibp_box(c) for c in cands]
                i, _ = self._plan_ibp(boxes, held_lo, held_hi, self.horizon)
                return cands[i]
        held = self.target.held() if self.target.held is not None else None
        held = np.asarray(held_action if held is None else held, dtype=float).ravel()
        cands = self._candidates(obs, held)
        props = [self._proposal(c) for c in cands]
        i, _ = self._plan(cands, props, held, self.horizon)
        return cands[i]
