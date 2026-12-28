"""Turnover-inflation attacks on the observation channel.

All attackers are callables  attack(obs, prev_action, k) -> perturbed obs  with
||perturbed - obs||_inf <= eps.

TIAAlt       black box, alternating sign along a direction (Theorem A).
TIAOutward   band attack of Theorem B: push the observation away from the reset point.
TIAFiniteDiff  gradient-free signed ascent on the switching objective (any policy callable).
TIAPGD       white box PGD with the reward-loss penalty of Eq. (pgd); needs torch and a critic.
             UNTESTED in the build environment (torch was not available there).
"""
import numpy as np


class TIAAlt:
    def __init__(self, eps, direction=None):
        self.eps, self.v = eps, direction

    def reset(self):
        pass

    def __call__(self, obs, prev_action, k):
        v = np.ones_like(obs) if self.v is None else np.asarray(self.v, obs.dtype)
        return obs + ((-1.0) ** k) * self.eps * v


class TIAOutward:
    def __init__(self, eps, coord=0, center=0.0):
        self.eps, self.coord, self.center = eps, coord, center

    def reset(self):
        pass

    def __call__(self, obs, prev_action, k):
        out = np.array(obs, copy=True)
        s = 1.0 if out[self.coord] >= self.center else -1.0
        out[self.coord] += s * self.eps
        return out


class TIAFiniteDiff:
    """Maximise ||policy(obs + delta) - prev_action||_1 (minus tau if a wrapper threshold is
    given, which makes it the adaptive variant) by signed coordinate ascent with finite
    differences. Works for non-differentiable (gated or wrapped) policies."""

    def __init__(self, policy, eps, steps=8, tau=0.0, seed=0):
        self.policy, self.eps, self.steps, self.tau = policy, eps, steps, tau
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def _obj(self, obs, prev):
        return float(np.abs(np.asarray(self.policy(obs), float) - prev).sum()) - self.tau

    def __call__(self, obs, prev_action, k):
        prev = np.asarray(prev_action, float)
        best = obs + self.eps * self.rng.choice([-1.0, 1.0], size=obs.shape).astype(obs.dtype)
        best_val = self._obj(best, prev)
        for _ in range(self.steps):
            i = self.rng.integers(obs.size)
            cand = best.copy().ravel()
            cand[i] = obs.ravel()[i] + (obs.ravel()[i] - cand[i])   # flip coordinate i
            cand = cand.reshape(obs.shape)
            val = self._obj(cand, prev)
            if val > best_val:
                best, best_val = cand, val
        return best


class TIAPGD:
    """White-box PGD on  c(pi(o + delta) - prev) - lam * [Q(o, pi(o)) - Q(o, pi(o + delta))]_+ .
    actor: torch module obs -> mean action; critic: torch module (obs, action) -> value, or
    None to drop the reward term. lam is adapted by dual ascent against the budget eta."""

    def __init__(self, actor, critic, eps, steps=10, eta=0.0, dual_lr=0.05, kappa=1.0):
        self.actor, self.critic, self.eps, self.steps = actor, critic, eps, steps
        self.eta, self.dual_lr, self.kappa = eta, dual_lr, kappa
        self.lam, self.loss_acc, self.n = 1.0, 0.0, 0

    def reset(self):
        self.loss_acc, self.n = 0.0, 0

    def __call__(self, obs, prev_action, k):
        import torch
        o = torch.as_tensor(obs, dtype=torch.float32)
        prev = torch.as_tensor(prev_action, dtype=torch.float32)
        delta = (torch.rand_like(o) * 2 - 1) * self.eps
        with torch.no_grad():
            q_clean = self.critic(o, self.actor(o)) if self.critic is not None else None
        for _ in range(self.steps):
            delta.requires_grad_(True)
            a = self.actor(o + delta)
            obj = self.kappa * (a - prev).abs().sum()
            if self.critic is not None:
                obj = obj - self.lam * torch.relu(q_clean - self.critic(o, a)).sum()
            (g,) = torch.autograd.grad(obj, delta)
            delta = (delta.detach() + (self.eps / 4) * g.sign()).clamp(-self.eps, self.eps)
        if self.critic is not None:
            with torch.no_grad():
                loss = torch.relu(q_clean - self.critic(o, self.actor(o + delta))).sum().item()
            self.loss_acc, self.n = self.loss_acc + loss, self.n + 1
            self.lam = max(0.0, self.lam + self.dual_lr * (self.loss_acc / self.n - self.eta))
        return (o + delta).numpy().astype(obs.dtype)
