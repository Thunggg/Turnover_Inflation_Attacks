"""Controllers: scripted references, HyRL-style hysteresis, gated (impulse-aware) policies
and adapters around Stable-Baselines3 models."""
import numpy as np


class Linear:
    """a = clip(gain . obs). Scripted smooth reference used in the smoke test."""

    def __init__(self, gain, lo=-1.0, hi=1.0):
        self.gain, self.lo, self.hi = np.atleast_2d(np.asarray(gain, float)), lo, hi

    def __call__(self, obs):
        return np.clip(self.gain @ np.asarray(obs, float), self.lo, self.hi)


class SSPolicy:
    """(s, S) inventory policy on the normalised inventory observation."""

    def __init__(self, s, S):
        self.s, self.S = s, S

    def __call__(self, obs):
        x = float(obs[0])
        return np.array([self.S - x if x <= self.s else 0.0])


class Hysteresis:
    """HyRL-style baseline for continuous actions: hold the previous action unless the
    proposed one differs by more than a band sized from the clean noise level (no certificate,
    the band does not depend on the attack budget)."""

    def __init__(self, policy, band):
        self.policy, self.band, self.held = policy, band, None

    def reset(self):
        self.held = None

    def __call__(self, obs):
        a = np.asarray(self.policy(obs), float)
        if self.held is None or np.abs(a - self.held).sum() > self.band:
            self.held = a
        return self.held.copy()


class SB3Mean:
    """Deterministic mean action of a Stable-Baselines3 model."""

    def __init__(self, model):
        self.model = model

    def __call__(self, obs):
        a, _ = self.model.predict(obs, deterministic=True)
        return a


class GatedMean:
    """Impulse-aware PPO at evaluation time: the model was trained on GatedActionEnv, whose
    action is (gate, target). Converts its mean action into the executed action. The previous
    executed action is tracked here so the object can be used like any other controller."""

    def __init__(self, model, act_dim):
        self.model, self.act_dim, self.held = model, act_dim, None

    def reset(self):
        self.held = np.zeros(self.act_dim)

    def __call__(self, obs):
        full = np.concatenate([np.asarray(obs, np.float32), self.held.astype(np.float32)])
        a, _ = self.model.predict(full, deterministic=True)
        if a[0] > 0.0:                       # shift
            self.held = np.asarray(a[1:], float)
        return self.held.copy()
