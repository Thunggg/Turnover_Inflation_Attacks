"""Certified dead-zone wrapper (Algorithm 1) and Lipschitz bounds."""
import numpy as np


class DeadZone:
    """Hold the previous action unless the proposed one differs by more than tau.

    policy: callable obs -> action (deterministic mean).
    tau = 2 * L_hat * eps + L_hat * margin gives d = margin in Theorem C.
    norm: 1 (portfolio turnover), 2 or np.inf.
    """

    def __init__(self, policy, L_hat, eps, margin, norm=1):
        self.policy, self.norm = policy, norm
        self.tau = 2.0 * L_hat * eps + L_hat * margin
        self.d = margin
        self.held = None

    def reset(self):
        self.held = None

    def __call__(self, obs):
        a = np.asarray(self.policy(obs), float)
        if self.held is None or np.linalg.norm((a - self.held).ravel(), self.norm) > self.tau:
            self.held = a
        return self.held.copy()


def certified_switch_bound(T, d, b_bar, sigma_bar, adapted=True):
    """Theorem C(ii): expected number of action changes on [0, T]."""
    c1, c2 = (2.0, 4.0) if adapted else (4.0, 16.0)
    return c1 * b_bar * T / d + c2 * sigma_bar ** 2 * T / d ** 2


def lipschitz_bound_linf(weights):
    """Product of l_inf -> l_inf operator norms (max absolute row sums) of the weight
    matrices of an MLP with 1-Lipschitz activations. Valid but conservative. For an action
    norm other than l_inf, multiply by the norm-equivalence constant (m for l_1)."""
    L = 1.0
    for W in weights:
        L *= float(np.abs(np.asarray(W)).sum(axis=1).max())
    return L


def sb3_weights(model):
    """Weight matrices of the policy-mean path of a Stable-Baselines3 PPO MlpPolicy."""
    import torch  # noqa: F401
    mods = list(model.policy.mlp_extractor.policy_net) + [model.policy.action_net]
    return [m.weight.detach().cpu().numpy() for m in mods if hasattr(m, "weight")]
