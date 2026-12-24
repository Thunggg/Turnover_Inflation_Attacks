"""Finite MDP on which Assumption 4 and Lemma 3 can be checked exactly.

States 0..S-1, actions with real values ``action_values`` (so that ``||a - a'||`` is
defined), transition tensor P[s, a, s'], reward rate r[s, a]; one step lasts dt and is
discounted by gamma = exp(-beta dt), the reward of a step is r dt (as in G, Sec. 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FiniteMDP:
    P: np.ndarray  # (S, A, S)
    r: np.ndarray  # (S, A) reward rate
    action_values: np.ndarray  # (A,)
    beta: float
    dt: float

    @property
    def gamma(self) -> float:
        return float(np.exp(-self.beta * self.dt))

    @property
    def n_states(self) -> int:
        return self.P.shape[0]

    def policy_matrix(self, policy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Transition matrix and reward vector of a deterministic policy (S,) of action ids."""
        s = np.arange(self.n_states)
        return self.P[s, policy], self.r[s, policy] * self.dt

    def value(self, policy: np.ndarray) -> np.ndarray:
        Pp, rp = self.policy_matrix(policy)
        return np.linalg.solve(np.eye(self.n_states) - self.gamma * Pp, rp)

    def q_values(self, policy: np.ndarray) -> np.ndarray:
        """Q^pi_dt(s, a): apply a for one step, then follow pi (Assumption 4)."""
        V = self.value(policy)
        return self.r * self.dt + self.gamma * self.P @ V

    def l_q(self, policy: np.ndarray) -> float:
        """Smallest l_Q with |Q(s,a) - Q(s,a')| <= l_Q dt |a - a'| (Assumption 4)."""
        Q = self.q_values(policy)
        av = self.action_values
        best = 0.0
        for i in range(len(av)):
            for j in range(i + 1, len(av)):
                ratio = np.abs(Q[:, i] - Q[:, j]) / (self.dt * abs(av[i] - av[j]))
                best = max(best, float(ratio.max()))
        return best

    def performance_difference(self, pi: np.ndarray, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Left and right side of the telescoping identity in the proof of Lemma 3, per start
        state: V^pi - V^mu and E_mu sum_k gamma^k (V^pi(x_k) - Q^pi(x_k, mu(x_k)))."""
        V_pi, V_mu = self.value(pi), self.value(mu)
        Q = self.q_values(pi)
        s = np.arange(self.n_states)
        gap = V_pi - Q[s, mu]
        P_mu, _ = self.policy_matrix(mu)
        rhs = np.linalg.solve(np.eye(self.n_states) - self.gamma * P_mu, gap)
        return V_pi - V_mu, rhs


def random_mdp(rng: np.random.Generator, n_states: int = 6, n_actions: int = 4, beta: float = 1.0,
               dt: float = 0.1) -> FiniteMDP:
    P = rng.random((n_states, n_actions, n_states))
    P /= P.sum(axis=2, keepdims=True)
    r = rng.standard_normal((n_states, n_actions))
    action_values = np.sort(rng.uniform(-1.0, 1.0, n_actions))
    return FiniteMDP(P, r, action_values, beta, dt)
