"""Task-reward critic for the stealth term of TIA-PGD (Eq. (3)) and for the return attack.

PPO learns a state-value function of the fee-inclusive reward, not the action-value
Q^pi_dt of Assumption 4. ``fit_q_critic`` therefore runs fitted Q evaluation (FQE) of the
deterministic policy pi on the task reward only:

    Q_{j+1}(x, a) <- r_task(x, a) + gamma (1 - done) Q_j(x', pi(x'))

on transitions collected with pi plus Gaussian action noise (so that Q sees action
variation). It is an approximation used only as the attacker's proxy; the realised reward
loss is always measured on paired rollouts (``tia.experiments.evaluation``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np

from ..envs.base import box


class QCritic:
    """MLP on (obs / obs_scale, action) -> Q. Callable on torch tensors (attacks) and
    through ``numpy`` on arrays."""

    def __init__(self, obs_dim: int, act_dim: int, obs_scale: np.ndarray, hidden: int = 64, seed: int = 0) -> None:
        import torch

        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim + act_dim, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, 1),
        )
        self.scale = torch.as_tensor(np.asarray(obs_scale, dtype=np.float32))
        self.obs_dim, self.act_dim = obs_dim, act_dim

    def __call__(self, obs, act):
        import torch

        x = torch.cat([obs / self.scale, act.reshape(*obs.shape[:-1], -1)], dim=-1)
        return self.net(x).squeeze(-1)

    def numpy(self, obs: np.ndarray, act: np.ndarray) -> float:
        import torch

        with torch.no_grad():
            return float(
                self(torch.as_tensor(np.asarray(obs, np.float32)), torch.as_tensor(np.asarray(act, np.float32)))
            )

    def state_dict(self) -> dict[str, Any]:
        return {"net": self.net.state_dict(), "scale": self.scale, "dims": (self.obs_dim, self.act_dim)}

    @classmethod
    def from_state_dict(cls, sd: dict[str, Any]) -> QCritic:
        obs_dim, act_dim = sd["dims"]
        c = cls(obs_dim, act_dim, sd["scale"].numpy())
        c.net.load_state_dict(sd["net"])
        return c


def collect_transitions(
    env_factory: Callable[[], gym.Env],
    policy: Callable[[np.ndarray], np.ndarray],
    n_episodes: int,
    noise: float,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs_l, act_l, rew_l, nxt_l, done_l = [], [], [], [], []
    for ep in range(n_episodes):
        env = env_factory()
        obs, _ = env.reset(seed=seed + ep)
        if hasattr(policy, "reset"):
            policy.reset()  # type: ignore[attr-defined]
        act = box(env.action_space)
        low, high = act.low, act.high
        done = False
        while not done:
            a = np.asarray(policy(obs), dtype=float)
            a = np.clip(a + noise * (high - low) * rng.standard_normal(a.shape), low, high)
            nxt, _, term, trunc, info = env.step(a)
            obs_l.append(obs)
            act_l.append(a)
            rew_l.append(info["task_reward"])
            nxt_l.append(nxt)
            done_l.append(float(term))
            obs, done = nxt, term or trunc
    return {
        k: np.asarray(v, dtype=np.float32)
        for k, v in dict(obs=obs_l, act=act_l, rew=rew_l, nxt=nxt_l, done=done_l).items()
    }


def fit_q_critic(
    env_factory: Callable[[], gym.Env],
    policy: Callable[[np.ndarray], np.ndarray],
    obs_scale: np.ndarray,
    gamma: float,
    n_episodes: int = 10,
    noise: float = 0.1,
    iterations: int = 20,
    epochs_per_iteration: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
) -> tuple[QCritic, dict[str, float]]:
    """Fitted Q evaluation of ``policy`` on the task reward. Returns the critic and the final
    Bellman residual (mean squared TD error on the dataset)."""
    import torch

    data = collect_transitions(env_factory, policy, n_episodes, noise, seed)
    obs_dim, act_dim = data["obs"].shape[1], data["act"].shape[1]
    critic = QCritic(obs_dim, act_dim, obs_scale, seed=seed)
    opt = torch.optim.Adam(critic.net.parameters(), lr=lr)
    O, A, R, N, D = (torch.as_tensor(data[k]) for k in ("obs", "act", "rew", "nxt", "done"))
    with torch.no_grad():
        next_act = torch.as_tensor(np.stack([np.asarray(policy(x), dtype=np.float32) for x in data["nxt"]]))
    gen = torch.Generator().manual_seed(seed)
    for _ in range(iterations):
        with torch.no_grad():
            target = R + gamma * (1.0 - D) * critic(N, next_act)
        for _ in range(epochs_per_iteration):
            perm = torch.randperm(O.shape[0], generator=gen)
            for i in range(0, O.shape[0], batch_size):
                idx = perm[i : i + batch_size]
                loss = ((critic(O[idx], A[idx]) - target[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    with torch.no_grad():
        resid = float(((critic(O, A) - (R + gamma * (1.0 - D) * critic(N, next_act))) ** 2).mean())
    return critic, {"bellman_residual": resid, "n_transitions": int(O.shape[0])}
