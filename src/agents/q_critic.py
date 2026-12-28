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
        self._inv_scale_np = (1.0 / np.asarray(obs_scale, dtype=np.float32)).astype(np.float32)
        self._np_layers = [m for m in self.net if isinstance(m, torch.nn.Linear)]
        self._np_versions: tuple[Any, ...] | None = None
        self._np_W: list[np.ndarray] = []
        self._np_b: list[np.ndarray] = []
        self.obs_dim, self.act_dim = obs_dim, act_dim

    def _sync_numpy_weights(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        vers = tuple((l.weight._version, l.bias._version) for l in self._np_layers)
        if vers != self._np_versions:
            self._np_W = [l.weight.detach().cpu().numpy().astype(np.float32, copy=True) for l in self._np_layers]
            self._np_b = [l.bias.detach().cpu().numpy().astype(np.float32, copy=True) for l in self._np_layers]
            self._np_versions = vers
        return self._np_W, self._np_b

    def __call__(self, obs, act):
        import torch

        x = torch.cat([obs / self.scale, act.reshape(*obs.shape[:-1], -1)], dim=-1)
        return self.net(x).squeeze(-1)

    def numpy(self, obs: np.ndarray, act: np.ndarray) -> float:
        W, b = self._sync_numpy_weights()
        x = np.concatenate([np.asarray(obs, dtype=np.float32).ravel() * self._inv_scale_np,
                            np.asarray(act, dtype=np.float32).ravel()])
        h1 = np.tanh(W[0] @ x + b[0])
        h2 = np.tanh(W[1] @ h1 + b[1])
        return float((W[2] @ h2 + b[2])[0])

    def numpy_forward_and_grad(self, obs_np: np.ndarray, act_np: np.ndarray) -> tuple[float, np.ndarray]:
        """Exact Q(obs, act) and dQ/d(act) in float32 NumPy."""
        W, b = self._sync_numpy_weights()
        o_scaled = np.asarray(obs_np, dtype=np.float32).ravel() * self._inv_scale_np
        a = np.asarray(act_np, dtype=np.float32).ravel()
        x = np.concatenate([o_scaled, a])
        h1 = np.tanh(W[0] @ x + b[0])
        h2 = np.tanh(W[1] @ h1 + b[1])
        val = float((W[2] @ h2 + b[2])[0])
        dh2 = W[2][0] * (1.0 - h2 * h2)
        dh1 = (W[1].T @ dh2) * (1.0 - h1 * h1)
        dx = W[0].T @ dh1
        return val, dx[o_scaled.size:]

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
    env = env_factory()
    try:
        act = box(env.action_space)
        low, high = act.low, act.high
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=seed + ep)
            if hasattr(policy, "reset"):
                policy.reset()  # type: ignore[attr-defined]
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
    finally:
        env.close()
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
