"""Actor-Critic architectures: Standard PPO, Spectral-Lipschitz PPO, and Impulse-Aware PPO."""

from typing import Optional
import torch
import torch.nn as nn


class ActorCriticPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_limit: float = 1.0,
        hidden: int = 64,
        lip_budget: Optional[float] = None,
        impulse_aware: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.action_limit = float(action_limit)
        self.lip_budget = lip_budget
        self.impulse_aware = impulse_aware

        self.a_fc1 = nn.Linear(obs_dim, hidden)
        self.a_fc2 = nn.Linear(hidden, hidden)
        self.a_out = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.6))

        if impulse_aware:
            self.gate_net = nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, 1),
            )
        else:
            self.gate_net = None

        self.v_net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.a_fc1(obs))
        h = torch.tanh(self.a_fc2(h))
        return self.action_limit * torch.tanh(self.a_out(h))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v_net(obs).squeeze(-1)

    def shift_logit(self, obs: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        assert self.gate_net is not None
        return self.gate_net(torch.cat([obs, a_prev], dim=-1)).squeeze(-1)

    def get_dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean = self.actor_mean(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.5)).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def act_deterministic(
        self, obs: torch.Tensor, a_prev: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        mu = self.actor_mean(obs)
        if self.impulse_aware and a_prev is not None:
            prob_shift = torch.sigmoid(self.shift_logit(obs, a_prev)).unsqueeze(-1)
            return torch.where(prob_shift > 0.5, mu, a_prev)
        return mu

    @torch.no_grad()
    def exact_lipschitz_bound(self) -> float:
        s1 = torch.linalg.matrix_norm(self.a_fc1.weight, ord=2).item()
        s2 = torch.linalg.matrix_norm(self.a_fc2.weight, ord=2).item()
        s3 = torch.linalg.matrix_norm(self.a_out.weight, ord=2).item()
        return float(self.action_limit * s1 * s2 * s3)

    @torch.no_grad()
    def project_lipschitz(self) -> None:
        if self.lip_budget is None:
            return
        per_layer_max = (self.lip_budget / self.action_limit) ** (1.0 / 3.0)
        for layer in (self.a_fc1, self.a_fc2, self.a_out):
            spec = torch.linalg.matrix_norm(layer.weight, ord=2).item()
            if spec > per_layer_max:
                layer.weight.mul_(per_layer_max / (spec + 1e-12))
