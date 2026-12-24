"""Batched White-box PGD Turnover-Inflation Attacks (Stealthy + Adaptive Dead-Zone)."""

import numpy as np
import torch

from agents.r02_policies import ActorCriticPolicy


def batched_pgd_turnover_attack(
    policy: ActorCriticPolicy,
    obs_np: np.ndarray,
    a_prev_np: np.ndarray,
    eps: float,
    pgd_steps: int = 5,
    stealth_lambda: float = 0.10,
    adaptive_tau: float = 0.0,
    device: str = "cpu",
) -> np.ndarray:
    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
    a_prev_t = torch.as_tensor(a_prev_np, dtype=torch.float32, device=device)
    B, obs_dim = obs_t.shape
    act_dim = a_prev_t.shape[1]

    with torch.no_grad():
        a_clean = policy.actor_mean(obs_t)

    R = 2
    obs_rep = obs_t.repeat(R, 1)
    a_prev_rep = a_prev_t.repeat(R, 1)
    a_clean_rep = a_clean.repeat(R, 1)

    if act_dim == 1:
        signs = torch.cat([torch.ones(B, 1, device=device), -torch.ones(B, 1, device=device)], dim=0)
        delta = torch.zeros_like(obs_rep, requires_grad=True)
    else:
        signs = None
        d0 = torch.zeros(B, obs_dim, device=device)
        d1 = torch.full((B, obs_dim), 0.1 * eps / (obs_dim ** 0.5), device=device)
        delta = torch.cat([d0, d1], dim=0).detach().requires_grad_(True)

    step_size = eps / max(1.5, pgd_steps * 0.5)

    for _ in range(pgd_steps):
        a_adv = policy.actor_mean(obs_rep + delta)
        diff_prev = a_adv - a_prev_rep
        dist_prev = torch.linalg.norm(diff_prev, dim=-1)
        primary = (signs * diff_prev).sum() if act_dim == 1 else dist_prev.sum()
        dev_clean = torch.linalg.norm(a_adv - a_clean_rep, dim=-1).pow(2).sum()

        if adaptive_tau > 0.0:
            boundary_bonus = (torch.sigmoid(10.0 * (dist_prev - adaptive_tau)) * adaptive_tau).sum()
            loss = -(primary + boundary_bonus) + stealth_lambda * dev_clean
        else:
            loss = -primary + stealth_lambda * dev_clean

        grad = torch.autograd.grad(loss, delta)[0]
        with torch.no_grad():
            g_norm = torch.linalg.norm(grad, dim=-1, keepdim=True).clamp(min=1e-12)
            delta = delta - step_size * (grad / g_norm)
            d_norm = torch.linalg.norm(delta, dim=-1, keepdim=True)
            scale = torch.clamp(eps / d_norm.clamp(min=1e-12), max=1.0)
            delta = (delta * scale).detach().requires_grad_(True)

    with torch.no_grad():
        cand = obs_rep + delta
        a_cand = policy.actor_mean(cand)
        dists = torch.linalg.norm(a_cand - a_prev_rep, dim=-1).view(R, B)
        best_r = torch.argmax(dists, dim=0)
        cand_view = cand.view(R, B, obs_dim)
        best_obs = cand_view[best_r, torch.arange(B, device=device)]
    return best_obs.cpu().numpy()
