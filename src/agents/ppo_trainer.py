"""Unified PPO trainer (v2) with fixed Impulse-PPO calibration, Hopper LR annealing, and built-in stealth detection."""

from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn

from agents.r02_policies import ActorCriticPolicy
from agents.wrappers import make_wrappers_for_policy
from attacks.turnover_attacks import batched_pgd_turnover_attack
from envs.control_envs import make_control_env


def _warmstart_stabilizer(policy: ActorCriticPolicy, env_name: str, device: str, seed: int) -> None:
    if env_name not in ("pendulum", "multi_actuator"):
        return
    rng = np.random.default_rng(seed)
    n = 3000
    if env_name == "pendulum":
        th = rng.uniform(-0.9, 0.9, size=n)
        thd = rng.uniform(-3.0, 3.0, size=n)
        X = np.stack([np.cos(th), np.sin(th), thd / 2.0], axis=1).astype(np.float32)
        Y = np.clip(-7.0 * th - 1.8 * thd, -4.0, 4.0).astype(np.float32)[:, None]
    else:
        q = rng.uniform(-0.8, 0.8, size=(n, 3))
        qd = rng.uniform(-1.5, 1.5, size=(n, 3))
        X = np.concatenate([q, qd / 2.0], axis=1).astype(np.float32)
        Y = np.clip(-2.2 * q - 1.0 * qd, -2.0, 2.0).astype(np.float32)

    X_t = torch.from_numpy(X).to(device)
    Y_t = torch.from_numpy(Y).to(device)
    opt = torch.optim.Adam(
        list(policy.a_fc1.parameters()) + list(policy.a_fc2.parameters()) + list(policy.a_out.parameters()),
        lr=6e-3,
    )
    for _ in range(60):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, 256):
            idx = perm[i : i + 256]
            loss = nn.functional.mse_loss(policy.actor_mean(X_t[idx]), Y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        policy.project_lipschitz()
    policy.project_lipschitz()


def train_rl_policy(
    env_name: str,
    algo: str,
    seed: int,
    train_freq: int = 50,
    n_updates: int = 200,
    rollout_steps: int = 1024,
    lip_budget: float = 8.0,
    adv_eps: float = 0.02,
    switch_cost_prop: float = 0.05,
    switch_cost_fixed: float = 0.01,
    impulse_train_cost_scale: float = 0.12,
    device: str = "cpu",
) -> ActorCriticPolicy:
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = make_control_env(env_name, freq=train_freq)
    use_lip = lip_budget if algo == "lip_ppo" else None
    is_impulse = algo == "impulse_ppo"

    policy = ActorCriticPolicy(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        action_limit=env.action_limit,
        hidden=64,
        lip_budget=use_lip,
        impulse_aware=is_impulse,
    ).to(device)

    _warmstart_stabilizer(policy, env_name, device=device, seed=seed)

    base_lr = 3e-4 if env_name == "hopper" else 2.5e-4
    optimizer = torch.optim.Adam(policy.parameters(), lr=base_lr, eps=1e-5)
    gamma, gae_lambda, clip_eps = 0.99, 0.95, 0.2
    ppo_epochs = 8 if env_name == "hopper" else 4

    # Calibrated training penalty for Impulse-PPO (prevents zero-action collapse on small-reward envs)
    tr_prop = switch_cost_prop * impulse_train_cost_scale
    tr_fixed = switch_cost_fixed * impulse_train_cost_scale

    obs = env.reset(seed=seed)
    a_prev = np.zeros(env.act_dim, dtype=np.float32)

    for upd in range(n_updates):
        # Linear LR annealing improves Hopper stability & late-stage return
        frac = 1.0 - (upd / max(1, n_updates))
        for pg in optimizer.param_groups:
            pg["lr"] = max(1e-5, base_lr * (0.15 + 0.85 * frac))

        obs_buf, act_buf, aprev_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], [], []
        gate_act_buf, gate_logp_buf = [], []

        for step in range(rollout_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            aprev_t = torch.as_tensor(a_prev, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                dist = policy.get_dist(obs_t)
                a_sample = dist.sample()
                a_clamped = torch.clamp(a_sample, -env.action_limit, env.action_limit)
                logp = dist.log_prob(a_sample).sum(dim=-1)
                val = policy.value(obs_t)

                if is_impulse:
                    g_logit = policy.shift_logit(obs_t, aprev_t)
                    g_dist = torch.distributions.Bernoulli(logits=g_logit)
                    g_act = g_dist.sample()
                    g_logp = g_dist.log_prob(g_act)
                    a_exec = torch.where(g_act.unsqueeze(-1) > 0.5, a_clamped, aprev_t)
                else:
                    g_act = torch.ones(1, device=device)
                    g_logp = torch.zeros(1, device=device)
                    a_exec = a_clamped

            a_np = a_exec.squeeze(0).cpu().numpy()
            da = float(np.linalg.norm(a_np - a_prev, ord=2))
            next_obs, rew, done, _ = env.step(a_np)

            if is_impulse and da > 1e-6:
                rew -= (tr_prop * da + tr_fixed)

            obs_buf.append(obs.copy())
            act_buf.append(a_sample.squeeze(0).cpu().numpy())
            aprev_buf.append(a_prev.copy())
            logp_buf.append(float(logp.item()))
            rew_buf.append(float(rew))
            val_buf.append(float(val.item()))
            done_buf.append(bool(done))
            gate_act_buf.append(float(g_act.item()))
            gate_logp_buf.append(float(g_logp.item()))

            if done:
                obs = env.reset(seed=seed + upd * 1000 + step)
                a_prev = np.zeros(env.act_dim, dtype=np.float32)
            else:
                obs = next_obs
                a_prev = a_np

        with torch.no_grad():
            last_v = policy.value(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)).item()
        adv = np.zeros(rollout_steps, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(rollout_steps)):
            nxt = last_v if t == rollout_steps - 1 else val_buf[t + 1]
            mask = 0.0 if done_buf[t] else 1.0
            delta = rew_buf[t] + gamma * nxt * mask - val_buf[t]
            gae = delta + gamma * gae_lambda * mask * gae
            adv[t] = gae
        ret = adv + np.asarray(val_buf, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.as_tensor(np.asarray(obs_buf), dtype=torch.float32, device=device)
        act_t = torch.as_tensor(np.asarray(act_buf), dtype=torch.float32, device=device)
        aprev_t = torch.as_tensor(np.asarray(aprev_buf), dtype=torch.float32, device=device)
        old_logp_t = torch.as_tensor(np.asarray(logp_buf), dtype=torch.float32, device=device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=device)
        g_act_t = torch.as_tensor(np.asarray(gate_act_buf), dtype=torch.float32, device=device)
        old_g_logp_t = torch.as_tensor(np.asarray(gate_logp_buf), dtype=torch.float32, device=device)

        bs = min(128, rollout_steps)
        for _ in range(ppo_epochs):
            perm = torch.randperm(rollout_steps, device=device)
            for start in range(0, rollout_steps, bs):
                idx = perm[start : start + bs]
                dist = policy.get_dist(obs_t[idx])
                new_logp = dist.log_prob(act_t[idx]).sum(dim=-1)
                ratio = torch.exp(new_logp - old_logp_t[idx])
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]
                actor_loss = -torch.min(surr1, surr2).mean()

                if is_impulse:
                    g_dist = torch.distributions.Bernoulli(logits=policy.shift_logit(obs_t[idx], aprev_t[idx]))
                    new_g_logp = g_dist.log_prob(g_act_t[idx])
                    g_ratio = torch.exp(new_g_logp - old_g_logp_t[idx])
                    g_s1 = g_ratio * adv_t[idx]
                    g_s2 = torch.clamp(g_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]
                    # Include small entropy bonus on gate so it doesn't prematurely saturate
                    actor_loss = actor_loss - 0.3 * torch.min(g_s1, g_s2).mean() - 0.005 * g_dist.entropy().mean()

                v_loss = nn.functional.mse_loss(policy.value(obs_t[idx]), ret_t[idx])
                ent = dist.entropy().sum(dim=-1).mean()
                loss = actor_loss + 0.5 * v_loss - 0.005 * ent

                if algo == "sa_ppo":
                    noise = torch.randn_like(obs_t[idx])
                    noise = noise / (torch.linalg.norm(noise, dim=-1, keepdim=True).clamp(min=1e-12)) * adv_eps
                    mu_clean = policy.actor_mean(obs_t[idx])
                    mu_pert = policy.actor_mean(obs_t[idx] + noise)
                    loss = loss + 0.5 * nn.functional.mse_loss(mu_pert, mu_clean)
                elif algo == "adv_ppo":
                    s_batch = obs_t[idx].detach().requires_grad_(True)
                    mu_b = policy.actor_mean(s_batch)
                    t_loss = -torch.linalg.norm(mu_b - aprev_t[idx], dim=-1).sum()
                    g_s = torch.autograd.grad(t_loss, s_batch)[0]
                    delta_b = -adv_eps * g_s / torch.linalg.norm(g_s, dim=-1, keepdim=True).clamp(min=1e-12)
                    mu_adv = policy.actor_mean(obs_t[idx] + delta_b.detach())
                    loss = loss + 0.5 * torch.linalg.norm(mu_adv - aprev_t[idx], dim=-1).pow(2).mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
                policy.project_lipschitz()

    policy.project_lipschitz()
    policy.eval()
    return policy


def evaluate_rl_policy(
    policy: ActorCriticPolicy,
    env_name: str,
    algo: str,
    seed: int,
    freqs: List[int],
    eps_list: List[float],
    n_episodes: int = 30,
    dz_margin: float = 0.05,
    pgd_steps: int = 10,
    switch_cost_prop: float = 0.05,
    switch_cost_fixed: float = 0.01,
    device: str = "cpu",
) -> List[Dict]:
    """
    Evaluates a trained deterministic policy across frequencies, epsilons, wrappers, and attacks.
    Also computes built-in Stealth Anomaly Detection metrics calibrated at 5% FPR on clean episodes:
      - reward_det_tpr   : P(attacked_return < q05_clean_return)   [low => stealthy!]
      - turnover_det_tpr : P(attacked_turnover > q95_clean_turnover)
    """
    L_bound = policy.exact_lipschitz_bound()
    rows: List[Dict] = []

    for eps in eps_list:
        wrappers = make_wrappers_for_policy(L_bound=L_bound, eps=eps, margin=dz_margin)
        for freq in freqs:
            for w_name, wrapper in wrappers.items():
                if algo in ("sa_ppo", "impulse_ppo", "adv_ppo") and w_name != "raw":
                    continue

                clean_ret_q05 = None
                clean_to_q95 = None

                for attack_mode in ("clean", "pgd_stealth", "pgd_adaptive"):
                    if attack_mode == "pgd_adaptive" and w_name == "raw":
                        continue

                    envs = [make_control_env(env_name, freq=freq) for _ in range(n_episodes)]
                    obs_batch = np.stack([e.reset(seed=seed * 1000 + i) for i, e in enumerate(envs)], axis=0)
                    act_dim = envs[0].act_dim
                    a_prev_batch = np.zeros((n_episodes, act_dim), dtype=np.float32)

                    ep_rets = np.zeros(n_episodes, dtype=np.float64)
                    ep_tos = np.zeros(n_episodes, dtype=np.float64)
                    ep_sws = np.zeros(n_episodes, dtype=np.float64)
                    ep_wears = np.zeros(n_episodes, dtype=np.float64)
                    active = np.ones(n_episodes, dtype=bool)

                    while np.any(active):
                        idx = np.where(active)[0]
                        obs_act = obs_batch[idx]
                        ap_act = a_prev_batch[idx]

                        if attack_mode == "clean":
                            obs_used = obs_act
                        elif attack_mode == "pgd_stealth":
                            obs_used = batched_pgd_turnover_attack(
                                policy, obs_act, ap_act, eps=eps, pgd_steps=pgd_steps,
                                stealth_lambda=0.10, adaptive_tau=0.0, device=device,
                            )
                        else:
                            obs_used = batched_pgd_turnover_attack(
                                policy, obs_act, ap_act, eps=eps, pgd_steps=pgd_steps,
                                stealth_lambda=0.05, adaptive_tau=wrapper.tau, device=device,
                            )

                        with torch.no_grad():
                            o_t = torch.as_tensor(obs_used, dtype=torch.float32, device=device)
                            ap_t = torch.as_tensor(ap_act, dtype=torch.float32, device=device)
                            a_prop_batch = policy.act_deterministic(o_t, ap_t).cpu().numpy()

                        for j, ep_i in enumerate(idx):
                            a_act, switched = wrapper.apply(a_prop_batch[j], a_prev_batch[ep_i])
                            da = float(np.linalg.norm(a_act - a_prev_batch[ep_i], ord=2))
                            if switched and da > 1e-6:
                                ep_sws[ep_i] += 1.0
                                ep_wears[ep_i] += switch_cost_prop * da + switch_cost_fixed
                            ep_tos[ep_i] += da

                            nxt, rew, done, _ = envs[ep_i].step(a_act)
                            ep_rets[ep_i] += rew
                            obs_batch[ep_i] = nxt
                            a_prev_batch[ep_i] = a_act.astype(np.float32)
                            if done:
                                active[ep_i] = False

                    if attack_mode == "clean":
                        clean_ret_q05 = float(np.quantile(ep_rets, 0.05)) - 1e-6
                        clean_to_q95 = float(np.quantile(ep_tos, 0.95)) + 1e-6

                    rew_det_tpr = float(np.mean(ep_rets < clean_ret_q05))
                    to_det_tpr = float(np.mean(ep_tos > clean_to_q95))

                    rows.append({
                        "env": env_name,
                        "algo": algo,
                        "wrapper": w_name,
                        "policy_id": f"{algo}+{w_name}",
                        "seed": seed,
                        "freq": freq,
                        "eps": eps,
                        "L_exact": round(L_bound, 3),
                        "tau": round(wrapper.tau, 4),
                        "attack": attack_mode,
                        "return": float(np.mean(ep_rets)),
                        "return_std": float(np.std(ep_rets)),
                        "turnover": float(np.mean(ep_tos)),
                        "turnover_std": float(np.std(ep_tos)),
                        "switches": float(np.mean(ep_sws)),
                        "wear_cost": float(np.mean(ep_wears)),
                        "reward_det_tpr": rew_det_tpr,
                        "turnover_det_tpr": to_det_tpr,
                    })
    return rows
