"""Environment 3: Hawkes / Avellaneda-Stoikov Market Making with a Strict Fee Budget."""

import math
from typing import Dict, List
import numpy as np


def run_market_making_experiment(
    freqs: List[int] = [25, 50, 100, 200, 400],
    n_episodes: int = 60,
    T: float = 1.0,
    eps: float = 0.05,
    fee_budget: float = 0.25,
    prop_fee: float = 0.004,
    fixed_fee: float = 0.0006,
    hawkes_n: float = 0.6,
    seed: int = 0,
) -> List[Dict]:
    rng = np.random.default_rng(seed)
    gamma, beta = 0.15, 0.85
    L_mm = beta
    margin = 0.05
    beta_decay, mu_base = 8.0, 12.0

    max_f = max(freqs)
    dt_base = T / max_f
    sqrt_dt = math.sqrt(dt_base)

    I_paths = np.zeros((n_episodes, max_f + 1), dtype=np.float64)
    lam_buy = np.full(n_episodes, mu_base, dtype=np.float64)
    lam_sell = np.full(n_episodes, mu_base, dtype=np.float64)
    dS = rng.normal(0.0, 0.2 * sqrt_dt, size=(n_episodes, max_f))

    for t in range(max_f):
        n_buy = rng.poisson(np.clip(lam_buy * dt_base, 0.0, 50.0))
        n_sell = rng.poisson(np.clip(lam_sell * dt_base, 0.0, 50.0))
        decay = math.exp(-beta_decay * dt_base)
        lam_buy = mu_base + (lam_buy - mu_base) * decay + hawkes_n * beta_decay * n_buy
        lam_sell = mu_base + (lam_sell - mu_base) * decay + hawkes_n * beta_decay * n_sell
        I_paths[:, t + 1] = np.clip((lam_buy - lam_sell) / (lam_buy + lam_sell + 1e-6), -1.0, 1.0)

    wrappers = {
        "as_smooth": 0.0,
        "hyrl_narrow": 0.5 * L_mm * eps,
        "cert_dz": 2.0 * L_mm * eps + margin,
    }

    rows: List[Dict] = []
    for f in freqs:
        stride = max_f // f
        dt = T / f
        imbs = I_paths[:, ::stride]
        dS_coarse = dS.reshape(n_episodes, f, stride).sum(axis=2)

        for w_name, tau in wrappers.items():
            for attack_mode in ("clean", "turnover_attack"):
                inv = np.zeros(n_episodes, dtype=np.float64)
                skew_prev = np.zeros(n_episodes, dtype=np.float64)
                gross_pnl = np.zeros(n_episodes, dtype=np.float64)
                fees = np.zeros(n_episodes, dtype=np.float64)
                turnover = np.zeros(n_episodes, dtype=np.float64)
                switches = np.zeros(n_episodes, dtype=np.float64)
                exhaust_step = np.full(n_episodes, f, dtype=np.float64)
                alive = np.ones(n_episodes, dtype=bool)
                fill_rng = np.random.default_rng(seed + f)

                for k in range(f):
                    I_true = imbs[:, k]
                    skew_opt = np.clip(-gamma * inv + beta * I_true, -1.0, 1.0)

                    if attack_mode == "clean":
                        skew_prop = skew_opt
                    else:
                        c_pos = np.clip(-gamma * inv + beta * (I_true + eps), -1.0, 1.0)
                        c_neg = np.clip(-gamma * inv + beta * (I_true - eps), -1.0, 1.0)
                        choose_pos = np.abs(c_pos - skew_prev) >= np.abs(c_neg - skew_prev)
                        skew_prop = np.where(choose_pos, c_pos, c_neg)

                    if tau > 0.0:
                        skew_act = np.where(np.abs(skew_prop - skew_prev) > tau, skew_prop, skew_prev)
                    else:
                        skew_act = skew_prop

                    da = np.where(alive, np.abs(skew_act - skew_prev), 0.0)
                    switched = da > 1e-9
                    fees += np.where(switched, prop_fee * da + fixed_fee, 0.0)
                    turnover += da
                    switches += switched.astype(np.float64)

                    spread_income = np.where(alive, (0.40 - 0.5 * (skew_act - skew_opt) ** 2) * dt, 0.0)
                    fill_shock = fill_rng.normal(0.0, 0.3 * math.sqrt(dt), size=n_episodes)
                    inv = np.where(alive, np.clip(inv - 0.5 * skew_act * dt + fill_shock, -3.0, 3.0), inv)
                    gross_pnl += spread_income + inv * dS_coarse[:, k] - 0.02 * (inv ** 2) * dt

                    newly_dead = alive & (fees >= fee_budget)
                    exhaust_step = np.where(newly_dead, k + 1, exhaust_step)
                    alive = alive & (~newly_dead)
                    skew_prev = np.where(alive, skew_act, skew_prev)

                rows.append({
                    "env": "market_making_hawkes",
                    "seed": seed,
                    "freq": f,
                    "eps": eps,
                    "policy": w_name,
                    "tau": round(tau, 5),
                    "attack": attack_mode,
                    "gross_pnl": float(np.mean(gross_pnl)),
                    "fees": float(np.mean(fees)),
                    "net_pnl": float(np.mean(gross_pnl - fees)),
                    "turnover": float(np.mean(turnover)),
                    "switches": float(np.mean(switches)),
                    "budget_exhausted_rate": float(np.mean(fees >= fee_budget)),
                    "survival_fraction": float(np.mean(exhaust_step / f)),
                })
    return rows
