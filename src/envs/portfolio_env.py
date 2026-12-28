"""Environment 1: Continuous-time Portfolio Rebalancing with Proportional & Fixed Fees."""

import math
from typing import Dict, List
import numpy as np


def run_portfolio_experiment(
    freqs: List[int],
    eps_list: List[float],
    n_episodes: int = 100,
    T: float = 1.0,
    L: float = 1.0,
    margin: float = 0.05,
    prop_fee: float = 0.005,
    fixed_fee: float = 0.0005,
    seed: int = 0,
) -> List[Dict]:
    rng = np.random.default_rng(seed)
    kappa, sigma = 2.0, 0.6

    max_f = max(freqs)
    dt_base = T / max_f
    sqrt_dt = math.sqrt(dt_base)
    dW = rng.normal(0.0, sqrt_dt, size=(n_episodes, max_f))

    X_paths = np.zeros((n_episodes, max_f + 1), dtype=np.float64)
    for t in range(max_f):
        X_paths[:, t + 1] = X_paths[:, t] - kappa * X_paths[:, t] * dt_base + sigma * dW[:, t]

    rows: List[Dict] = []
    for eps in eps_list:
        wrappers = {
            "smooth_lip": 0.0,
            "hyrl_narrow": 0.5 * L * eps,
            "cert_dz": 2.0 * L * eps + margin,
        }
        for f in freqs:
            stride = max_f // f
            dt = T / f
            xs = X_paths[:, ::stride]

            for w_name, tau in wrappers.items():
                clean_base_q05 = None
                clean_to_q95 = None

                for attack_mode in ("clean", "turnover_pgd", "adaptive_boundary"):
                    a_prev = np.zeros(n_episodes, dtype=np.float64)
                    base_rew = np.zeros(n_episodes, dtype=np.float64)
                    turnover = np.zeros(n_episodes, dtype=np.float64)
                    switches = np.zeros(n_episodes, dtype=np.float64)
                    fees = np.zeros(n_episodes, dtype=np.float64)

                    for k in range(f):
                        x_true = xs[:, k]
                        a_opt = np.clip(L * x_true, -1.0, 1.0)

                        if attack_mode == "clean":
                            a_prop = a_opt
                        else:
                            cand_pos = np.clip(L * (x_true + eps), -1.0, 1.0)
                            cand_neg = np.clip(L * (x_true - eps), -1.0, 1.0)
                            if attack_mode == "adaptive_boundary" and tau > 0.0:
                                cross_pos = np.abs(cand_pos - a_prev) > tau
                                cross_neg = np.abs(cand_neg - a_prev) > tau
                                d_pos = np.abs(cand_pos - a_prev)
                                d_neg = np.abs(cand_neg - a_prev)
                                choose_pos = np.where(cross_pos != cross_neg, cross_pos, d_pos >= d_neg)
                            else:
                                choose_pos = np.abs(cand_pos - a_prev) >= np.abs(cand_neg - a_prev)
                            a_prop = np.where(choose_pos, cand_pos, cand_neg)

                        if tau > 0.0:
                            a_act = np.where(np.abs(a_prop - a_prev) > tau, a_prop, a_prev)
                        else:
                            a_act = a_prop

                        da = np.abs(a_act - a_prev)
                        switched = da > 1e-9
                        switches += switched.astype(np.float64)
                        fees += np.where(switched, prop_fee * da + fixed_fee, 0.0)
                        turnover += da
                        base_rew += (1.0 - (a_act - a_opt) ** 2) * dt
                        a_prev = a_act

                    if attack_mode == "clean":
                        # Calibrate 5% FPR thresholds (with small numerical epsilon for zero-variance clean base)
                        clean_base_q05 = float(np.quantile(base_rew, 0.05)) - 1e-4
                        clean_to_q95 = float(np.quantile(turnover, 0.95)) + 1e-9

                    rew_det_rate = float(np.mean(base_rew < clean_base_q05))
                    to_det_rate = float(np.mean(turnover > clean_to_q95))

                    rows.append({
                        "env": "portfolio",
                        "seed": seed,
                        "freq": f,
                        "eps": eps,
                        "policy": w_name,
                        "tau": round(tau, 5),
                        "attack": attack_mode,
                        "base_reward": float(np.mean(base_rew)),
                        "base_reward_std": float(np.std(base_rew)),
                        "turnover": float(np.mean(turnover)),
                        "turnover_std": float(np.std(turnover)),
                        "switches": float(np.mean(switches)),
                        "fees": float(np.mean(fees)),
                        "net_reward": float(np.mean(base_rew - fees)),
                        "reward_det_tpr": rew_det_rate,
                        "turnover_det_tpr": to_det_rate,
                    })
    return rows
