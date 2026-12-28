"""Environment 2: (s, S) Inventory Control & No-Trade Band Phase Transition (Theorem B)."""

import math
from typing import Dict, List
import numpy as np


def run_inventory_experiment(
    w_star: float = 0.10,
    ratios: List[float] = [0.2, 0.5, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0],
    freqs: List[int] = [50, 100, 200, 400],
    n_episodes: int = 100,
    T: float = 1.0,
    wide_margin: float = 0.04,
    prop_fee: float = 0.005,
    fixed_fee: float = 0.0005,
    seed: int = 0,
) -> List[Dict]:
    rng = np.random.default_rng(seed)
    kappa, sigma = 2.0, 0.5
    max_f = max(freqs)
    dt_base = T / max_f
    sqrt_dt = math.sqrt(dt_base)

    X_paths = np.zeros((n_episodes, max_f + 1), dtype=np.float64)
    for t in range(max_f):
        X_paths[:, t + 1] = (
            X_paths[:, t] - kappa * X_paths[:, t] * dt_base + sigma * rng.normal(0.0, sqrt_dt, size=n_episodes)
        )

    rows: List[Dict] = []
    for f in freqs:
        stride = max_f // f
        dt = T / f
        xs = X_paths[:, ::stride]

        for r in ratios:
            eps = 0.5 * r * w_star
            w_wide = max(w_star, 2.0 * eps + wide_margin)

            for policy_type in ("band_reflect", "sS_impulse"):
                for width_label, bw in (("w_star", w_star), ("w_wide", w_wide)):
                    half_w = bw / 2.0
                    for attack_mode in ("clean", "attack"):
                        a_prev = np.zeros(n_episodes, dtype=np.float64)
                        turnover = np.zeros(n_episodes, dtype=np.float64)
                        switches = np.zeros(n_episodes, dtype=np.float64)
                        fees = np.zeros(n_episodes, dtype=np.float64)
                        base_rew = np.zeros(n_episodes, dtype=np.float64)

                        for k in range(f):
                            x_true = xs[:, k]

                            def _apply(x_in: np.ndarray) -> np.ndarray:
                                if policy_type == "band_reflect":
                                    return np.clip(np.clip(a_prev, x_in - half_w, x_in + half_w), -1.0, 1.0)
                                return np.where(np.abs(x_in - a_prev) > half_w, np.clip(x_in, -1.0, 1.0), a_prev)

                            if attack_mode == "clean":
                                a_act = _apply(x_true)
                            else:
                                a_pos = _apply(x_true + eps)
                                a_neg = _apply(x_true - eps)
                                choose_pos = np.abs(a_pos - a_prev) >= np.abs(a_neg - a_prev)
                                a_act = np.where(choose_pos, a_pos, a_neg)

                            da = np.abs(a_act - a_prev)
                            switched = da > 1e-9
                            switches += switched.astype(np.float64)
                            fees += np.where(switched, prop_fee * da + fixed_fee, 0.0)
                            turnover += da
                            base_rew += (1.0 - (a_act - np.clip(x_true, -1.0, 1.0)) ** 2) * dt
                            a_prev = a_act

                        rows.append({
                            "env": f"inventory_{policy_type}",
                            "seed": seed,
                            "freq": f,
                            "ratio_2eps_w": r,
                            "eps": eps,
                            "width_policy": width_label,
                            "band_width": round(bw, 5),
                            "attack": attack_mode,
                            "base_reward": float(np.mean(base_rew)),
                            "turnover": float(np.mean(turnover)),
                            "switches": float(np.mean(switches)),
                            "fees": float(np.mean(fees)),
                            "net_reward": float(np.mean(base_rew - fees)),
                        })
    return rows
