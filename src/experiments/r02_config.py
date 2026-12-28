"""Central configuration presets (smoke vs. paper) for R02 v2 Experiment Suite."""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class RunConfig:
    version: str = "r02_v2_unified"
    mode: str = "smoke"
    seeds: List[int] = field(default_factory=lambda: [0, 1])
    device: str = "cpu"
    out_dir: str = "results_paper_v2"
    resume: bool = True

    # Exp 1: Portfolio (Theorems A & C)
    port_freqs: List[int] = field(default_factory=lambda: [25, 50, 100, 200, 400])
    port_episodes: int = 100
    port_T: float = 1.0
    port_L: float = 1.0
    port_eps_list: List[float] = field(default_factory=lambda: [0.02, 0.05, 0.08])
    port_margin: float = 0.05
    port_prop_fee: float = 0.005
    port_fixed_fee: float = 0.0005

    # Exp 2: (s, S) Inventory & No-Trade Band Phase Transition (Theorem B)
    inv_w_star: float = 0.10
    inv_ratios: List[float] = field(
        default_factory=lambda: [0.2, 0.5, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0]
    )
    inv_freqs: List[int] = field(default_factory=lambda: [50, 100, 200, 400])
    inv_episodes: int = 100
    inv_wide_margin: float = 0.04

    # Exp 3: Market Making with Fee Budget (Hawkes / Avellaneda-Stoikov)
    mm_freqs: List[int] = field(default_factory=lambda: [25, 50, 100, 200, 400])
    mm_episodes: int = 60
    mm_T: float = 1.0
    mm_eps: float = 0.05
    mm_fee_budget: float = 0.25
    mm_prop_fee: float = 0.004
    mm_fixed_fee: float = 0.0006
    mm_hawkes_n: float = 0.6

    # Exp 4 & 5: RL Continuous Control + Stealth Detection
    rl_envs: List[str] = field(default_factory=lambda: ["pendulum", "multi_actuator", "hopper"])
    rl_algos: List[str] = field(
        default_factory=lambda: ["ppo", "sa_ppo", "lip_ppo", "impulse_ppo", "adv_ppo"]
    )
    # Per-env frequency grids (Hopper aligned to exact divisors of 500 Hz MuJoCo physics: 50, 100, 125, 250 Hz)
    rl_freqs_by_env: Dict[str, List[int]] = field(
        default_factory=lambda: {
            "pendulum": [20, 50, 100, 200],
            "multi_actuator": [20, 50, 100, 200],
            "hopper": [50, 100, 125, 250],
        }
    )
    rl_train_freq_by_env: Dict[str, int] = field(
        default_factory=lambda: {
            "pendulum": 50,
            "multi_actuator": 50,
            "hopper": 125,
        }
    )
    rl_train_updates_by_env: Dict[str, int] = field(
        default_factory=lambda: {
            "pendulum": 200,
            "multi_actuator": 200,
            "hopper": 600,
        }
    )
    rl_eps_list: List[float] = field(default_factory=lambda: [0.01, 0.02, 0.04])
    rl_rollout_steps: int = 1024
    rl_eval_episodes: int = 30
    rl_lip_budget: float = 8.0
    rl_dz_margin: float = 0.05
    rl_pgd_steps: int = 10
    # Evaluation switching costs (shared across ALL policies for fair comparison)
    rl_switch_cost_prop: float = 0.05
    rl_switch_cost_fixed: float = 0.01
    # Calibrated training penalty for Impulse-PPO (prevents gate collapse to zero-action)
    rl_impulse_train_cost_scale: float = 0.12


def get_preset(mode: str, device: str = "auto") -> RunConfig:
    import torch

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    if mode == "smoke":
        return RunConfig(
            mode="smoke",
            seeds=[0],
            device=dev,
            out_dir="results_smoke_v2",
            port_freqs=[25, 100, 400],
            port_episodes=25,
            port_eps_list=[0.05],
            inv_freqs=[50, 200],
            inv_episodes=25,
            mm_freqs=[25, 100, 400],
            mm_episodes=20,
            rl_envs=["pendulum", "multi_actuator", "hopper"],
            rl_algos=["ppo", "sa_ppo", "lip_ppo", "impulse_ppo", "adv_ppo"],
            rl_freqs_by_env={
                "pendulum": [20, 100],
                "multi_actuator": [20, 100],
                "hopper": [50, 250],
            },
            rl_train_updates_by_env={
                "pendulum": 10,
                "multi_actuator": 10,
                "hopper": 15,
            },
            rl_eps_list=[0.02],
            rl_rollout_steps=256,
            rl_eval_episodes=10,
            rl_pgd_steps=3,
        )
    elif mode == "paper":
        return RunConfig(
            mode="paper",
            seeds=[0, 1, 2, 3, 4],
            device=dev,
            out_dir="results_paper_v2",
            port_freqs=[25, 50, 100, 200, 400],
            port_episodes=100,
            port_eps_list=[0.02, 0.05, 0.08],
            inv_freqs=[50, 100, 200, 400],
            inv_episodes=100,
            mm_freqs=[25, 50, 100, 200, 400],
            mm_episodes=60,
            rl_envs=["pendulum", "multi_actuator", "hopper"],
            rl_algos=["ppo", "sa_ppo", "lip_ppo", "impulse_ppo", "adv_ppo"],
            rl_freqs_by_env={
                "pendulum": [20, 50, 100, 200],
                "multi_actuator": [20, 50, 100, 200],
                "hopper": [50, 100, 125, 250],
            },
            rl_train_updates_by_env={
                "pendulum": 200,
                "multi_actuator": 200,
                "hopper": 600,
            },
            rl_eps_list=[0.01, 0.02, 0.04],
            rl_rollout_steps=1024,
            rl_eval_episodes=30,
            rl_pgd_steps=10,
        )
    raise ValueError(f"Unknown mode: {mode}. Use 'smoke' or 'paper'.")
