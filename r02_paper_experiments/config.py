"""Central configuration presets (smoke vs. full paper) for R02 experiments."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class RunConfig:
    mode: str = "smoke"
    seeds: List[int] = field(default_factory=lambda: [0, 1])
    device: str = "cpu"
    out_dir: str = "results"
    resume: bool = True

    # Exp 1: Portfolio (Theorems A & C)
    port_freqs: List[int] = field(default_factory=lambda: [25, 50, 100, 200, 400])
    port_episodes: int = 50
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
    inv_freqs: List[int] = field(default_factory=lambda: [50, 200, 400])
    inv_episodes: int = 50
    inv_wide_margin: float = 0.04

    # Exp 3: Market Making with Fee Budget (Hawkes / Avellaneda-Stoikov)
    mm_freqs: List[int] = field(default_factory=lambda: [25, 100, 200])
    mm_episodes: int = 30
    mm_T: float = 1.0
    mm_eps: float = 0.05
    mm_fee_budget: float = 0.25
    mm_prop_fee: float = 0.004
    mm_fixed_fee: float = 0.0006
    mm_hawkes_n: float = 0.6

    # Exp 4: RL Continuous Control (Pendulum, MultiActuator3D, optional MuJoCo Hopper)
    rl_envs: List[str] = field(default_factory=lambda: ["pendulum", "multi_actuator"])
    rl_algos: List[str] = field(
        default_factory=lambda: ["ppo", "sa_ppo", "lip_ppo", "impulse_ppo", "adv_ppo"]
    )
    rl_freqs: List[int] = field(default_factory=lambda: [20, 50, 100, 200])
    rl_eps_list: List[float] = field(default_factory=lambda: [0.02, 0.04])
    rl_train_updates: int = 12
    rl_rollout_steps: int = 256
    rl_eval_episodes: int = 10
    rl_lip_budget: float = 8.0
    rl_dz_margin: float = 0.05
    rl_pgd_steps: int = 4
    rl_switch_cost_prop: float = 0.05
    rl_switch_cost_fixed: float = 0.01


def get_preset(mode: str, device: str = "auto") -> RunConfig:
    import torch

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    if mode == "smoke":
        return RunConfig(
            mode="smoke",
            seeds=[0, 1],
            device=dev,
            port_freqs=[25, 100, 400],
            port_episodes=20,
            port_eps_list=[0.05],
            inv_freqs=[50, 200],
            inv_episodes=20,
            mm_freqs=[25, 100, 200],
            mm_episodes=15,
            rl_envs=["pendulum", "multi_actuator"],
            rl_algos=["ppo", "sa_ppo", "lip_ppo", "impulse_ppo", "adv_ppo"],
            rl_freqs=[20, 50, 100],
            rl_eps_list=[0.02],
            rl_train_updates=8,
            rl_rollout_steps=256,
            rl_eval_episodes=6,
            rl_pgd_steps=3,
        )
    elif mode == "paper":
        return RunConfig(
            mode="paper",
            seeds=[0, 1, 2, 3, 4],
            device=dev,
            port_freqs=[25, 50, 100, 200, 400],
            port_episodes=100,
            port_eps_list=[0.02, 0.05, 0.08],
            inv_freqs=[50, 100, 200, 400],
            inv_episodes=100,
            mm_freqs=[25, 50, 100, 200, 400],
            mm_episodes=60,
            rl_envs=["pendulum", "multi_actuator", "hopper"],
            rl_algos=["ppo", "sa_ppo", "lip_ppo", "impulse_ppo", "adv_ppo"],
            rl_freqs=[20, 50, 100, 200],
            rl_eps_list=[0.01, 0.02, 0.04],
            rl_train_updates=250,
            rl_rollout_steps=1024,
            rl_eval_episodes=25,
            rl_pgd_steps=10,
        )
    raise ValueError(f"Unknown mode: {mode}. Use 'smoke' or 'paper'.")
