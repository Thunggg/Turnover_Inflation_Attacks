"""Environment registry and default decision grids.

The draft fixes the grid shape ``dt_0 * {1, 1/2, 1/4, 1/8, 1/16}`` (Sec. 8.1) but not
``dt_0``, the horizon or the process parameters of E1-E3. The values below are design
choices recorded in ``audits/implementation_gaps.md``; they are defaults, not results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np

from .controlled_diffusion import ControlledDiffusionEnv
from .inventory import InventoryEnv
from .locomotion import make_hopper, make_pendulum
from .market_making import MarketMakingEnv
from .portfolio import PortfolioEnv


@dataclass(frozen=True)
class EnvSpec:
    name: str
    dt0: float
    T: float
    beta: float  # discount rate: gamma = exp(-beta * dt) (App. C)
    kwargs: dict[str, Any] = field(default_factory=dict)
    paper_label: str = ""


ENV_SPECS: dict[str, EnvSpec] = {
    "controlled_diffusion": EnvSpec("controlled_diffusion", 2.0**-6, 10.0, 1.0, {}, "Sec. 4 plant"),
    "portfolio": EnvSpec("portfolio", 1 / 16, 10.0, 1.0, {}, "E1 Portfolio"),
    "inventory_one_sided": EnvSpec("inventory_one_sided", 1 / 4, 50.0, 0.1, {"two_sided": False},
                                   "E2 Inventory (one-sided)"),
    "inventory_two_sided": EnvSpec("inventory_two_sided", 1 / 4, 50.0, 0.1, {"two_sided": True},
                                   "E2 Inventory (two-sided)"),
    "market_making": EnvSpec("market_making", 1 / 16, 10.0, 1.0, {}, "E3 Market making"),
    "pendulum": EnvSpec("pendulum", 0.05, 10.0, 1.0, {}, "E4 Pendulum"),
    "hopper": EnvSpec("hopper", 0.032, 8.0, 1.0, {}, "E4 Hopper"),
}


def decision_grid(name: str, n: int = 5, dt0: float | None = None) -> list[float]:
    """``dt_0 * {1, 1/2, ..., 2^-(n-1)}`` (Sec. 8.1)."""
    base = ENV_SPECS[name].dt0 if dt0 is None else dt0
    return [base * 2.0**-j for j in range(n)]


def make_env(name: str, dt: float | None = None, **kwargs: Any) -> gym.Env:
    """Create an environment by name with decision interval ``dt``."""
    if name not in ENV_SPECS:
        raise KeyError(f"unknown environment {name!r}; known: {sorted(ENV_SPECS)}")
    spec = ENV_SPECS[name]
    params = {**spec.kwargs, "T": spec.T, **kwargs}
    dt = spec.dt0 if dt is None else float(dt)
    if name == "controlled_diffusion":
        return ControlledDiffusionEnv(dt=dt, **params)
    if name == "portfolio":
        return PortfolioEnv(dt=dt, **params)
    if name.startswith("inventory"):
        return InventoryEnv(dt=dt, **params)
    if name == "market_making":
        return MarketMakingEnv(dt=dt, **params)
    if name == "pendulum":
        return make_pendulum(dt=dt, **params)
    if name == "hopper":
        return make_hopper(dt=dt, **params)
    raise KeyError(name)  # pragma: no cover


def env_attr(env: gym.Env, name: str, default: Any = None) -> Any:
    """Attribute of the outermost object that defines it (works for wrappers)."""
    obj: Any = env
    while obj is not None:
        if name in vars(obj) or hasattr(type(obj), name):
            return getattr(obj, name)
        obj = getattr(obj, "env", None)
    return default


def estimate_obs_scale(env: gym.Env, n_episodes: int = 3, seed: int = 0, floor: float = 1e-3) -> np.ndarray:
    """Per-coordinate standard deviation of observations under a uniform random policy.

    Used as the unit of the attack budget ("eps in units of the observation standard
    deviation", Sec. 8.1) and as the fixed input scaling of the policy networks.
    Deterministic given ``seed``.
    """
    obs_list = []
    env.action_space.seed(seed)
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        obs_list.append(np.asarray(obs, dtype=float))
        done = False
        while not done:
            obs, _, term, trunc, _ = env.step(env.action_space.sample())
            obs_list.append(np.asarray(obs, dtype=float))
            done = term or trunc
    std = np.std(np.stack(obs_list), axis=0)
    return np.maximum(std, floor)
