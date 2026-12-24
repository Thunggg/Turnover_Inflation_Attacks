"""E4 Locomotion (Sec. 8.1, Sec. 7, App. C): Gymnasium ``Pendulum-v1`` and ``Hopper-v5``
with an added actuator switching cost ``kappa ||a_k - a_{k-1}||_1 + K 1{a_k != a_{k-1}}``.

Decision interval (Sec. 7, "Frequency sweeps"):

* Hopper-v5: the MuJoCo model timestep is 0.002 s; the decision interval is set through
  ``frame_skip = round(dt / 0.002)`` (so dt must be a multiple of 0.002).
* Pendulum-v1: the classic-control integrator step ``env.unwrapped.dt`` is set to dt.

Per-step task rewards are multiplied by ``dt / dt_ref`` (``dt_ref`` = the environment's
default interval: 0.05 for Pendulum, 0.008 for Hopper) so that return per unit time is
comparable across frequencies. The episode horizon is ``T`` seconds
(``max_episode_steps = round(T / dt)``). Fees are per change and are not rescaled.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control.pendulum import PendulumEnv
from gymnasium.wrappers import TimeLimit

from .base import box, flat_dim, switching_cost

PENDULUM_DT_REF = 0.05
HOPPER_TIMESTEP = 0.002
HOPPER_DT_REF = 0.008


class SwitchingCostWrapper(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Adds Eq. (1) to a continuous-control environment and enforces the info contract."""

    action_semantics = "level"

    def __init__(self, env: gym.Env, dt: float, reward_scale: float, kappa: float = 0.01,
                 K: float = 0.0) -> None:
        gym.utils.RecordConstructorArgs.__init__(self, dt=dt, reward_scale=reward_scale, kappa=kappa, K=K)
        gym.Wrapper.__init__(self, env)
        self.dt, self.reward_scale, self.kappa, self.K = float(dt), float(reward_scale), kappa, K
        dim = flat_dim(env.observation_space)
        self.attackable_mask = np.ones(dim, dtype=bool)
        self.executed_action: np.ndarray = np.zeros(box(env.action_space).shape)

    def switching_cost(self, prev: np.ndarray, new: np.ndarray) -> tuple[float, float, float]:
        return switching_cost(prev, new, self.kappa, self.K, "level")

    @property
    def n_steps(self) -> int | None:
        """Decision steps per episode (the TimeLimit horizon), as for the simulator envs."""
        env: gym.Env = self.env
        while True:
            if isinstance(env, TimeLimit):
                return int(env._max_episode_steps)
            if not isinstance(env, gym.Wrapper):
                return None
            env = env.env

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        self.executed_action = np.zeros(box(self.env.action_space).shape)
        info = dict(info, executed_action=self.executed_action.copy())
        return obs, info

    def step(self, action: np.ndarray):
        space = box(self.env.action_space)
        a: np.ndarray = np.clip(np.asarray(action, dtype=float).reshape(space.shape), space.low, space.high)
        to, sw, fee = self.switching_cost(self.executed_action, a)
        self.executed_action = a.copy()
        obs, r, term, trunc, info = self.env.step(a.astype(space.dtype))
        task = float(r) * self.reward_scale
        info = dict(info, task_reward=task, fee=fee, turnover=to, switch=sw,
                    executed_action=self.executed_action.copy())
        return obs, task - fee, term, trunc, info


class PendulumDtEnv(PendulumEnv):
    """Gymnasium's Pendulum with the integrator step ``dt`` as a constructor argument."""

    def __init__(self, dt: float = PENDULUM_DT_REF, g: float = 10.0) -> None:
        super().__init__(g=g)
        self.dt = float(dt)


def make_pendulum(dt: float = 0.05, T: float = 10.0, kappa: float = 0.01, K: float = 0.0) -> SwitchingCostWrapper:
    base = TimeLimit(PendulumDtEnv(dt=dt), max_episode_steps=int(round(T / dt)))
    return SwitchingCostWrapper(base, dt, dt / PENDULUM_DT_REF, kappa, K)


def hopper_frame_skip(dt: float) -> int:
    fs = int(round(dt / HOPPER_TIMESTEP))
    if fs < 1 or abs(fs * HOPPER_TIMESTEP - dt) > 1e-9:
        raise ValueError(f"Hopper decision interval must be a positive multiple of {HOPPER_TIMESTEP}, got {dt}")
    return fs


def make_hopper(dt: float = 0.008, T: float = 8.0, kappa: float = 0.01, K: float = 0.0) -> SwitchingCostWrapper:
    try:
        import mujoco  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise ImportError("Hopper-v5 needs the optional extra: pip install -e .[mujoco]") from exc
    base = gym.make("Hopper-v5", frame_skip=hopper_frame_skip(dt), max_episode_steps=int(round(T / dt)))
    return SwitchingCostWrapper(base, dt, dt / HOPPER_DT_REF, kappa, K)
