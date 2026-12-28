"""Environment 4: Continuous Control Benchmarks with Actuator Switching Costs."""

import math
from typing import Optional, Tuple
import numpy as np


class BaseControlEnv:
    obs_dim: int
    act_dim: int
    action_limit: float

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        raise NotImplementedError

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        raise NotImplementedError


class PendulumControlEnv(BaseControlEnv):
    """Variable-dt inverted pendulum stabilization with RK4 sub-integration."""

    def __init__(self, freq: int = 50, T: float = 3.0):
        self.freq = freq
        self.dt = 1.0 / freq
        self.T = T
        self.max_steps = int(round(T * freq))
        self.obs_dim = 3
        self.act_dim = 1
        self.action_limit = 4.0
        self.g, self.m, self.l = 10.0, 1.0, 1.0
        self.max_speed = 8.0
        self.obs_vel_scale = 2.0
        self.rng = np.random.default_rng(0)
        self.theta = 0.0
        self.thdot = 0.0
        self.step_idx = 0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.theta = float(self.rng.uniform(-0.5, 0.5))
        self.thdot = float(self.rng.uniform(-0.8, 0.8))
        self.step_idx = 0
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        return np.array(
            [math.cos(self.theta), math.sin(self.theta), self.thdot / self.obs_vel_scale],
            dtype=np.float32,
        )

    def _deriv(self, th: float, thd: float, u: float) -> Tuple[float, float]:
        return thd, (3.0 * self.g / (2.0 * self.l)) * math.sin(th) + (3.0 / (self.m * self.l ** 2)) * u

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        u = float(np.clip(np.asarray(action).reshape(-1)[0], -self.action_limit, self.action_limit))
        th, thd = self.theta, self.thdot
        th_norm = ((th + math.pi) % (2.0 * math.pi)) - math.pi
        cost_rate = th_norm ** 2 + 0.1 * (thd ** 2) + 0.005 * (u ** 2)
        rew = (5.0 - cost_rate) * self.dt

        n_sub = max(1, int(math.ceil(self.dt / 0.005)))
        h = self.dt / n_sub
        for _ in range(n_sub):
            k1_th, k1_thd = self._deriv(th, thd, u)
            k2_th, k2_thd = self._deriv(th + 0.5 * h * k1_th, thd + 0.5 * h * k1_thd, u)
            k3_th, k3_thd = self._deriv(th + 0.5 * h * k2_th, thd + 0.5 * h * k2_thd, u)
            k4_th, k4_thd = self._deriv(th + h * k3_th, thd + h * k3_thd, u)
            th += (h / 6.0) * (k1_th + 2 * k2_th + 2 * k3_th + k4_th)
            thd = float(
                np.clip(
                    thd + (h / 6.0) * (k1_thd + 2 * k2_thd + 2 * k3_thd + k4_thd),
                    -self.max_speed,
                    self.max_speed,
                )
            )

        self.theta, self.thdot = th, thd
        self.step_idx += 1
        return self._get_obs(), float(rew), (self.step_idx >= self.max_steps), {}


class MultiActuator3DEnv(BaseControlEnv):
    """Variable-dt 3-DOF coupled continuous-control benchmark (obs_dim=6, act_dim=3)."""

    def __init__(self, freq: int = 50, T: float = 3.0):
        self.freq = freq
        self.dt = 1.0 / freq
        self.T = T
        self.max_steps = int(round(T * freq))
        self.obs_dim = 6
        self.act_dim = 3
        self.action_limit = 2.0
        self.rng = np.random.default_rng(0)
        self.q = np.zeros(3, dtype=np.float64)
        self.qd = np.zeros(3, dtype=np.float64)
        self.step_idx = 0
        self.K_stiff = np.array([[2.0, -0.4, 0.0], [-0.4, 1.8, -0.3], [0.0, -0.3, 1.5]], dtype=np.float64)
        self.D_damp = np.diag([0.3, 0.3, 0.3])

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.q = self.rng.uniform(-0.4, 0.4, size=3)
        self.qd = self.rng.uniform(-0.4, 0.4, size=3)
        self.step_idx = 0
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        return np.concatenate([self.q, self.qd / 2.0]).astype(np.float32)

    def _deriv(self, q: np.ndarray, qd: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return qd, self.K_stiff @ np.sin(q) - self.D_damp @ qd + 3.0 * u

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(3), -self.action_limit, self.action_limit)
        q, qd = self.q.copy(), self.qd.copy()
        cost_rate = float(np.sum(q ** 2) + 0.1 * np.sum(qd ** 2) + 0.01 * np.sum(u ** 2))
        rew = (5.0 - cost_rate) * self.dt

        n_sub = max(1, int(math.ceil(self.dt / 0.005)))
        h = self.dt / n_sub
        for _ in range(n_sub):
            k1_q, k1_qd = self._deriv(q, qd, u)
            k2_q, k2_qd = self._deriv(q + 0.5 * h * k1_q, qd + 0.5 * h * k1_qd, u)
            k3_q, k3_qd = self._deriv(q + 0.5 * h * k2_q, qd + 0.5 * h * k2_qd, u)
            k4_q, k4_qd = self._deriv(q + h * k3_q, qd + h * k3_qd, u)
            q = np.clip(q + (h / 6.0) * (k1_q + 2 * k2_q + 2 * k3_q + k4_q), -3.0, 3.0)
            qd = np.clip(qd + (h / 6.0) * (k1_qd + 2 * k2_qd + 2 * k3_qd + k4_qd), -6.0, 6.0)

        self.q, self.qd = q, qd
        self.step_idx += 1
        return self._get_obs(), float(rew), (self.step_idx >= self.max_steps), {}


class HopperGymEnv(BaseControlEnv):
    """
    MuJoCo Hopper wrapper for EC2 (`pip install gymnasium[mujoco]`).
    MuJoCo Hopper default physics step is 0.002s (500 Hz), so freq in {50, 100, 125, 250} Hz
    maps cleanly to exact integer frame_skip in {10, 5, 4, 2} with fixed horizon T=4.0s.
    """

    def __init__(self, freq: int = 125, T: float = 4.0):
        import gymnasium as gym

        self.frame_skip = max(1, int(round(500.0 / freq)))
        self.actual_freq = 500.0 / self.frame_skip
        self.dt = 1.0 / self.actual_freq
        self.max_steps = int(round(T * self.actual_freq))
        try:
            self._env = gym.make("Hopper-v5", frame_skip=self.frame_skip)
        except Exception:
            self._env = gym.make("Hopper-v4", frame_skip=self.frame_skip)
        self.obs_dim = int(self._env.observation_space.shape[0])
        self.act_dim = int(self._env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self._env.action_space.high)))
        self.step_idx = 0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        obs, _ = self._env.reset(seed=seed)
        self.step_idx = 0
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        u = np.clip(np.asarray(action, dtype=np.float32).reshape(self.act_dim), -self.action_limit, self.action_limit)
        obs, rew, terminated, truncated, info = self._env.step(u)
        self.step_idx += 1
        done = bool(terminated or truncated or (self.step_idx >= self.max_steps))
        # Normalize step reward to standard 125 Hz (frame_skip=4) scale so horizon returns match across freqs
        return np.asarray(obs, dtype=np.float32), float(rew) * (self.frame_skip / 4.0), done, info


def make_control_env(env_name: str, freq: int = 50, T: float = 3.0) -> BaseControlEnv:
    if env_name == "pendulum":
        return PendulumControlEnv(freq=freq, T=T)
    if env_name == "multi_actuator":
        return MultiActuator3DEnv(freq=freq, T=T)
    if env_name == "hopper":
        return HopperGymEnv(freq=freq, T=max(T, 4.0))
    raise ValueError(f"Unknown control env: {env_name}")


def is_hopper_available() -> bool:
    try:
        import gymnasium as gym
        for name in ("Hopper-v5", "Hopper-v4"):
            try:
                e = gym.make(name)
                e.close()
                return True
            except Exception:
                pass
    except Exception:
        pass
    return False
