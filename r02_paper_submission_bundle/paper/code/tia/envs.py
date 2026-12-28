"""Environments with switching costs and a configurable decision interval dt.

E1 PortfolioEnv, E2 InventoryEnv, E3 MarketMakingEnv are self-contained simulators.
E4 is built with SwitchingCostWrapper around Gymnasium Pendulum / Hopper.

Conventions shared by all environments
  * info["task_reward"]  reward without switching cost (what the defender monitors)
  * info["turnover"]     ||a_k - a_{k-1}||_1 of the executed action
  * info["switch"]       1.0 if the executed action changed, else 0.0
  * info["fee"]          kappa * turnover + K * switch
  * reward               task_reward - fee
Rewards are rates multiplied by dt, so returns per unit time are comparable across dt.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


def _fee(prev, new, kappa, K, tol=1e-12):
    to = float(np.abs(np.asarray(new) - np.asarray(prev)).sum())
    sw = float(to > tol)
    return to, sw, kappa * to + K * sw


class PortfolioEnv(gym.Env):
    """E1. One risky asset whose expected return mu_t is an OU signal; action = target weight.
    obs = (mu_t / mu_scale, current weight)."""

    def __init__(self, dt=1 / 64, T=10.0, kappa=0.002, K=0.0, sigma=0.2, theta=2.0,
                 mu_scale=0.1, risk_aversion=5.0):
        self.dt, self.T, self.kappa, self.K = dt, T, kappa, K
        self.sigma, self.theta, self.mu_scale, self.ra = sigma, theta, mu_scale, risk_aversion
        self.observation_space = spaces.Box(-np.inf, np.inf, (2,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)

    def _obs(self):
        return np.array([self.mu / self.mu_scale, self.w], np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t, self.w = 0.0, 0.0
        self.mu = self.mu_scale * self.np_random.standard_normal()
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(action, -1, 1).reshape(-1)[0])
        to, sw, fee = _fee([self.w], [a], self.kappa, self.K)
        self.w = a
        z1, z2 = self.np_random.standard_normal(2)
        ret = self.mu * self.dt + self.sigma * np.sqrt(self.dt) * z1
        task = self.w * ret - 0.5 * self.ra * (self.w * self.sigma) ** 2 * self.dt
        # exact OU step for the signal, stationary std = mu_scale
        a_ = np.exp(-self.theta * self.dt)
        self.mu = a_ * self.mu + self.mu_scale * np.sqrt(1 - a_ * a_) * z2
        self.t += self.dt
        info = dict(task_reward=task, turnover=to, switch=sw, fee=fee)
        return self._obs(), task - fee, False, self.t >= self.T - 1e-9, info


class InventoryEnv(gym.Env):
    """E2. Single item, gamma-distributed (non-negative) demand increments with mean
    demand_rate * dt and variance demand_vol^2 * dt, fixed ordering cost K (the (s,S) setting).
    obs = (inventory / scale,); action = order quantity / scale in [0, 1].
    A 'switch' is a non-zero order; turnover is the order size."""

    def __init__(self, dt=1 / 16, T=50.0, K=1.0, kappa=0.0, demand_rate=1.0, demand_vol=0.5,
                 hold=0.1, backlog=1.0, scale=10.0):
        self.dt, self.T, self.K, self.kappa = dt, T, K, kappa
        self.dr, self.dv, self.h, self.b, self.scale = demand_rate, demand_vol, hold, backlog, scale
        self.observation_space = spaces.Box(-np.inf, np.inf, (1,), np.float32)
        self.action_space = spaces.Box(0.0, 1.0, (1,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t, self.inv = 0.0, self.scale / 2
        return np.array([self.inv / self.scale], np.float32), {}

    def step(self, action):
        q = float(np.clip(action, 0, 1).reshape(-1)[0]) * self.scale
        if q < 1e-3 * self.scale:
            q = 0.0
        to, sw, fee = _fee([0.0], [q], self.kappa, self.K)
        self.inv += q
        demand = self.np_random.gamma(self.dr ** 2 * self.dt / self.dv ** 2, self.dv ** 2 / self.dr)
        self.inv -= demand
        task = -(self.h * max(self.inv, 0) + self.b * max(-self.inv, 0)) * self.dt
        self.t += self.dt
        info = dict(task_reward=task, turnover=to, switch=sw, fee=fee)
        return (np.array([self.inv / self.scale], np.float32), task - fee, False,
                self.t >= self.T - 1e-9, info)


class MarketMakingEnv(gym.Env):
    """E3. Quoting agent with inventory risk; fills arrive with intensity A * exp(-k * offset).
    Each re-quote (change of either offset) consumes the fee budget; when the budget is
    exhausted the agent can no longer re-quote (its quotes stay where they are).
    obs = (mid change / tick, inventory / inv_scale, remaining budget fraction);
    action = (bid offset, ask offset) in [0, 1] * max_offset."""

    def __init__(self, dt=1 / 64, T=10.0, K=0.01, kappa=0.0, budget=5.0, sigma=1.0, A=5.0, k=1.5,
                 max_offset=2.0, inv_penalty=0.05, inv_scale=10.0, tick=0.1):
        self.dt, self.T, self.K, self.kappa, self.budget0 = dt, T, K, kappa, budget
        self.sigma, self.A, self.k, self.max_off = sigma, A, k, max_offset
        self.pen, self.inv_scale, self.tick = inv_penalty, inv_scale, tick
        self.observation_space = spaces.Box(-np.inf, np.inf, (3,), np.float32)
        self.action_space = spaces.Box(0.0, 1.0, (2,), np.float32)

    def _obs(self):
        return np.array([self.dmid / self.tick, self.inv / self.inv_scale,
                         self.budget / self.budget0], np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t, self.inv, self.dmid, self.budget = 0.0, 0.0, 0.0, self.budget0
        self.quote = np.array([0.5, 0.5]) * self.max_off
        return self._obs(), {}

    def step(self, action):
        new = np.clip(np.asarray(action, float).reshape(2), 0, 1) * self.max_off
        to, sw, fee = _fee(self.quote, new, self.kappa, self.K)
        if fee > self.budget:          # budget exhausted: the re-quote is rejected
            to, sw, fee = 0.0, 0.0, 0.0
        else:
            self.quote, self.budget = new, self.budget - fee
        p_bid = 1 - np.exp(-self.A * np.exp(-self.k * self.quote[0]) * self.dt)
        p_ask = 1 - np.exp(-self.A * np.exp(-self.k * self.quote[1]) * self.dt)
        u = self.np_random.random(2)
        spread_pnl = 0.0
        if u[0] < p_bid:
            self.inv += 1; spread_pnl += self.quote[0]
        if u[1] < p_ask:
            self.inv -= 1; spread_pnl += self.quote[1]
        self.dmid = self.sigma * np.sqrt(self.dt) * self.np_random.standard_normal()
        task = spread_pnl + self.inv * self.dmid - self.pen * self.inv ** 2 * self.dt
        self.t += self.dt
        info = dict(task_reward=task, turnover=to, switch=sw, fee=fee, budget=self.budget)
        return self._obs(), task - fee, False, self.t >= self.T - 1e-9, info


class SwitchingCostWrapper(gym.Wrapper):
    """E4. Adds an actuator switching cost to any continuous-control env and rescales the
    decision interval by repeating each action `repeat` times (larger repeat = lower frequency).
    For MuJoCo tasks create the base env with frame_skip=1 and choose `repeat` as the sweep."""

    def __init__(self, env, kappa=0.01, K=0.0, repeat=1):
        super().__init__(env)
        self.kappa, self.K, self.repeat = kappa, K, repeat
        self.prev = None

    def reset(self, **kw):
        self.prev = np.zeros(self.action_space.shape)
        return self.env.reset(**kw)

    def step(self, action):
        to, sw, fee = _fee(self.prev, action, self.kappa, self.K)
        self.prev = np.array(action, float)
        task, term, trunc = 0.0, False, False
        for _ in range(self.repeat):
            obs, r, term, trunc, info = self.env.step(action)
            task += r
            if term or trunc:
                break
        info = dict(info, task_reward=task, turnover=to, switch=sw, fee=fee)
        return obs, task - fee, term, trunc, info


def make_env(name, **kw):
    if name == "portfolio":
        return PortfolioEnv(**kw)
    if name == "inventory":
        return InventoryEnv(**kw)
    if name == "market_making":
        return MarketMakingEnv(**kw)
    if name in ("pendulum", "hopper"):
        repeat = kw.pop("repeat", 1)
        kappa, K = kw.pop("kappa", 0.01), kw.pop("K", 0.0)
        base = gym.make("Pendulum-v1") if name == "pendulum" else gym.make("Hopper-v5", frame_skip=1)
        return SwitchingCostWrapper(base, kappa=kappa, K=K, repeat=repeat)
    raise ValueError(name)
