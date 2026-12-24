"""Step 2: impulse-aware PPO (IA-PPO), Sec. 5.2.

The action is augmented with a gate coordinate: ``(g, u)``; ``g > 0`` means SHIFT (execute
the target u), otherwise HOLD (keep the previous executed action). "We implement the gate
as one extra action coordinate that is thresholded at zero, so the policy is trained with
the unmodified PPO objective" (Sec. 5.2): ``GatedActionEnv`` is an environment wrapper,
and PPO itself is not modified. The reward already contains ``-K`` per shift and
``-kappa ||u - a_bar||`` through the base environment's fee.

The draft puts the previous executed action in the observation (``observe_held=True``).
With ``observe_held=False`` the target head reads the current observation only, which is
what Theorem 3 needs when CDZ wraps the target head (audit item P1).

For impulse-semantics environments (E2 inventory) HOLD means "no order" (the zero action)
and SHIFT places the target order; the held action is then always zero, so it is not
appended to the observation.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..envs.base import box

GATE_THRESHOLD = 0.0


def split_gated_action(action: np.ndarray) -> tuple[float, np.ndarray]:
    a = np.asarray(action, dtype=float).ravel()
    return float(a[0]), a[1:]


class GatedActionEnv(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Hold / shift action wrapper for level-semantics environments."""

    def __init__(self, env: gym.Env, observe_held: bool = True) -> None:
        gym.utils.RecordConstructorArgs.__init__(self, observe_held=observe_held)
        gym.Wrapper.__init__(self, env)
        self.semantics = getattr(env, "action_semantics", "level")
        act = box(env.action_space)
        low, high = act.low.astype(np.float32), act.high.astype(np.float32)
        self.m = low.size
        observe_held = observe_held and self.semantics == "level"
        self.observe_held = observe_held
        self.action_space = spaces.Box(np.concatenate([[-1.0], low]).astype(np.float32),
                                       np.concatenate([[1.0], high]).astype(np.float32))
        ob = box(env.observation_space)
        if observe_held:
            self.observation_space = spaces.Box(
                np.concatenate([ob.low, low]).astype(np.float32),
                np.concatenate([ob.high, high]).astype(np.float32))
        self.held = np.zeros(self.m)

    def _obs(self, obs: np.ndarray) -> np.ndarray:
        if not self.observe_held:
            return np.asarray(obs, dtype=np.float32)
        return np.concatenate([np.asarray(obs, dtype=np.float32), self.held.astype(np.float32)])

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        self.held = np.asarray(info.get("executed_action", np.zeros(self.m)), dtype=float).copy()
        return self._obs(obs), info

    def step(self, action: np.ndarray):
        gate, target = split_gated_action(action)
        if self.semantics == "impulse":
            self.held = target.copy() if gate > GATE_THRESHOLD else np.zeros(self.m)
        elif gate > GATE_THRESHOLD:
            self.held = target.copy()
        obs, r, term, trunc, info = self.env.step(self.held.reshape(self.env.action_space.shape))
        if self.semantics == "level":
            self.held = np.asarray(info.get("executed_action", self.held), dtype=float).copy()
        return self._obs(obs), r, term, trunc, info


class GatedController:
    """Evaluation-time IA-PPO: the mean action gives (gate, target); executes the target
    if the gate is positive, otherwise holds. ``mean_fn`` maps the (possibly extended)
    observation to the full mean action (gate first)."""

    def __init__(self, mean_fn: Any, act_dim: int, observe_held: bool = True, name: str = "iappo",
                 semantics: str = "level") -> None:
        self.semantics = semantics
        self.mean_fn, self.act_dim, self.name = mean_fn, act_dim, name
        self.observe_held = observe_held and semantics == "level"
        self.held = np.zeros(act_dim)

    is_stateful = True

    def reset(self) -> None:
        self.held = np.zeros(self.act_dim)

    def full_obs(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=float)
        return np.concatenate([obs, self.held]) if self.observe_held else obs

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        gate, target = split_gated_action(self.mean_fn(self.full_obs(obs)))
        if self.semantics == "impulse":
            return target.copy() if gate > GATE_THRESHOLD else np.zeros(self.act_dim)
        if gate > GATE_THRESHOLD:
            self.held = target.copy()
        return self.held.copy()

    def target_head(self) -> Any:
        """The target map u(x) alone (gate ignored), for wrapping with CDZ (audit P1)."""
        outer = self

        def u(obs: np.ndarray) -> np.ndarray:
            return split_gated_action(outer.mean_fn(outer.full_obs(obs)))[1]

        return u
