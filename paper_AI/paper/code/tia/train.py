"""Training entry points (Stable-Baselines3 PPO). UNTESTED in the build environment, where
torch and stable-baselines3 were not installed; run `python -m tia.smoke_test --rl` first.

  ppo        plain PPO on the fee-inclusive reward
  iappo      PPO on GatedActionEnv
  advtrain   alternate: (1) roll out under TIA against the current policy, so the switching
             cost under attack enters the reward (the alpha_2 term of Eq. (advtrain));
             (2) PPO update. The alpha_1 smoothness regulariser of SA-PPO needs a custom
             PPO loss and is NOT implemented here: use the SA-PPO reference implementation
             for that baseline, or add the term to PPO.train() (see TODO below).
"""
import numpy as np
import gymnasium as gym
from .envs import make_env
from .iappo import GatedActionEnv
from .attacks import TIAFiniteDiff


class AttackedObsEnv(gym.Wrapper):
    """Feeds the learner observations perturbed by an attack built against its own policy."""

    def __init__(self, env, eps, steps=4):
        super().__init__(env)
        self.eps, self.steps, self.model, self.k = eps, steps, None, 0
        self.prev = np.zeros(env.action_space.shape)

    def set_model(self, model):
        self.model = model

    def _attack(self, obs):
        if self.model is None:
            return obs
        pol = lambda o: self.model.predict(o, deterministic=True)[0]
        return TIAFiniteDiff(pol, self.eps, self.steps, seed=self.k)(obs, self.prev, self.k)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.k, self.prev = 0, np.zeros(self.env.action_space.shape)
        return self._attack(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self.prev, self.k = np.asarray(action, float), self.k + 1
        return self._attack(obs), r, term, trunc, info


def train(kind, env_name, env_kwargs, total_steps, seed, eps=0.05, beta=1.0, rounds=10):
    from stable_baselines3 import PPO
    dt = env_kwargs.get("dt", 1.0)
    gamma = float(np.exp(-beta * dt)) if "dt" in env_kwargs else 0.99
    base = make_env(env_name, **env_kwargs)
    env = GatedActionEnv(base) if kind in ("iappo", "advtrain") else base
    if kind == "advtrain":
        env = AttackedObsEnv(env, eps)
    model = PPO("MlpPolicy", env, seed=seed, gamma=gamma, verbose=0,
                policy_kwargs=dict(net_arch=[64, 64]))
    if kind == "advtrain":
        # TODO(alpha_1): add the SA-PPO policy-smoothness regulariser to the PPO loss.
        for _ in range(rounds):
            env.set_model(model)
            model.learn(total_steps // rounds, reset_num_timesteps=False)
    else:
        model.learn(total_steps)
    return model
