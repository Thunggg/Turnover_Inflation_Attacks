"""Training recipes on top of Stable-Baselines3 PPO (Sec. 7, App. C).

PPO itself is the vetted Stable-Baselines3 implementation and is not modified. The
draft's variants are added around it and are testable in isolation:

* ``ppo``: plain PPO on the fee-inclusive reward.
* ``iappo``: PPO on ``GatedActionEnv`` (Sec. 5.2).
* ``sa_ppo``: SA-PPO-style regulariser ``alpha_1 E max_delta ||mu(o+delta) - mu(o)||^2``
  (PGD inner maximisation, attackable coordinates only), applied as extra gradient steps on
  each rollout before the PPO update. **Reimplementation**: the reference SA-PPO uses a
  KL regulariser solved with SGLD or convex relaxation; for a Gaussian policy with
  state-independent std the KL is proportional to the squared mean distance. The reference
  code is behind ``baselines.external_wrappers.SAPPOReferenceAdapter``.
* ``lipschitz_ppo``: per-layer l_inf row projection after every update so that the product
  of l_inf operator norms is at most ``L_target`` (in scaled coordinates).
  **Reimplementation**, not the parameterisation of Barbara et al. (adapter provided).
* ``iappo_adv``: adversarial training of Eq. (4): IA-PPO trained on rollouts in which, with
  probability ``attack_prob`` per episode, TIA-PGD against the current policy perturbs the
  observations and the fee is weighted by ``1 + alpha_2`` (the alpha_2 term), plus the
  alpha_1 regulariser above. Policy and attacker alternate (the attacker always uses the
  current weights). This alternating scheme approximates the joint loss of Eq. (4).

All networks: 2 x 64 tanh (App. C), input = observation / obs_scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np

from ..envs.base import box, flat_dim
from ..envs.registry import env_attr
from ..methods.iappo import GatedActionEnv
from ..methods.lipschitz import project_rows_linf
from ..threat_model import ThreatModel

TRAINABLE_KINDS = ("ppo", "iappo", "sa_ppo", "lipschitz_ppo", "iappo_adv", "ppo_adv")


@dataclass
class PPOConfig:
    """App. C hyperparameters (planned starting values)."""

    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    net_arch: tuple[int, ...] = (64, 64)
    log_std_init: float = -0.5

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> PPOConfig:
        d = dict(d or {})
        if "net_arch" in d:
            d["net_arch"] = tuple(d["net_arch"])
        return cls(**d)


@dataclass
class VariantConfig:
    kind: str = "ppo"
    alpha1: float = 0.0
    alpha2: float = 0.0
    attack_prob: float = 0.5
    eps_train: float = 0.05
    sa_steps: int = 3
    sa_epochs: int = 1
    L_target: float | None = None
    observe_held: bool = True
    pgd_steps: int = 10
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_spec(cls, kind: str, params: dict[str, Any] | None) -> VariantConfig:
        p = dict(params or {})
        known = {f for f in cls.__dataclass_fields__ if f not in ("kind", "extra")}
        extra = {k: p.pop(k) for k in list(p) if k not in known}
        cfg = cls(kind=kind, **p, extra=extra)
        if kind in ("sa_ppo",) and cfg.alpha1 == 0.0:
            cfg.alpha1 = 1.0
        if kind == "lipschitz_ppo" and cfg.L_target is None:
            raise ValueError("lipschitz_ppo needs params.L_target")
        return cfg

    @property
    def gated(self) -> bool:
        return self.kind in ("iappo", "iappo_adv")


class ScaleObservation(gym.ObservationWrapper, gym.utils.RecordConstructorArgs):
    """Divide observations by a fixed scale (the threat model's obs_scale)."""

    def __init__(self, env: gym.Env, scale: np.ndarray) -> None:
        gym.utils.RecordConstructorArgs.__init__(self, scale=np.asarray(scale).tolist())
        gym.ObservationWrapper.__init__(self, env)
        self.scale = np.asarray(scale, dtype=np.float32)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return (np.asarray(observation, dtype=np.float32) / self.scale).astype(np.float32)


class AttackedTrainingEnv(gym.Wrapper):
    """alpha_2 term of Eq. (4): with probability ``attack_prob`` per episode, perturb the
    observation with TIA-PGD against the current policy and charge ``(1 + alpha_2) * fee``."""

    def __init__(self, env: gym.Env, threat_model: ThreatModel, alpha2: float, attack_prob: float,
                 kappa: float, K: float, gated: bool, pgd_steps: int = 10, seed: int = 0) -> None:
        super().__init__(env)
        self.tm, self.alpha2, self.attack_prob = threat_model, alpha2, attack_prob
        self.kappa, self.K, self.gated, self.pgd_steps = kappa, K, gated, pgd_steps
        self.rng = np.random.default_rng(seed)
        self.actor: Any = None
        self.attacking = False
        self.k = 0
        self.prev_exec: np.ndarray | None = None
        self._attack: Any = None

    def set_actor(self, actor: Any) -> None:
        from ..attacks.base import TargetView
        from ..attacks.tia_pgd import TIAPGD

        self.actor = actor
        target = TargetView(policy=lambda o: actor(o), torch_actor=actor, gated=self.gated)
        self._attack = TIAPGD(self.tm, target, self.kappa, self.K, steps=self.pgd_steps,
                              seed=int(self.rng.integers(2**31)))

    def _perturb(self, obs: np.ndarray) -> np.ndarray:
        if not self.attacking or self._attack is None:
            return obs
        held = self.prev_exec if self.prev_exec is not None else np.zeros(1)
        return self._attack(np.asarray(obs, dtype=float), held, self.k).astype(np.float32)

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        self.attacking = bool(self.rng.random() < self.attack_prob)
        self.k = 0
        self.prev_exec = np.asarray(info.get("executed_action", np.zeros(1)), dtype=float)
        return self._perturb(obs), info

    def step(self, action: np.ndarray):
        obs, r, term, trunc, info = self.env.step(action)
        if self.attacking:
            r = float(r) - self.alpha2 * float(info.get("fee", 0.0))
        self.k += 1
        self.prev_exec = np.asarray(info.get("executed_action", self.prev_exec), dtype=float)
        return self._perturb(obs), r, term, trunc, info


def build_training_env(env: gym.Env, variant: VariantConfig, obs_scale: np.ndarray, threat_model: ThreatModel,
                       seed: int) -> tuple[gym.Env, np.ndarray, AttackedTrainingEnv | None]:
    """Compose the wrappers of a variant. Returns (env for SB3, full input scale, attack wrapper)."""
    act_dim = flat_dim(env.action_space)
    scale = np.asarray(obs_scale, dtype=float)
    tm = threat_model
    if variant.gated:
        env = GatedActionEnv(env, observe_held=variant.observe_held)
        if env.observe_held:
            scale = np.concatenate([scale, np.ones(act_dim)])
            tm = threat_model.extended(act_dim)
    attacked = None
    if variant.kind in ("iappo_adv", "ppo_adv"):
        attacked = AttackedTrainingEnv(env, tm.with_eps(variant.eps_train), variant.alpha2, variant.attack_prob,
                                       float(env_attr(env, "kappa", 0.0)), float(env_attr(env, "K", 0.0)),
                                       variant.gated, variant.pgd_steps, seed)
        env = attacked
    env = ScaleObservation(env, scale)
    return env, scale, attacked


def _sb3_callbacks(variant: VariantConfig, mask_scaled: np.ndarray, n_layers: int):
    from stable_baselines3.common.callbacks import BaseCallback

    class LipschitzProjection(BaseCallback):
        """Project every policy-mean layer after each update (and at the end)."""

        def __init__(self, L_target: float) -> None:
            super().__init__()
            self.c = L_target ** (1.0 / n_layers)

        def _project(self) -> None:
            import torch

            pol: Any = self.model.policy
            layers = [m for m in pol.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)] + [pol.action_net]
            with torch.no_grad():
                for layer in layers:
                    W = project_rows_linf(layer.weight.cpu().numpy(), self.c)
                    layer.weight.copy_(torch.as_tensor(W, dtype=layer.weight.dtype))

        def _on_training_start(self) -> None:
            self._project()

        def _on_rollout_start(self) -> None:
            self._project()

        def _on_training_end(self) -> None:
            self._project()

        def _on_step(self) -> bool:
            return True

    class SARegulariser(BaseCallback):
        """alpha_1 term of Eq. (4) on the freshly collected rollout (scaled observations)."""

        def __init__(self, alpha1: float, eps: float, steps: int, epochs: int) -> None:
            super().__init__()
            self.alpha1, self.eps, self.steps, self.epochs = alpha1, eps, steps, epochs
            self.last_loss = float("nan")

        def _on_rollout_end(self) -> None:
            import torch

            pol: Any = self.model.policy
            model: Any = self.model
            obs = torch.as_tensor(model.rollout_buffer.observations.reshape(-1, mask_scaled.size),
                                  dtype=torch.float32)
            bound = torch.as_tensor(self.eps * mask_scaled, dtype=torch.float32)

            def mean(z):
                f = pol.extract_features(z, pol.pi_features_extractor)
                return pol.action_net(pol.mlp_extractor.forward_actor(f))

            bs = model.batch_size
            for _ in range(self.epochs):
                perm = torch.randperm(obs.shape[0])
                for i in range(0, obs.shape[0], bs):
                    z = obs[perm[i:i + bs]]
                    with torch.no_grad():
                        base = mean(z)
                    delta = (torch.rand_like(z) * 2 - 1) * bound
                    for _ in range(self.steps):
                        delta = delta.detach().requires_grad_(True)
                        gap = ((mean(z + delta) - base) ** 2).sum(-1).mean()
                        (g,) = torch.autograd.grad(gap, delta)
                        delta = torch.maximum(torch.minimum(delta + 0.5 * bound * torch.sign(g), bound), -bound)
                    loss = self.alpha1 * ((mean(z + delta.detach()) - mean(z)) ** 2).sum(-1).mean()
                    pol.optimizer.zero_grad()
                    loss.backward()
                    pol.optimizer.step()
                    self.last_loss = float(loss.detach())

        def _on_step(self) -> bool:
            return True

    callbacks: list[Any] = []
    if variant.kind == "lipschitz_ppo":
        assert variant.L_target is not None
        callbacks.append(LipschitzProjection(variant.L_target))
    if variant.alpha1 > 0:
        callbacks.append(SARegulariser(variant.alpha1, variant.eps_train, variant.sa_steps, variant.sa_epochs))
    return callbacks


def train_variant(env: gym.Env, variant: VariantConfig, ppo_cfg: PPOConfig, obs_scale: np.ndarray,
                  threat_model: ThreatModel, total_timesteps: int, gamma: float, seed: int) -> tuple[Any, dict]:
    """Train one controller. Returns (SB3 model, metadata)."""
    import torch
    from stable_baselines3 import PPO

    train_env, scale, attacked = build_training_env(env, variant, obs_scale, threat_model, seed)
    model = PPO(
        "MlpPolicy", train_env, learning_rate=ppo_cfg.learning_rate, n_steps=ppo_cfg.n_steps,
        batch_size=ppo_cfg.batch_size, n_epochs=ppo_cfg.n_epochs, gamma=gamma, gae_lambda=ppo_cfg.gae_lambda,
        clip_range=ppo_cfg.clip_range, ent_coef=ppo_cfg.ent_coef, seed=seed, device="cpu", verbose=0,
        policy_kwargs=dict(net_arch=dict(pi=list(ppo_cfg.net_arch), vf=list(ppo_cfg.net_arch)),
                           activation_fn=torch.nn.Tanh, log_std_init=ppo_cfg.log_std_init),
    )
    if attacked is not None:
        from .policies import TorchMeanActor

        space = box(attacked.action_space)
        attacked.set_actor(TorchMeanActor(model, scale, space.low, space.high))
    mask = np.ones(scale.size)
    base_mask = threat_model.mask(flat_dim(env.observation_space))
    mask[: base_mask.size] = base_mask
    if scale.size > base_mask.size:
        mask[base_mask.size:] = 0.0
    callbacks = _sb3_callbacks(variant, mask, n_layers=len(ppo_cfg.net_arch) + 1)
    try:
        model.learn(total_timesteps=total_timesteps, callback=callbacks or None)
    finally:
        train_env.close()
    meta = {"kind": variant.kind, "input_scale": scale.tolist(), "gamma": gamma, "seed": seed,
            "total_timesteps": int(total_timesteps), "num_timesteps": int(model.num_timesteps),
            "L_target": variant.L_target, "alpha1": variant.alpha1, "alpha2": variant.alpha2,
            "observe_held": bool(variant.observe_held and env_attr(env, "action_semantics", "level") == "level"),
            "gated": variant.gated, "semantics": env_attr(env, "action_semantics", "level"),
            "reimplementation": variant.kind in ("sa_ppo", "lipschitz_ppo")}
    return model, meta
