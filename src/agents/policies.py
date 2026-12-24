"""Deterministic views of Stable-Baselines3 PPO policies (Sec. 7: "All metrics are
computed on the deterministic mean action").

The networks are trained on observations divided by a fixed per-coordinate scale (the
threat model's ``obs_scale``), so the network input coincides with the scaled coordinates
in which the attack budget eps is measured. ``TorchMeanActor`` maps *raw* observations to
the mean action (scaling inside), which is what attacks and the Lipschitz bound use.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..methods.iappo import GatedController
from ..methods.lipschitz import MLPSpec


def _torch():
    import torch

    return torch


class TorchMeanActor:
    """Differentiable map raw obs -> mean action of an SB3 ``MlpPolicy`` (clipped to the
    action bounds unless ``clip=False``)."""

    def __init__(self, model: Any, obs_scale: np.ndarray, low: np.ndarray, high: np.ndarray, clip: bool = True,
                 extra_input: Any = None) -> None:
        torch = _torch()
        self.policy = model.policy
        self.scale = torch.as_tensor(np.asarray(obs_scale, dtype=np.float32))
        self.low = torch.as_tensor(np.asarray(low, dtype=np.float32))
        self.high = torch.as_tensor(np.asarray(high, dtype=np.float32))
        self.clip = clip
        self.extra_input = extra_input  # callable returning a tensor appended to the input

    def __call__(self, x):
        torch = _torch()
        squeeze = x.dim() == 1
        x = x.unsqueeze(0) if squeeze else x
        if self.extra_input is not None:
            extra = self.extra_input().to(x.dtype)
            x = torch.cat([x, extra.expand(x.shape[0], -1)], dim=-1)
        z = x / self.scale
        features = self.policy.extract_features(z, self.policy.pi_features_extractor)
        latent = self.policy.mlp_extractor.forward_actor(features)
        mean = self.policy.action_net(latent)
        if self.clip:
            mean = torch.maximum(torch.minimum(mean, self.high), self.low)
        return mean.squeeze(0) if squeeze else mean


class SB3MeanController:
    """Numpy controller: deterministic (clipped) mean action of an SB3 PPO policy."""

    is_stateful = False

    def __init__(self, model: Any, obs_scale: np.ndarray, low: np.ndarray, high: np.ndarray,
                 name: str = "ppo") -> None:
        self.model, self.name = model, name
        self.obs_scale = np.asarray(obs_scale, dtype=float)
        self.low, self.high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        self.torch_actor = TorchMeanActor(model, obs_scale, low, high)

    def reset(self) -> None:
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        torch = _torch()
        with torch.no_grad():
            a = self.torch_actor(torch.as_tensor(np.asarray(obs, dtype=np.float32)))
        return a.numpy().astype(float)


def mlp_spec_from_sb3(model: Any, obs_scale: np.ndarray, low: np.ndarray | None, high: np.ndarray | None,
                      rows: slice | None = None) -> MLPSpec:
    """Extract the policy-mean path (policy_net Linear layers + action_net) as an MLPSpec.
    ``rows`` selects output rows of the last layer (e.g. the target head of IA-PPO)."""
    torch = _torch()
    layers = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    layers.append(model.policy.action_net)
    act = model.policy.activation_fn
    name = {torch.nn.Tanh: "tanh", torch.nn.ReLU: "relu"}.get(act, None)
    if name is None:
        raise ValueError(f"activation {act} is not supported by the Lipschitz bound")
    W = [layer.weight.detach().cpu().numpy().astype(float) for layer in layers]
    b = [layer.bias.detach().cpu().numpy().astype(float) for layer in layers]
    if rows is not None:
        W[-1], b[-1] = W[-1][rows], b[-1][rows]
    return MLPSpec(W, b, name, np.asarray(obs_scale, dtype=float), low, high)


class SB3GatedController(GatedController):
    """IA-PPO at evaluation time, backed by an SB3 policy trained on ``GatedActionEnv``."""

    def __init__(self, model: Any, obs_scale_full: np.ndarray, low_full: np.ndarray, high_full: np.ndarray,
                 act_dim: int, observe_held: bool = True, name: str = "iappo", semantics: str = "level") -> None:
        self._mean = SB3MeanController(model, obs_scale_full, low_full, high_full, name=name)
        super().__init__(self._mean, act_dim, observe_held, name, semantics)
        self.model = model
        self.obs_scale_full = np.asarray(obs_scale_full, dtype=float)
        self.low_full, self.high_full = np.asarray(low_full, float), np.asarray(high_full, float)

    def torch_actor_bound(self) -> TorchMeanActor:
        """Actor on the raw environment observation; the held action is appended inside."""
        torch = _torch()
        extra = (lambda: torch.as_tensor(self.held, dtype=torch.float32).reshape(1, -1)) if self.observe_held else None
        return TorchMeanActor(self.model, self.obs_scale_full, self.low_full, self.high_full, extra_input=extra)
