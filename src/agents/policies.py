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
    action bounds unless ``clip=False``). Also exposes an exact analytic NumPy forward/VJP
    path (with automatic tensor-version cache invalidation) for fast CPU PGD loops."""

    def __init__(self, model: Any, obs_scale: np.ndarray, low: np.ndarray, high: np.ndarray, clip: bool = True,
                 extra_input: Any = None) -> None:
        torch = _torch()
        self.policy = model.policy
        self.scale = torch.as_tensor(np.asarray(obs_scale, dtype=np.float32))
        self.low = torch.as_tensor(np.asarray(low, dtype=np.float32))
        self.high = torch.as_tensor(np.asarray(high, dtype=np.float32))
        self.clip = clip
        self.extra_input = extra_input  # callable returning a tensor appended to the input

        # Fast analytic NumPy MLP cache (exact match for Tanh/ReLU Linear stacks)
        self._inv_scale_np = (1.0 / np.asarray(obs_scale, dtype=np.float32)).astype(np.float32)
        self._low_np = np.asarray(low, dtype=np.float32)
        self._high_np = np.asarray(high, dtype=np.float32)
        self._np_layers: list[Any] | None = None
        self._np_act: str | None = None
        self._np_versions: tuple[int, ...] | None = None
        self._np_W: list[np.ndarray] = []
        self._np_b: list[np.ndarray] = []
        self._init_fast_numpy(torch)

    def _init_fast_numpy(self, torch: Any) -> None:
        act_name = {torch.nn.Tanh: "tanh", torch.nn.ReLU: "relu"}.get(getattr(self.policy, "activation_fn", None))
        if act_name is None:
            return
        # Only enable when pi_features_extractor is FlattenExtractor / identity
        fe = getattr(self.policy, "pi_features_extractor", None)
        if fe is not None and type(fe).__name__ != "FlattenExtractor":
            return
        pnet = self.policy.mlp_extractor.policy_net
        layers: list[Any] = []
        for m in pnet:
            if isinstance(m, torch.nn.Linear):
                layers.append(m)
            elif isinstance(m, (torch.nn.Tanh, torch.nn.ReLU)):
                continue
            else:
                return
        if not isinstance(self.policy.action_net, torch.nn.Linear):
            return
        layers.append(self.policy.action_net)
        self._np_layers = layers
        self._np_act = act_name

    @property
    def fast_numpy_supported(self) -> bool:
        return self._np_layers is not None

    def _sync_numpy_weights(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        assert self._np_layers is not None
        vers = tuple((l.weight._version, l.bias._version) for l in self._np_layers)
        if vers != self._np_versions:
            self._np_W = [l.weight.detach().cpu().numpy().astype(np.float32, copy=True) for l in self._np_layers]
            self._np_b = [l.bias.detach().cpu().numpy().astype(np.float32, copy=True) for l in self._np_layers]
            self._np_versions = vers
        return self._np_W, self._np_b

    def _prepare_input_np(self, x: np.ndarray) -> tuple[np.ndarray, int]:
        arr = np.asarray(x, dtype=np.float32).ravel()
        obs_dim = arr.size
        if self.extra_input is not None:
            ex = self.extra_input()
            ex_np = ex.detach().cpu().numpy().astype(np.float32).ravel() if hasattr(ex, "detach") else np.asarray(ex, dtype=np.float32).ravel()
            arr = np.concatenate([arr, ex_np])
        return arr * self._inv_scale_np, obs_dim

    def numpy_forward(self, x: np.ndarray) -> np.ndarray:
        if not self.fast_numpy_supported:
            torch = _torch()
            with torch.no_grad():
                return self(torch.as_tensor(np.asarray(x, dtype=np.float32))).numpy()
        W, b = self._sync_numpy_weights()
        h, _ = self._prepare_input_np(x)
        if self._np_act == "tanh":
            for i in range(len(W) - 1):
                h = np.tanh(W[i] @ h + b[i])
        else:
            for i in range(len(W) - 1):
                h = np.maximum(W[i] @ h + b[i], 0.0)
        out = W[-1] @ h + b[-1]
        if self.clip:
            out = np.clip(out, self._low_np, self._high_np)
        return out

    def numpy_forward_cache(self, x: np.ndarray) -> tuple[np.ndarray, tuple[Any, ...]]:
        """Forward pass returning (output, cache) for exact analytic VJP via ``numpy_backward``."""
        W, b = self._sync_numpy_weights()
        h, obs_dim = self._prepare_input_np(x)
        acts: list[np.ndarray] = [h]
        if self._np_act == "tanh":
            for i in range(len(W) - 1):
                h = np.tanh(W[i] @ h + b[i])
                acts.append(h)
        else:
            for i in range(len(W) - 1):
                h = np.maximum(W[i] @ h + b[i], 0.0)
                acts.append(h)
        raw = W[-1] @ h + b[-1]
        out = np.clip(raw, self._low_np, self._high_np) if self.clip else raw
        return out, (W, acts, raw, obs_dim)

    def numpy_backward(self, d_out: np.ndarray, cache: tuple[Any, ...]) -> np.ndarray:
        """Exact vector-Jacobian product d(scalar)/d(x) given d(scalar)/d(out)."""
        W, acts, raw, obs_dim = cache
        g = np.asarray(d_out, dtype=np.float32)
        if self.clip:
            g = g * ((raw > self._low_np) & (raw < self._high_np)).astype(np.float32)
        g = W[-1].T @ g
        if self._np_act == "tanh":
            for i in range(len(W) - 2, -1, -1):
                a = acts[i + 1]
                g = W[i].T @ (g * (1.0 - a * a))
        else:
            for i in range(len(W) - 2, -1, -1):
                a = acts[i + 1]
                g = W[i].T @ (g * (a > 0.0).astype(np.float32))
        return (g * self._inv_scale_np)[:obs_dim]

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
        return self.torch_actor.numpy_forward(obs).astype(float)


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
