"""Adapters for baselines whose reference implementations are external.

Nothing is downloaded or vendored. Each adapter loads a policy exported by the reference
code from ``tool.path`` and checks its schema. Until the files exist, the adapters raise
with a TODO; the repository's own reimplementations (``tia.agents.sb3_ppo``: SA-style
regulariser, Lipschitz projection; ``tia.baselines.hysteresis``) are used meanwhile and
are labelled as reimplementations in every output.

Expected export schema (to be produced by a small script in each reference code base):

* ``policy.pt``: a TorchScript module mapping a float32 tensor of raw observations,
  shape (batch, obs_dim), to the deterministic mean action, shape (batch, act_dim),
  already clipped to the action bounds;
* ``policy.json``: ``{"obs_dim": int, "act_dim": int, "obs_scale": [..] | null,
  "lipschitz_linf_to_linf": float | null, "lipschitz_source": "constructed" | "estimated" |
  null, "reference": "<citation key>", "env": "<env name>", "dt": float}``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_META = ("obs_dim", "act_dim", "obs_scale", "lipschitz_linf_to_linf", "reference", "env", "dt")


class ReferencePolicyAdapter:
    """Load an exported reference policy (see module docstring)."""

    reference = "unspecified"
    todo = "export the reference policy to policy.pt + policy.json"

    def __init__(self, tool_path: str | Path | None, name: str | None = None) -> None:
        self.name = name or type(self).__name__
        if tool_path is None or not (Path(tool_path) / "policy.pt").exists():
            raise FileNotFoundError(
                f"{type(self).__name__}: reference policy not found at {tool_path!r}. TODO: {self.todo} "
                "(schema in tia/baselines/external_wrappers.py). The repository's reimplementation can be "
                "used meanwhile; it is labelled as such in all outputs."
            )
        root = Path(tool_path)
        self.meta: dict[str, Any] = json.loads((root / "policy.json").read_text())
        missing = [k for k in REQUIRED_META if k not in self.meta]
        if missing:
            raise ValueError(f"policy.json misses keys {missing}")
        import torch

        self.module = torch.jit.load(str(root / "policy.pt"), map_location="cpu")
        self.module.eval()
        self.torch_actor = self._actor

    is_stateful = False

    def reset(self) -> None:
        pass

    def _actor(self, x):
        squeeze = x.dim() == 1
        out = self.module(x.unsqueeze(0) if squeeze else x)
        return out.squeeze(0) if squeeze else out

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            out = self._actor(torch.as_tensor(np.asarray(obs, dtype=np.float32)))
        return out.numpy().astype(float)

    @property
    def lipschitz_linf(self) -> float | None:
        v = self.meta.get("lipschitz_linf_to_linf")
        return None if v is None else float(v)


class SAPPOReferenceAdapter(ReferencePolicyAdapter):
    """SA-PPO (Zhang et al., NeurIPS 2020) reference implementation."""

    reference = "zhang2020samdp"
    todo = "train SA-PPO with the authors' reference code on the tia environments and export it"


class LipschitzNetworkReferenceAdapter(ReferencePolicyAdapter):
    """Lipschitz-bounded policy networks of Barbara et al. (2024)."""

    reference = "barbara2024lipschitz"
    todo = "train the Lipschitz-bounded policy with the authors' parameterisation and export it with its bound"


class HyRLReferenceAdapter(ReferencePolicyAdapter):
    """Original HyRL (de Priester et al., ACC 2022): two policies with hysteresis switching.
    The exported module must implement the hysteresis internally (stateful TorchScript)."""

    reference = "depriester2022hyrl"
    todo = "export the HyRL hybrid controller (both policies and the switching logic)"
    is_stateful = True
