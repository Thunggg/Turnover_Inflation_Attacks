"""Lipschitz bounds for policy networks (Sec. 7 "Lipschitz bounds", Algorithm 1 input).

* ``mlp_lipschitz_bound``: product of l_inf -> l_inf operator norms (maximum absolute row
  sums) of the affine layers; sound for 1-Lipschitz activations (tanh, ReLU) and output
  clipping. The bound is expressed in the scaled coordinates of the threat model
  (``z = x / threat_scale``) and converted to the action norm (factor m for l_1,
  sqrt(m) for l_2).
* ``ibp_output_box``: interval bound propagation, a sound per-region check used to
  report how loose the global bound is.
* ``empirical_local_slope``: a lower bound on the Lipschitz constant found by search;
  used only for analysis and for the "empirical slope" ablation (never certified).
* ``project_rows_linf``: row rescaling that enforces a per-layer l_inf operator norm;
  used by the Lipschitz-constrained PPO reimplementation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "tanh": np.tanh,
    "relu": lambda v: np.maximum(v, 0.0),
    "identity": lambda v: v,
}


@dataclass
class MLPSpec:
    """Deterministic MLP policy mean ``a = clip(W_L h_{L-1} + b_L)``, ``h_0 = x / input_scale``,
    ``h_i = act(W_i h_{i-1} + b_i)``. Weights have shape (out, in)."""

    weights: list[np.ndarray]
    biases: list[np.ndarray]
    activation: str = "tanh"
    input_scale: np.ndarray | None = None
    action_low: np.ndarray | None = None
    action_high: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.weights) != len(self.biases):
            raise ValueError("weights and biases must have the same length")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")

    @property
    def in_dim(self) -> int:
        return int(self.weights[0].shape[1])

    @property
    def out_dim(self) -> int:
        return int(self.weights[-1].shape[0])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=float)
        if self.input_scale is not None:
            h = h / self.input_scale
        act = ACTIVATIONS[self.activation]
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ W.T + b
            if i < len(self.weights) - 1:
                h = act(h)
        if self.action_low is not None or self.action_high is not None:
            h = np.clip(h, self.action_low, self.action_high)
        return h


def layer_norm_linf(W: np.ndarray) -> float:
    """Operator norm of ``W`` from l_inf to l_inf: the maximum absolute row sum."""
    return float(np.abs(np.asarray(W, dtype=float)).sum(axis=1).max())


def norm_factor(m: int, action_norm: float | str) -> float:
    """``||u||_p <= factor * ||u||_inf`` for u in R^m."""
    if action_norm in (np.inf, "inf"):
        return 1.0
    p = float(action_norm)
    return float(m ** (1.0 / p))


def mlp_lipschitz_bound(spec: MLPSpec, threat_scale: Sequence[float] | np.ndarray | None = None,
                        action_norm: float | str = 1) -> float:
    """Sound upper bound on ``sup ||pi(x) - pi(y)||_action / ||(x - y) / threat_scale||_inf``.

    With network input ``h_0 = x / input_scale``, a perturbation with
    ``|delta_i| <= eps * threat_scale_i`` moves ``h_0`` by at most
    ``eps * threat_scale_i / input_scale_i``; the first layer is therefore multiplied by
    ``diag(threat_scale / input_scale)``.
    """
    W0 = np.asarray(spec.weights[0], dtype=float)
    col = np.ones(W0.shape[1])
    if threat_scale is not None:
        col = col * np.asarray(threat_scale, dtype=float)
    if spec.input_scale is not None:
        col = col / np.asarray(spec.input_scale, dtype=float)
    L = layer_norm_linf(W0 * col[None, :])
    for W in spec.weights[1:]:
        L *= layer_norm_linf(W)
    return L * norm_factor(spec.out_dim, action_norm)


def ibp_output_box(spec: MLPSpec, x_low: np.ndarray, x_high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interval bound propagation: sound elementwise bounds on pi(x) for x in the box."""
    lo = np.asarray(x_low, dtype=float)
    hi = np.asarray(x_high, dtype=float)
    if spec.input_scale is not None:
        lo, hi = lo / spec.input_scale, hi / spec.input_scale
    act = ACTIVATIONS[spec.activation]
    for i, (W, b) in enumerate(zip(spec.weights, spec.biases)):
        center, radius = (lo + hi) / 2.0, (hi - lo) / 2.0
        c = W @ center + b
        r = np.abs(W) @ radius
        lo, hi = c - r, c + r
        if i < len(spec.weights) - 1:
            lo, hi = act(lo), act(hi)  # monotone activations
    if spec.action_low is not None or spec.action_high is not None:
        lo, hi = np.clip(lo, spec.action_low, spec.action_high), np.clip(hi, spec.action_low, spec.action_high)
    return lo, hi


def ibp_local_change_bound(spec: MLPSpec, x: np.ndarray, radius: np.ndarray,
                           action_norm: float | str = 1) -> float:
    """Sound bound on ``max_{|delta| <= radius} ||pi(x + delta) - pi(x)||_action``."""
    lo, hi = ibp_output_box(spec, x - radius, x + radius)
    width = hi - lo
    if action_norm in (np.inf, "inf"):
        return float(width.max())
    return float(np.linalg.norm(width, ord=float(action_norm)))


def empirical_local_slope(policy: Callable[[np.ndarray], np.ndarray], obs_samples: np.ndarray,
                          threat_scale: np.ndarray, probe: float, rng: np.random.Generator,
                          n_restarts: int = 8, n_refine: int = 16, action_norm: float | str = 1) -> float:
    """Lower bound on the Lipschitz constant (scaled l_inf -> action norm) by search.

    For each sample x, random sign perturbations of scaled size ``probe`` are refined by
    single-coordinate flips; the largest ratio ``||pi(x + d) - pi(x)|| / ||d / scale||_inf``
    is returned. This is a lower bound, never a certificate.
    """
    scale = np.asarray(threat_scale, dtype=float)

    def dist(a: np.ndarray, b: np.ndarray) -> float:
        d = np.asarray(a, dtype=float).ravel() - np.asarray(b, dtype=float).ravel()
        return float(np.max(np.abs(d))) if action_norm in (np.inf, "inf") else float(
            np.linalg.norm(d, ord=float(action_norm)))

    best = 0.0
    for x in np.atleast_2d(obs_samples):
        base = policy(x)
        for _ in range(n_restarts):
            signs = rng.choice([-1.0, 1.0], size=x.shape)
            val = dist(policy(x + probe * scale * signs), base)
            for _ in range(n_refine):
                i = int(rng.integers(x.size))
                cand = signs.copy()
                cand.flat[i] *= -1.0
                v = dist(policy(x + probe * scale * cand), base)
                if v > val:
                    signs, val = cand, v
            best = max(best, val / probe)
    return best


def project_rows_linf(W: np.ndarray, c: float) -> np.ndarray:
    """Rescale rows whose absolute sum exceeds c, so that ``layer_norm_linf(W) <= c``."""
    W = np.asarray(W, dtype=float)
    sums = np.abs(W).sum(axis=1, keepdims=True)
    factor = np.minimum(1.0, c / np.maximum(sums, 1e-12))
    return W * factor
