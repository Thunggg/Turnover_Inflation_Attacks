"""Scripted reference controllers (no learning).

* ``LinearController``: a = clip(G obs + c), the smooth policy of Sec. 4 (pi(x) = L x) and a
  smoke-test stand-in for learned smooth policies. Its Lipschitz constant is exact.
* ``AvellanedaStoikovController``: stationary Avellaneda-Stoikov quotes for E3 (reference
  policy for the simulator; not a paper baseline).
* ``ResetBandController``, ``SSController``: band policies of Sec. 6.3 (re-exported from
  ``tia.methods.band_policy``).
"""

from __future__ import annotations

import numpy as np

from ..methods.band_policy import ResetBandController, SSController
from ..methods.lipschitz import MLPSpec, mlp_lipschitz_bound
from ..processes.market import avellaneda_stoikov_offsets


class LinearController:
    is_stateful = False

    def __init__(self, gain: np.ndarray, bias: np.ndarray | None = None, low: np.ndarray | float | None = None,
                 high: np.ndarray | float | None = None, name: str = "linear") -> None:
        self.gain = np.atleast_2d(np.asarray(gain, dtype=float))
        self.bias = np.zeros(self.gain.shape[0]) if bias is None else np.asarray(bias, dtype=float)
        self.low, self.high, self.name = low, high, name

    def reset(self) -> None:
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        a = self.gain @ np.asarray(obs, dtype=float).ravel() + self.bias
        if self.low is not None or self.high is not None:
            a = np.clip(a, self.low, self.high)
        return a

    def mlp_spec(self) -> MLPSpec:
        lo = None if self.low is None else np.broadcast_to(np.asarray(self.low, float), self.bias.shape)
        hi = None if self.high is None else np.broadcast_to(np.asarray(self.high, float), self.bias.shape)
        return MLPSpec([self.gain], [self.bias], "identity", None, lo, hi)

    def lipschitz(self, threat_scale: np.ndarray | None = None, action_norm: float | str = 1) -> float:
        """Exact for l_inf -> l_inf (max row sum); sound for the other action norms."""
        return mlp_lipschitz_bound(self.mlp_spec(), threat_scale, action_norm)


class AvellanedaStoikovController:
    """E3 observation (mid change / tick, inventory / inv_scale, budget fraction) ->
    normalised offsets (bid, ask) / max_offset, from the AS approximation with a fixed
    time-to-go."""

    is_stateful = False

    def __init__(self, gamma: float = 0.1, sigma: float = 1.0, k: float = 1.5, time_to_go: float = 1.0,
                 inv_scale: float = 10.0, max_offset: float = 2.0, name: str = "avellaneda_stoikov") -> None:
        self.gamma, self.sigma, self.k, self.ttg = gamma, sigma, k, time_to_go
        self.inv_scale, self.max_offset, self.name = inv_scale, max_offset, name

    def reset(self) -> None:
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        q = float(np.asarray(obs).ravel()[1]) * self.inv_scale
        bid, ask = avellaneda_stoikov_offsets(q, self.gamma, self.sigma, self.k, self.ttg)
        return np.clip(np.array([bid, ask]) / self.max_offset, 0.0, 1.0)


__all__ = ["AvellanedaStoikovController", "LinearController", "ResetBandController", "SSController"]
