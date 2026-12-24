"""Inference-time action wrappers: Raw, HyRL-style narrow hysteresis, and Certified Dead-Zone."""

from typing import Tuple
import numpy as np


class ActionWrapper:
    def __init__(self, name: str, tau: float = 0.0):
        self.name = name
        self.tau = float(tau)

    def apply(self, a_prop: np.ndarray, a_prev: np.ndarray) -> Tuple[np.ndarray, bool]:
        dist = float(np.linalg.norm(a_prop - a_prev, ord=2))
        if self.tau <= 0.0:
            return a_prop.copy(), (dist > 1e-7)
        if dist > self.tau:
            return a_prop.copy(), True
        return a_prev.copy(), False


def make_wrappers_for_policy(L_bound: float, eps: float, margin: float = 0.05) -> dict:
    return {
        "raw": ActionWrapper("raw", tau=0.0),
        "hyrl_narrow": ActionWrapper("hyrl_narrow", tau=0.4 * L_bound * eps),
        "cert_dz": ActionWrapper("cert_dz", tau=2.0 * L_bound * eps + margin),
    }
