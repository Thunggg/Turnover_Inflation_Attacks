"""Controller interface shared by baselines, learned policies and wrappers.

A controller is a callable ``obs -> action`` (deterministic, raw observation in,
action in the environment's units out) with ``reset()`` called at the start of every
episode and a ``name``. Stateful controllers (wrappers, IA-PPO) set
``is_stateful = True``. Wrappers expose ``policy`` (the wrapped map) and ``tau``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Controller(Protocol):
    name: str

    def reset(self) -> None: ...

    def __call__(self, obs: np.ndarray) -> np.ndarray: ...


class FunctionController:
    """Wrap a plain function as a stateless controller."""

    is_stateful = False

    def __init__(self, fn, name: str = "function") -> None:
        self.fn, self.name = fn, name

    def reset(self) -> None:
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(self.fn(obs), dtype=float)
