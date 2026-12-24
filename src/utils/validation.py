"""Small validation helpers for configs and arrays."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


class ConfigError(ValueError):
    """Raised for an invalid or incomplete configuration."""


def require_keys(cfg: Mapping[str, Any], keys: Iterable[str], where: str = "config") -> None:
    missing = [k for k in keys if k not in cfg]
    if missing:
        raise ConfigError(f"{where}: missing keys {missing}")


def require_positive(value: float, name: str) -> None:
    if not (value > 0):
        raise ConfigError(f"{name} must be positive, got {value}")


def check_finite(arr: Any, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a
