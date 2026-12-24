"""File I/O helpers and config loading with ``extends`` inheritance."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(_to_jsonable(obj), indent=2, sort_keys=True) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (lists are replaced)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config. A top-level ``extends`` key (path relative to the file, or a
    list of paths) is resolved recursively; the extending file wins."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    parents = cfg.pop("extends", None)
    if parents is None:
        return cfg
    if isinstance(parents, str):
        parents = [parents]
    merged: dict[str, Any] = {}
    for parent in parents:
        merged = deep_merge(merged, load_config(path.parent / parent))
    return deep_merge(merged, cfg)


def write_csv(path: str | Path, df: pd.DataFrame, float_format: str | None = None) -> None:
    ensure_dir(Path(path).parent)
    df.to_csv(path, index=False, float_format=float_format)


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def resolve_under_outputs(path: str | Path, outputs: str | Path) -> Path:
    """Map a config path such as ``outputs/checkpoints`` under the chosen output root."""
    p = Path(path)
    if not p.is_absolute() and p.parts and p.parts[0] == "outputs":
        return Path(outputs, *p.parts[1:])
    return p
