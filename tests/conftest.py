"""Shared fixtures. Tests run without network, GPU or external data; tests that need torch
and Stable-Baselines3 (marker ``rl``) or MuJoCo (marker ``mujoco``) are skipped when absent."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HAS_RL = all(importlib.util.find_spec(m) is not None for m in ("torch", "stable_baselines3"))
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if "rl" in item.keywords and not HAS_RL:
            item.add_marker(pytest.mark.skip(reason="torch / stable-baselines3 not installed"))
        if "mujoco" in item.keywords and not HAS_MUJOCO:
            item.add_marker(pytest.mark.skip(reason="mujoco not installed"))


@pytest.fixture
def repo() -> Path:
    return REPO


@pytest.fixture
def in_repo(monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(REPO)
    return REPO
