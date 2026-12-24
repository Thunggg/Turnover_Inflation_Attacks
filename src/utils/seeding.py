"""Seeding of Python, numpy, torch and simulators.

Training seeds and evaluation seeds are kept apart: evaluation episode ``e`` of training
seed ``s`` uses plant seed ``eval_seed(s, e)``, which never coincides with a training seed
in the ranges used by the configs (training seeds < 10_000).
"""

from __future__ import annotations

import os
import random

import numpy as np

EVAL_SEED_OFFSET = 1_000_000
EVAL_SEED_STRIDE = 10_000


def set_global_seed(seed: int, torch_threads: int | None = 1) -> None:
    """Seed Python's ``random``, numpy's legacy global RNG and torch (if installed)."""
    random.seed(seed)
    np.random.seed(seed % (2**32))  # noqa: NPY002  (libraries such as SB3 also draw from the global RNG)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch
    except ImportError:  # torch is an optional extra
        return
    torch.manual_seed(seed)
    if torch_threads is not None:
        torch.set_num_threads(torch_threads)


def make_rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def spawn_rngs(seed: int, n: int) -> list[np.random.Generator]:
    """``n`` independent generators derived from one seed (SeedSequence.spawn)."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def eval_seed(train_seed: int, episode: int) -> int:
    """Plant seed of evaluation ``episode`` for policies trained with ``train_seed``."""
    if episode >= EVAL_SEED_STRIDE:
        raise ValueError("episode index too large for the evaluation seed scheme")
    return EVAL_SEED_OFFSET + EVAL_SEED_STRIDE * train_seed + episode
