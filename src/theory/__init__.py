"""Closed forms of the draft's formal results (``bounds``), the oscillation count of
Definition 1 (``oscillation``) and numerical checks (``tia.theory.checks``, imported
lazily to avoid an import cycle with ``tia.methods``)."""

from . import bounds
from .oscillation import greedy_lower_bound, greedy_upper_bound, oscillation_count

__all__ = ["bounds", "greedy_lower_bound", "greedy_upper_bound", "oscillation_count"]
