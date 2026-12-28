"""Turnover-inflation attacks (Sec. 5.1) and reference attacks, plus a factory that builds
them from config specs. All attacks read their budget from a ``ThreatModel``."""

from __future__ import annotations

from typing import Any

if "." in (__package__ or ""):
    from ..threat_model import ThreatModel
    from .adaptive import AdaptiveTIA
    from .base import Attack, NoAttack, TargetView, sensitive_direction, target_view
    from .return_attack import ReturnAttack
    from .simple import OutwardPush, RandomAttack, TIAAlt
    from .tia_pgd import TIAPGD, TIAFiniteDiff

    ATTACK_KINDS = ("none", "tia_alt", "tia_pgd", "tia_fd", "tia_adaptive", "return_attack", "outward", "random")


    def build_attack(
        spec: dict[str, Any],
        tm: ThreatModel,
        controller: Any,
        kappa: float,
        K: float,
        semantics: str = "level",
        critic: Any = None,
        seed: int = 0,
    ) -> tuple[Attack, str]:
        """Build an attack from ``{"kind": ..., "params": {...}}``. Returns (attack, impl), where
        ``impl`` names the class actually used (TIA-PGD falls back to the gradient-free search
        when the controller has no differentiable actor; the fallback is recorded)."""
        kind = spec["kind"]
        p = dict(spec.get("params") or {})
        if kind == "none":
            return NoAttack(tm, seed), "none"
        if kind == "tia_alt":
            direction = p.get("direction")
            return TIAAlt(
                tm,
                direction=direction,
                coord=p.get("coord"),
                policy=None if direction is not None or p.get("coord") is not None else target_view(controller).policy,
                seed=seed,
            ), "TIAAlt"
        if kind == "outward":
            return OutwardPush(tm, coord=p.get("coord", 0), center=p.get("center", 0.0), seed=seed), "OutwardPush"
        if kind == "random":
            return RandomAttack(tm, seed), "RandomAttack"
        view = target_view(controller)
        common = dict(rho=p.get("rho", 0.05), dual_lr=p.get("dual_lr", 0.05), lam0=p.get("lam0", 0.0), seed=seed)
        if kind in ("tia_pgd", "tia_fd"):
            use_torch = kind == "tia_pgd" and view.torch_actor is not None
            if use_torch:
                return TIAPGD(
                    tm,
                    view,
                    kappa,
                    K,
                    semantics,
                    critic=critic,
                    steps=p.get("steps", 10),
                    step_frac=p.get("step_frac", 0.25),
                    **common,
                ), "TIAPGD"
            critic_np = None if critic is None else critic.numpy
            return TIAFiniteDiff(
                tm, view, kappa, K, semantics, critic=critic_np, steps=p.get("fd_steps", 16), **common
            ), "TIAFiniteDiff"
        if kind == "tia_adaptive":
            return AdaptiveTIA(
                tm, view, horizon=p.get("horizon", 2), search_steps=p.get("search_steps", 16), seed=seed
            ), "AdaptiveTIA"
        if kind == "return_attack":
            if critic is None:
                raise ValueError("return_attack needs a fitted critic (enable critics in the prepare stage)")
            return ReturnAttack(
                tm,
                view,
                critic=critic,
                critic_np=critic.numpy,
                steps=p.get("steps", 10),
                step_frac=p.get("step_frac", 0.25),
                seed=seed,
            ), "ReturnAttack"
        raise ValueError(f"unknown attack kind {kind!r}; known: {ATTACK_KINDS}")


    __all__ = [
        "ATTACK_KINDS",
        "AdaptiveTIA",
        "Attack",
        "NoAttack",
        "OutwardPush",
        "RandomAttack",
        "ReturnAttack",
        "TIAAlt",
        "TIAFiniteDiff",
        "TIAPGD",
        "TargetView",
        "build_attack",
        "sensitive_direction",
        "target_view",
    ]
