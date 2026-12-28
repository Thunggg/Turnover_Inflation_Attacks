"""Build controllers and threat models from config specs.

Controller spec: ``{"id": str, "kind": str, "base": <id>, "params": {...}}``.

* trainable kinds (``tia.agents.sb3_ppo.TRAINABLE_KINDS``): ppo, sa_ppo, lipschitz_ppo,
  iappo, iappo_adv, ppo_adv; checkpoints live in ``<checkpoint_root>/<env>/dt<dt>/<key>/seed<s>/``
  and are shared between configs (RQ3-RQ5 reuse RQ2's checkpoints);
* wrappers: ``cdz`` (Algorithm 1 around ``base``), ``hyrl`` (hysteresis around ``base``);
* scripted: ``linear``, ``ss_policy``, ``reset_band``, ``avellaneda_stoikov``;
* ``dummy_zero`` (smoke tests only).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..baselines.dummy import ZeroController
from ..baselines.hysteresis import HysteresisController, calibrate_band
from ..baselines.scripted import AvellanedaStoikovController, LinearController, ResetBandController, SSController
from ..envs.registry import ENV_SPECS, env_attr, estimate_obs_scale, make_env
from ..methods.dead_zone import DeadZoneWrapper
from ..methods.lipschitz import empirical_local_slope, mlp_lipschitz_bound
from ..threat_model import ThreatModel
from ..utils.io import read_json, write_json

TRAINABLE = ("ppo", "iappo", "sa_ppo", "lipschitz_ppo", "iappo_adv", "ppo_adv")
WRAPPERS = ("cdz", "hyrl")
SCRIPTED = ("linear", "ss_policy", "reset_band", "avellaneda_stoikov", "dummy_zero")


@dataclass
class CellContext:
    env_name: str  # registry name (an alias in the config may map to it via ``name``)
    dt: float
    seed: int
    env_kwargs: dict[str, Any]
    checkpoint_root: Path
    train_cfg: dict[str, Any]
    obs_scale: np.ndarray | None = None
    attackable: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def make_env(self):
        return make_env(self.env_name, dt=self.dt, **self.env_kwargs)

    @property
    def gamma(self) -> float:
        """gamma = exp(-beta dt) (App. C), beta per environment (config ``train.beta``)."""
        betas = self.train_cfg.get("beta") or {}
        beta = float(betas.get(self.env_name, ENV_SPECS[self.env_name].beta))
        return float(np.exp(-beta * self.dt))


def spec_key(spec: dict[str, Any]) -> str:
    """Readable, collision-resistant key of a trainable spec (kind + params)."""
    payload = json.dumps({"kind": spec["kind"], "params": spec.get("params") or {}}, sort_keys=True)
    return f"{spec['kind']}_{hashlib.sha1(payload.encode()).hexdigest()[:10]}"


def env_key(env_name: str, dt: float, env_kwargs: dict[str, Any]) -> str:
    kw = hashlib.sha1(json.dumps(env_kwargs, sort_keys=True).encode()).hexdigest()[:8] if env_kwargs else "default"
    return f"{env_name}/dt{dt:.6g}_{kw}"


def obs_scale_for(ctx: CellContext, mode: Any = "estimate", episodes: int = 3) -> np.ndarray:
    """Observation scale (unit of eps): 'estimate' (random-policy std, cached per env and
    dt, fixed seed), 'ones', or an explicit list."""
    env = ctx.make_env()
    try:
        dim = int(np.prod(env.observation_space.shape))
        if isinstance(mode, list | tuple):
            return np.asarray(mode, dtype=float)
        if mode == "ones":
            return np.ones(dim)
        path = ctx.checkpoint_root / env_key(ctx.env_name, ctx.dt, ctx.env_kwargs) / "obs_scale.json"
        if path.exists():
            return np.asarray(read_json(path)["obs_scale"], dtype=float)
        scale = estimate_obs_scale(env, n_episodes=episodes, seed=12345)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"obs_scale": scale, "method": "std under uniform random actions", "seed": 12345,
                          "episodes": episodes})
        return scale
    finally:
        env.close()


def threat_model_for(ctx: CellContext, eps: float, attack_spec: dict[str, Any] | None = None) -> ThreatModel:
    env = ctx.make_env()
    try:
        p = dict((attack_spec or {}).get("params") or {})
        kind = (attack_spec or {}).get("kind", "none")
        assert ctx.obs_scale is not None
        return ThreatModel(
            eps=float(eps), obs_scale=tuple(float(s) for s in ctx.obs_scale),
            attackable=tuple(bool(m) for m in env_attr(env, "attackable_mask")),
            knowledge="black_box" if kind == "tia_alt" else "white_box",
            knows_defense=kind == "tia_adaptive", stealth_fraction=p.get("stealth_fraction"),
            adaptivity=p.get("adaptivity", "adapted"),
        )
    finally:
        env.close()


def checkpoint_dir(ctx: CellContext, spec: dict[str, Any]) -> Path:
    return ctx.checkpoint_root / env_key(ctx.env_name, ctx.dt, ctx.env_kwargs) / spec_key(spec) / f"seed{ctx.seed}"


def ensure_trained(ctx: CellContext, spec: dict[str, Any], eps_train: float = 0.05) -> tuple[Path, int]:
    """Train (or reuse) one checkpoint. Returns (directory, environment steps spent now)."""
    from ..agents.sb3_ppo import PPOConfig, VariantConfig, train_variant
    from ..utils.seeding import set_global_seed

    out = checkpoint_dir(ctx, spec)
    if (out / "model.zip").exists() and (out / "meta.json").exists():
        return out, 0
    out.mkdir(parents=True, exist_ok=True)
    set_global_seed(ctx.seed)
    params = dict(spec.get("params") or {})
    params.setdefault("eps_train", eps_train)
    variant = VariantConfig.from_spec(spec["kind"], params)
    tm = threat_model_for(ctx, variant.eps_train)
    model, meta = train_variant(ctx.make_env(), variant, PPOConfig.from_dict(ctx.train_cfg.get("ppo")),
                                np.asarray(ctx.obs_scale), tm, int(ctx.train_cfg["total_timesteps"]), ctx.gamma,
                                ctx.seed)
    model.save(out / "model.zip")
    meta.update({"env": ctx.env_name, "dt": ctx.dt, "env_kwargs": ctx.env_kwargs, "spec": spec,
                 "obs_scale": np.asarray(ctx.obs_scale).tolist()})
    write_json(out / "meta.json", meta)
    return out, int(meta["num_timesteps"])


def load_trained(ctx: CellContext, spec: dict[str, Any]):
    from stable_baselines3 import PPO

    d = checkpoint_dir(ctx, spec)
    if not (d / "model.zip").exists():
        raise FileNotFoundError(f"checkpoint missing: {d} (run the prepare stage first)")
    return PPO.load(d / "model.zip", device="cpu"), read_json(d / "meta.json")


def ensure_critic(ctx: CellContext, spec: dict[str, Any], controller: Any, critic_cfg: dict[str, Any]):
    """Fit (or load) the task-reward critic of a controller (attack proxy, Eq. (3))."""
    import torch

    from ..agents.q_critic import QCritic, fit_q_critic

    base = checkpoint_dir(ctx, spec) if spec["kind"] in TRAINABLE else (
        ctx.checkpoint_root / env_key(ctx.env_name, ctx.dt, ctx.env_kwargs) / spec_key(spec) / f"seed{ctx.seed}")
    path = base / "critic.pt"
    if path.exists():
        return QCritic.from_state_dict(torch.load(path, weights_only=False)), 0
    base.mkdir(parents=True, exist_ok=True)
    critic, info = fit_q_critic(ctx.make_env, controller, np.asarray(ctx.obs_scale), ctx.gamma,
                                n_episodes=critic_cfg.get("episodes", 10), iterations=critic_cfg.get("iterations", 20),
                                seed=50_000 + ctx.seed)
    torch.save(critic.state_dict(), path)
    write_json(base / "critic.json", info)
    return critic, info["n_transitions"]


def _lipschitz_of(controller: Any, base_spec: dict[str, Any], ctx: CellContext, model_meta: dict | None,
                  action_norm: Any, model: Any = None) -> tuple[float, bool]:
    """Sound L_hat of a base controller in scaled l_inf -> action_norm, and whether the map
    is stateless (Theorem 3 requirement)."""
    from ..agents.policies import mlp_spec_from_sb3

    assert ctx.obs_scale is not None
    kind = base_spec["kind"]
    if kind == "linear":
        return controller.lipschitz(ctx.obs_scale, action_norm), True
    if kind in ("ppo", "sa_ppo", "lipschitz_ppo", "ppo_adv"):
        assert model_meta is not None
        spec = mlp_spec_from_sb3(model, np.asarray(model_meta["input_scale"]), None, None)
        return mlp_lipschitz_bound(spec, ctx.obs_scale, action_norm), True
    if kind in ("iappo", "iappo_adv"):
        assert model_meta is not None
        observe_held = bool(model_meta.get("observe_held", True))
        scale_full = np.asarray(model_meta["input_scale"])
        spec = mlp_spec_from_sb3(model, scale_full, None, None, rows=slice(1, None))
        threat_full = np.concatenate([ctx.obs_scale, np.ones(scale_full.size - ctx.obs_scale.size)])
        return mlp_lipschitz_bound(spec, threat_full, action_norm), not observe_held
    raise ValueError(f"no Lipschitz bound for base kind {kind!r}")


def build_controller(spec: dict[str, Any], specs: dict[str, dict[str, Any]], ctx: CellContext, eps_eval: float,
                     ) -> tuple[Any, dict[str, Any]]:
    """Return (controller, info). ``info`` carries the certificate fields reported in the
    result rows (tau, L_hat, d, certified, reason, reimplementation flags)."""
    kind = spec["kind"]
    p = {**dict(spec.get("params") or {}), **dict((spec.get("params_by_env") or {}).get(ctx.env_name) or {})}
    env = ctx.make_env()
    low, high = env.action_space.low.astype(float), env.action_space.high.astype(float)
    act_dim = int(np.prod(env.action_space.shape))
    info: dict[str, Any] = {"controller_kind": kind}
    if kind in TRAINABLE:
        from ..agents.policies import SB3GatedController, SB3MeanController

        model, meta = load_trained(ctx, spec)
        info["reimplementation"] = bool(meta.get("reimplementation", False))
        c: Any
        if meta.get("gated"):
            sp = model.action_space
            c = SB3GatedController(model, np.asarray(meta["input_scale"]), sp.low, sp.high, act_dim,
                                   bool(meta.get("observe_held", True)), name=spec["id"],
                                   semantics=meta.get("semantics", "level"))
        else:
            c = SB3MeanController(model, np.asarray(meta["input_scale"]), low, high, name=spec["id"])
        c._tia_model, c._tia_meta = model, meta  # type: ignore[attr-defined]
        return c, info
    if kind == "linear":
        return LinearController(p["gain"], p.get("bias"), p.get("low", low), p.get("high", high), spec["id"]), info
    if kind == "ss_policy":
        return SSController(p["s"], p["S"], name=spec["id"]), info
    if kind == "reset_band":
        return ResetBandController(p["w"], p.get("target", 0.0), name=spec["id"]), info
    if kind == "avellaneda_stoikov":
        return AvellanedaStoikovController(**p, name=spec["id"]), info
    if kind == "dummy_zero":
        return ZeroController(act_dim), info
    if kind in WRAPPERS:
        base_spec = specs[spec["base"]]
        base, base_info = build_controller(base_spec, specs, ctx, eps_eval)
        info.update({f"base_{k}": v for k, v in base_info.items()})
        action_norm = p.get("action_norm", 1)
        semantics = env_attr(env, "action_semantics", "level")
        if kind == "hyrl":
            band = p.get("band")
            if band is None:
                band = calibrate_band(base, ctx.make_env, p.get("k_noise", 2.0), p.get("calibration_episodes", 3),
                                      seed=70_000 + ctx.seed)
            info.update({"band": float(band), "certified": False, "cert_d": p.get("cert_margin", float("nan")),
                         "cert_reason": "hysteresis band not tied to the attack budget",
                         "reimplementation": True})  # HyRL-style reimplementation, not the original code
            return HysteresisController(base, band, action_norm, spec["id"], semantics), info
        # CDZ (Algorithm 1)
        eps_cert = eps_eval if p.get("eps_cert", "match_attack") == "match_attack" else float(p["eps_cert"])
        margin = float(p.get("margin", 0.1))  # App. C: 10% of the observation std (scaled units)
        model, meta = getattr(base, "_tia_model", None), getattr(base, "_tia_meta", None)
        L_hat, stateless = _lipschitz_of(base, base_spec, ctx, meta, action_norm, model)
        policy = base.target_head() if base_spec["kind"] in ("iappo", "iappo_adv") else base
        L_source = p.get("L_source", "product_bound")
        L_used = L_hat
        if L_source == "empirical_slope":
            obs = _sample_observations(ctx, base, n=p.get("slope_samples", 20))
            L_used = max(empirical_local_slope(policy, obs, np.asarray(ctx.obs_scale), max(eps_cert, 1e-3),
                                               np.random.default_rng(ctx.seed)), 1e-9)
        w = DeadZoneWrapper(policy, L_used, eps_cert, margin, action_norm, semantics, L_source, stateless,
                            name=spec["id"])
        endo = env_attr(env, "endogenous_mask", None)
        cert = w.certificate
        info.update({"tau": cert.tau, "L_hat": L_hat, "L_used": L_used, "L_source": L_source, "eps_cert": eps_cert,
                     "cert_d": cert.d, "certified": cert.certified, "cert_reason": cert.reason,
                     "cert_exogenous_state": bool(endo is None or not np.any(endo))})
        return w, info
    raise ValueError(f"unknown controller kind {kind!r}")


def _sample_observations(ctx: CellContext, controller: Any, n: int = 20) -> np.ndarray:
    env = ctx.make_env()
    obs, _ = env.reset(seed=90_000 + ctx.seed)
    if hasattr(controller, "reset"):
        controller.reset()
    out = [obs]
    done = False
    while not done and len(out) < 10 * n:
        obs, _, term, trunc, _ = env.step(controller(obs))
        out.append(obs)
        done = term or trunc
    idx = np.linspace(0, len(out) - 1, num=min(n, len(out))).astype(int)
    return np.asarray(out, dtype=float)[idx]
