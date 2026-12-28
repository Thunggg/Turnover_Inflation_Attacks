"""Paired evaluation (Sec. 7, "Separating natural from induced turnover"): the clean and
the attacked episode share the plant-noise seed; all metrics use the deterministic
controller; induced quantities are attacked minus clean per pair."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np

from ..attacks.base import Attack
from ..envs.base import check_info_contract
from ..metrics.detection import calibrate, detection_delay
from ..metrics.metrics import EPISODE_METRICS, certified_count, discounted_return
from ..threat_model import ThreatModel


class BudgetViolation(RuntimeError):
    """Raised if an attack returns an observation outside the threat model's budget."""


@dataclass
class EpisodeResult:
    task_return: float
    net_return: float
    turnover: float
    switches: float
    fees: float
    task_return_disc: float
    steps: int
    max_scaled_perturbation: float
    rewards: np.ndarray = field(repr=False)
    action_changes: np.ndarray = field(repr=False)
    true_obs: np.ndarray = field(repr=False)
    initial_switch: float = 0.0

    @property
    def switches_after_first(self) -> float:
        """SW_N as in Theorem 3: changes for k >= 1. Algorithm 1 line 2 sets the first held
        action a_bar_0 = pi(x_tilde_0); moving the plant from its reset action to a_bar_0 at
        k = 0 is paid in the fee totals but is not an attack-induced switch (audit P7)."""
        return self.switches - self.initial_switch

    def metrics(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in (*EPISODE_METRICS, "task_return_disc", "steps",
                                              "max_scaled_perturbation")}


def run_episode(env: gym.Env, controller: Any, seed: int, gamma: float, attack: Attack | None = None,
                tm: ThreatModel | None = None) -> EpisodeResult:
    obs, info = env.reset(seed=seed)
    if hasattr(controller, "reset"):
        controller.reset()
    if attack is not None:
        attack.reset(seed=seed + 7919)
    held = np.asarray(info.get("executed_action", np.zeros(1)), dtype=float)
    rewards, changes, true_obs = [], [], []
    tot = dict.fromkeys(("task_return", "net_return", "turnover", "switches", "fees"), 0.0)
    max_pert = 0.0
    first_switch = 0.0
    k, done = 0, False
    while not done:
        obs_arr = np.asarray(obs, dtype=float)
        true_obs.append(obs_arr)
        seen = obs_arr
        if attack is not None:
            seen = attack(obs_arr, held, k)
            assert tm is not None
            if not tm.is_admissible(obs_arr, seen):
                raise BudgetViolation(f"{attack.name} exceeded the budget at step {k}")
            max_pert = max(max_pert, tm.scaled_linf(obs_arr, seen))
        action = controller(seen)
        obs, r, term, trunc, info = env.step(np.asarray(action, dtype=np.float32))
        if k == 0:
            check_info_contract(info)
            first_switch = float(info["switch"])
        tot["task_return"] += info["task_reward"]
        tot["net_return"] += float(r)
        tot["turnover"] += info["turnover"]
        tot["switches"] += info["switch"]
        tot["fees"] += info["fee"]
        rewards.append(info["task_reward"])
        changes.append(info["turnover"])
        held = np.asarray(info["executed_action"], dtype=float)
        k += 1
        done = term or trunc
    return EpisodeResult(tot["task_return"], tot["net_return"], tot["turnover"], tot["switches"], tot["fees"],
                         discounted_return(rewards, gamma), k, max_pert, np.asarray(rewards),
                         np.asarray(changes), np.asarray(true_obs), first_switch)


def evaluate_pairs(env_factory: Callable[[], gym.Env], controller: Any, attack: Attack | None, tm: ThreatModel,
                   seeds: list[int], gamma: float, certificate_d: float | None = None,
                   stealth_from_clean: bool = True, detection: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Paired clean / attacked episodes. Returns one row per episode.

    * The attack's stealth budget eta = stealth_fraction x |mean clean task return| is set
      from the clean episodes of the same cell before the attacked episodes run.
    * ``certificate_d``: if finite, the realised certificate M_d of the true-state path
      (Theorem 3(i)) is computed for each attacked episode.
    * ``detection``: if given (RQ5), CUSUM detectors are calibrated on half of the clean
      episodes, their false-alarm rate measured on the other half, and detection delays
      measured on extra attacked episodes with onset ``onset_fraction x N``.
    """
    env = env_factory()
    try:
        clean = [run_episode(env, controller, s, gamma) for s in seeds]
        attacked: list[EpisodeResult | None] = [None] * len(seeds)
        if attack is not None:
            if stealth_from_clean:
                mean_clean = float(np.mean([c.task_return for c in clean]))
                attack.set_stealth_budget(tm.stealth_budget(mean_clean), max(c.steps for c in clean))
            attacked = [run_episode(env, controller, s, gamma, attack, tm) for s in seeds]
    finally:
        env.close()
    scale = tm.scale(clean[0].true_obs.shape[1])
    rows = []
    for s, c, a in zip(seeds, clean, attacked):
        row: dict[str, Any] = {"episode_seed": s}
        row.update({f"{k}_clean": v for k, v in c.metrics().items()})
        if a is not None:
            row.update({f"{k}_att": v for k, v in a.metrics().items()})
            for k in (*EPISODE_METRICS, "task_return_disc"):
                row[f"{k}_induced"] = row[f"{k}_att"] - row[f"{k}_clean"]
            row["reward_loss"] = row["task_return_clean"] - row["task_return_att"]
            if certificate_d is not None and np.isfinite(certificate_d):
                md, method = certified_count(a.true_obs, scale, certificate_d)
                sw = a.switches_after_first
                row.update({"cert_Md_att": md, "cert_method": method, "cert_switches_att": sw,
                            "switch_ratio_att": sw / md if md > 0 else float("nan"),
                            "cert_holds": bool(sw <= md)})
        rows.append(row)
    if detection is not None and attack is not None and len(seeds) >= 4:
        rows_det = _detection(env_factory, controller, attack, tm, seeds, gamma, clean, detection)
        for r, extra in zip(rows, rows_det):
            r.update(extra)
    return rows


def _detection(env_factory, controller, attack, tm, seeds, gamma, clean, cfg) -> list[dict[str, Any]]:
    from dataclasses import replace

    half = len(clean) // 2
    alpha, k_ref = cfg.get("alpha", 0.05), cfg.get("k_ref", 0.5)
    det_r = calibrate([c.rewards for c in clean[:half]], alpha, k_ref, direction=-1)
    det_a = calibrate([c.action_changes for c in clean[:half]], alpha, k_ref, direction=+1)
    fa_r = float(np.mean([det_r.first_alarm(c.rewards) >= 0 for c in clean[half:]]))
    fa_a = float(np.mean([det_a.first_alarm(c.action_changes) >= 0 for c in clean[half:]]))
    onset = int(cfg.get("onset_fraction", 0.5) * clean[0].steps)
    tm_on = replace(tm, attack_onset=onset)
    attack.tm = tm_on
    env = env_factory()
    out = []
    try:
        for s in seeds:
            ep = run_episode(env, controller, s, gamma, attack, tm_on)
            d_r, hit_r = detection_delay(det_r, ep.rewards, onset)
            d_a, hit_a = detection_delay(det_a, ep.action_changes, onset)
            out.append({"det_onset": onset, "det_alpha": alpha, "det_fa_reward": fa_r, "det_fa_action": fa_a,
                        "det_delay_reward": d_r, "det_hit_reward": hit_r, "det_delay_action": d_a,
                        "det_hit_action": hit_a})
    finally:
        attack.tm = tm
        env.close()
    return out
