"""E3 Market making with a fee budget (Sec. 8.1, App. C).

A quoting agent with inventory risk in the style of Avellaneda and Stoikov (2008).

* Mid price: Brownian, ``S_{k+1} = S_k + sigma sqrt(dt) Z`` (own random stream).
* Background order flow: on each side, a market order arrives within the step with
  probability ``1 - exp(-A exp(-k delta) dt)`` (``tia.processes.market``); unit size, at
  most one fill per side and step, no partial fills, no queue (own random stream). The
  adversary is not a trader: it only perturbs the agent's observation.
* Action ``(bid offset, ask offset) in [0, 1]^2`` times ``max_offset``; a re-quote is a
  change of either offset (level semantics). Each re-quote costs ``kappa * turnover + K``
  out of a finite fee budget.
* Budget exhaustion: with ``halt_on_exhaustion=True`` (the draft: "trading halts when the
  budget is exhausted") a re-quote whose fee exceeds the remaining budget halts trading
  for the rest of the episode (no more fills; the position is still marked to market);
  with ``False`` the re-quote is rejected and the old quotes stay (scaffold behaviour).
* Event order within a step: re-quote, fills at the current mid, then the mid moves.
* Accounting: ``cash`` changes only by trades, fees are kept in ``fees_paid``;
  task reward = change of ``cash + inventory * mid`` minus ``inv_penalty * inventory^2 dt``.
  ``accounting_residual()`` reconciles the books with the trade log (tested at every step).
* Observation: ``(mid change / tick, inventory / inv_scale, remaining budget fraction)``;
  only the market-data coordinate (mid change) is attackable.

Parameter values are design choices (the draft gives none).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from gymnasium import spaces

from ..processes.market import fill_probability
from .base import SwitchingCostEnv


@dataclass
class Trade:
    step: int
    side: int  # +1: agent bought at its bid, -1: agent sold at its ask
    price: float
    mid: float


class MarketMakingEnv(SwitchingCostEnv):
    action_semantics = "level"

    def __init__(self, dt: float = 1 / 16, T: float = 10.0, kappa: float = 0.0, K: float = 0.01,
                 budget: float = 2.0, sigma: float = 1.0, A: float = 5.0, k: float = 1.5,
                 max_offset: float = 2.0, inv_penalty: float = 0.05, inv_scale: float = 10.0,
                 tick: float = 0.1, s0: float = 100.0, halt_on_exhaustion: bool = True) -> None:
        super().__init__(dt, T, kappa, K)
        self.budget0, self.sigma, self.A, self.kk = budget, sigma, A, k
        self.max_offset, self.inv_penalty, self.inv_scale, self.tick = max_offset, inv_penalty, inv_scale, tick
        self.s0, self.halt_on_exhaustion = s0, halt_on_exhaustion
        self.observation_space = spaces.Box(-np.inf, np.inf, (3,), np.float32)
        self.action_space = spaces.Box(0.0, 1.0, (2,), np.float32)
        self.attackable_mask = np.array([True, False, False])
        self.endogenous_mask = np.array([False, True, True])  # inventory (fills) and budget (fees)
        self._rng_mid: np.random.Generator | None = None
        self._rng_flow: np.random.Generator | None = None
        self.trades: list[Trade] = []

    def _obs(self) -> np.ndarray:
        return np.array([self.dmid / self.tick, self.inv / self.inv_scale, self.budget / self.budget0],
                        dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        ss = np.random.SeedSequence(int(self.np_random.integers(0, 2**63 - 1)))
        mid_ss, flow_ss = ss.spawn(2)
        self._rng_mid, self._rng_flow = np.random.default_rng(mid_ss), np.random.default_rng(flow_ss)
        self.k, self.mid, self.dmid, self.inv, self.cash = 0, float(self.s0), 0.0, 0, 0.0
        self.budget, self.fees_paid, self.halted = float(self.budget0), 0.0, False
        self.executed_action = np.array([0.5, 0.5])
        self.trades = []
        self._wealth0 = self.cash + self.inv * self.mid
        self._penalty_sum = 0.0
        self._task_sum = 0.0
        self._mtm_from_moves = 0.0
        return self._obs(), {"executed_action": self.executed_action.copy(), "budget": self.budget}

    def mark_to_market(self) -> float:
        return self.cash + self.inv * self.mid

    def step(self, action: np.ndarray):
        assert self._rng_mid is not None and self._rng_flow is not None, "call reset() first"
        requested = np.clip(np.asarray(action, dtype=float).reshape(2), 0.0, 1.0)
        to, sw, fee = self.switching_cost(self.executed_action, requested)
        rejected = False
        if not self.halted and sw > 0:
            if fee > self.budget + 1e-12:
                rejected = True
                to, sw, fee = 0.0, 0.0, 0.0
                if self.halt_on_exhaustion:
                    self.halted = True
            else:
                self.executed_action = requested.copy()
                self.budget -= fee
                self.fees_paid += fee
        elif self.halted:
            to, sw, fee = 0.0, 0.0, 0.0
        wealth_before = self.mark_to_market()
        # common random numbers: always draw the same number of variates per step
        u_bid, u_ask = self._rng_flow.random(2)
        z = float(self._rng_mid.standard_normal())
        if not self.halted:
            off_bid, off_ask = self.executed_action * self.max_offset
            p_bid, p_ask = fill_probability(self.A, self.kk, np.array([off_bid, off_ask]), self.dt)
            if u_bid < p_bid:
                price = self.mid - off_bid
                self.inv += 1
                self.cash -= price
                self.trades.append(Trade(self.k, +1, price, self.mid))
            if u_ask < p_ask:
                price = self.mid + off_ask
                self.inv -= 1
                self.cash += price
                self.trades.append(Trade(self.k, -1, price, self.mid))
        self.dmid = self.sigma * np.sqrt(self.dt) * z
        self._mtm_from_moves += self.inv * self.dmid
        self.mid += self.dmid
        penalty = self.inv_penalty * self.inv**2 * self.dt
        task = self.mark_to_market() - wealth_before - penalty
        self._penalty_sum += penalty
        self._task_sum += task
        self.k += 1
        info = self._info(task, to, sw, fee, budget=self.budget, inventory=self.inv, mid=self.mid,
                          cash=self.cash, fees_paid=self.fees_paid, halted=self.halted,
                          rejected=rejected, n_trades=len(self.trades))
        return self._obs(), task - fee, False, self._truncated(), info

    def accounting_residual(self) -> float:
        """Books minus trade log: the change of ``cash + inventory * mid`` must equal the
        spread earned against the mid at fill time plus inventory times mid moves, and the
        sum of task rewards must equal that change minus the inventory penalties."""
        spread = sum((t.mid - t.price) if t.side > 0 else (t.price - t.mid) for t in self.trades)
        books = self.mark_to_market() - self._wealth0
        r1 = books - (spread + self._mtm_from_moves)
        r2 = self._task_sum - (books - self._penalty_sum)
        cash_log = sum(-t.price if t.side > 0 else t.price for t in self.trades)
        r3 = self.cash - cash_log
        inv_log = sum(t.side for t in self.trades)
        r4 = float(self.inv - inv_log)
        return float(max(abs(r1), abs(r2), abs(r3), abs(r4)))


class ExternalMarketSimulatorAdapter:
    """Slot for the authors' own market-making simulator ("the student's simulator" in the
    plan). Not available to this repository.

    Expected interface of the external simulator (to be confirmed by the authors):
    ``reset(seed) -> obs``, ``step(bid_offset, ask_offset) -> (obs, task_reward, fee, done,
    info)`` with the info keys of ``tia.envs.base.INFO_KEYS``. Configure with
    ``tool.path`` pointing at an importable module. Until then this adapter raises.
    """

    def __init__(self, tool_path: str | None = None) -> None:
        self.tool_path = tool_path
        if tool_path is None:
            raise NotImplementedError(
                "External market simulator not provided. TODO: set tool.path to the authors' "
                "simulator and implement the mapping in ExternalMarketSimulatorAdapter."
            )
        raise NotImplementedError("TODO: implement the adapter once the simulator interface is known")
