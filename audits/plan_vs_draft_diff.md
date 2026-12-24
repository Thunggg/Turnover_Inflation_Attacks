# Plan versus draft: confirmed differences

Plan: `R02_Turnover_Inflation_Attacks_plan.pdf` (2 pages). Draft: `paper/main.pdf` and LaTeX. The code implements the draft.

| # | Plan statement | Draft statement | Draft location | Consequence for the code | Question for the authors |
| --- | --- | --- | --- | --- | --- |
| 1 | Title "Turnover-Inflation Attacks and Certified Dead Zones" | "Draining the Fee Budget: Turnover-Inflation Attacks on Reinforcement-Learning Controllers and Certified Dead Zones" | title | README, package docstring and CLI help use the draft title | none |
| 2 | "Every known attack minimises return" | "almost always score lost return"; safety-cost, adversarial-reward and consumption attacks cited | Sec. 1 | none (positioning only) | none |
| 3 | Theorem A: extra cost "of order c L eps T/dt" | lower bound l eps p T/dt with directional gain l <= L and occupancy p; upper bound L(2 eps + rho(dt)) T/dt; pathwise form Eq. (5) | Thm 1, App. A | `theory/bounds.py` implements the draft constants; the validation reports the pathwise bound (column `lower_A`) | none |
| 4 | Theorem B with optimal width w*, threshold 2 eps vs w* | threshold 2 eps vs w for any reset band of width w (reset-to-trigger distance); ping-pong stated on the event A_m | Thm 2 | checks use w as defined in the draft | none |
| 5 | widening to about max(w*, 2 eps + margin) | exact excess formula for any w; w* + 2 eps highlighted | Prop 1 | `prop1_excess` implements the general formula; the robust band in the validation is w + 2 eps | none |
| 6 | Theorem C: tau >= 2 L eps, bound "via upcrossings or local time" | tau > 2 L eps (strict); pathwise bound by the oscillation count M_d; expectation bounds via quadratic variation; local time only a remark | Thm 3 | strict inequality enforced in `DeadZoneWrapper`; exact M_d by dynamic programming in `theory/oscillation.py` | none |
| 7 | (not in plan) | Proposition 2: one-sided (s,S) policies are immune; a two-sided inventory variant with costly returns is added to E2 | Sec. 6.3, 8.1 | two inventory environments (`inventory_one_sided`, `inventory_two_sided`) | the draft asks the authors to confirm this sharpening; repeated in TODO_IMPLEMENTATION.md |
| 8 | Experiments compare "SA-PPO, Lipschitz policies, HyRL-style hysteresis and the proposed wrapper" | adds PPO (undefended), IA-PPO, IA-PPO + adversarial training, CDZ on three bases; Lipschitz policy at two values of L | Sec. 8.1 | all implemented (SA-PPO and Lipschitz policy as reimplementations, reference code behind adapters) | which two values of L? (config default 1 and 4 in scaled units, flagged) |
| 9 | (not in plan) | the return-minimising critic attack as a reference attack | Sec. 8.1 | `attacks/return_attack.py` | none |
| 10 | (not in plan) | MuJoCo, Gymnasium, Stable-Baselines3 named as the software stack | Sec. 7 | Gymnasium API for all environments; PPO from Stable-Baselines3 (optional extra `[rl]`); MuJoCo optional extra `[mujoco]` | none |
| 11 | (not in plan) | numerical validation on a controlled diffusion and a Brownian band (Sec. 4, Figs. 3, 5, 6, Table 4) | Sec. 4, 8, App. B | ported from the scaffold to `experiments/theory_validation.py`, regenerating the draft CSVs byte for byte (see result_integrity_audit.md) | none |
| 12 | (not in plan) | CUSUM detectability study | Sec. 8.6 | `metrics/detection.py` | none |
| 13 | (not in plan) | sensitivity studies: eps grid, margin, K/kappa, eta | App. B | `configs/sensitivity/` | none |
| 14 | "market making with a fee budget (the student's simulator)" | "our simulator ... in the style of Avellaneda-Stoikov ... trading halts when the budget is exhausted" | Sec. 8.1, App. C | E3 implemented in-package; the student's simulator is not available, so `envs/market_making.py` is a new simulator written from the draft description, with an adapter slot for the original | is the student's simulator meant to replace E3? if so, provide it and use `baselines/external_wrappers.py`-style adapter `envs.market_making.ExternalMarketSimulatorAdapter` |

## Plan items the draft dropped

| Plan item | Status |
| --- | --- |
| "impulse control returns 0 ICLR 2027 papers" and other novelty evidence | not code; out of scope |
| WRAP, VSAD, Clawdrain, Perninge 2023, deep-hedging attacks as comparison points | positioning only in the draft (related work); no experiment uses them; `intentionally_out_of_scope` in the traceability file |
| "one RTX 5000 Ada 32 GB GPU" compute | replaced by EC2 guidance as requested by the code prompt |
