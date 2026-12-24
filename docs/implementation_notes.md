# Implementation notes

## Architecture

* **Threat model first.** `tia.threat_model.ThreatModel` holds the budget (eps in units of the per-coordinate observation scale), the attackable mask, knowledge, adaptivity, knowledge of the defense, stealth fraction, objective and onset. Attacks call `ThreatModel.project` on every output and `run_episode` re-checks admissibility and raises `BudgetViolation`, so no attack can exceed its budget silently.
* **Environments** subclass `envs.base.SwitchingCostEnv` (or use `envs.locomotion.SwitchingCostWrapper`) and report `task_reward`, `fee`, `turnover`, `switch` and `executed_action` in `info` (`INFO_KEYS`). The reward seen by the agent is task reward minus fee. All pass `gymnasium.utils.env_checker.check_env`.
* **Controllers** are callables `obs -> action` with `reset()`; stateful ones (wrappers, hysteresis, IA-PPO) expose their held action. `attacks.base.target_view` gives a white-box attacker the wrapped policy, its torch actor, the threshold and the held action.
* **Experiments** are described entirely by YAML. `experiments.runner` expands a config into cells (env, dt, seed, controller, attack, eps, or Table 2 variants), plans unique trainings and critics, runs cells in worker processes (one torch thread each) and aggregates. Checkpoints are shared between configs, keyed by environment, dt, kwargs hash, controller-spec hash and seed.
* **Integrity.** `utils.provenance.RunRecord` is written for every run; `experiments.demo.scan_outputs` and `tests/test_no_fake_results.py` reject result files without a complete record; `experiments.export_paper_data` refuses synthetic or unfinished runs.

## Reuse of the drafting scaffold (`paper/code/`)

The drafting scaffold (19 files, package `tia/`) was read before the design. Its numbers were not trusted until a script here regenerated them.

| Scaffold file | Reused logic | New location | Change |
| --- | --- | --- | --- |
| `tia/theory_sim.py` | bounded-OU path simulation, alternating attack, dead zone on paths, reset-band interventions, aggregation into the three CSVs | `processes/diffusions.py::bounded_ou_paths`, `methods/dead_zone.py::dead_zone_path`, `methods/band_policy.py::reset_band_interventions`, `experiments/theory_validation.py` | identical arithmetic and random draws (byte-identical CSVs); `sw_raw_att` is counted instead of set to N (audit P5); paths per seed 300 as in App. B (audit P4) |
| `tia/envs.py` | fee function, portfolio, inventory and market-making environments, actuator-cost wrapper | `envs/base.py`, `envs/portfolio.py`, `envs/inventory.py`, `envs/market_making.py`, `envs/locomotion.py` | rebuilt on the Gymnasium API with seeds, info contract, attackable and endogenous masks, accounting identity, separate RNG streams, dt-correct MuJoCo frame skip |
| `tia/attacks.py` | alternating, outward, finite-difference and PGD attacks with dual ascent | `attacks/` | threat-model projection, scaled budgets, best-iterate PGD, gated surrogate, adaptive attacker added |
| `tia/wrapper.py` | dead-zone wrapper | `methods/dead_zone.py` | certificate object, soundness conditions, impulse mode |
| `tia/iappo.py` | gated action wrapper | `methods/iappo.py` | held-action input optional (audit P1), impulse mode |
| `tia/controllers.py` | linear, (s,S), hysteresis, SB3 controllers | `baselines/`, `methods/band_policy.py`, `agents/policies.py` | band calibration, Lipschitz export to `MLPSpec` |
| `tia/evaluate.py`, `run_rq.py`, `train.py`, `make_tables.py`, `smoke_test.py` | paired rollouts, RQ loops, training, table writing | `experiments/`, `agents/sb3_ppo.py`, `scripts/` | config-driven resumable runner, run records, exporter with provenance checks |
| `configs/rq*_*.yaml` | experiment grids | `configs/` | complete hyperparameters, seeds, budgets; smoke versions |

## Design choices worth knowing

* **Observation scale.** The draft measures eps "in units of the observation standard deviation". The scale of each coordinate is estimated once per (environment, dt, kwargs) from clean episodes and cached next to the checkpoints, so attacks, training and certificates use the same numbers. The network input is the observation divided by the same scale, so the Lipschitz bound in scaled units is the product bound of the network weights.
* **Certificate reporting.** `DeadZoneWrapper.certificate` records tau, eps, L_hat, d, the source of L_hat and the reasons it is not certified. RQ3 rows carry `cert_switches_att` (switches after the first placement) next to `cert_Md_att` (exact dynamic programme, or the sound greedy upper bound on long paths).
* **Attack fallback.** When a controller has no differentiable actor (scripted controllers, wrappers around them), `tia_pgd` uses a gradient-free signed coordinate search over the corners of the admissible box with the same objective and dual ascent. The class actually used is written to `attack_impl`.
* **Discounting.** gamma = exp(-beta dt), so the effective horizon in time is the same at every decision interval.
* **Detection (RQ5).** CUSUM statistics on the per-step task reward and on the per-step action change; thresholds are calibrated on half of the clean episodes of a cell to a target false-alarm rate, and false alarms are measured on the other half.
