# Data formats

The paper uses no external dataset: every environment is a simulator defined in the draft and implemented in `tia.envs`. Nothing is downloaded. The only external inputs are optional reference policies (`docs/baseline_adapters.md`) and an optional external market simulator (not available; see below).

## Run folder (`outputs/<run_id>/`)

| File | Content |
| --- | --- |
| `run_record.json` | `run_id`, `result_type` (`synthetic_smoke_test` or `real_experiment`), `config` (resolved), `seeds`, `start_time`, `end_time`, `code_version` (`git_commit`, `content_hash`), `package_versions`, `hardware` (platform, machine, cpu_count, torch threads, GPU name; no host or user names), `solver_settings` (PPO settings, evaluation settings, `stages_completed`), `environment_steps`, `datasets` (empty), `outputs`, `label`, `notes` |
| `resolved_config.json` | the config after `extends` |
| `rows/<cell>.csv` | one row per evaluation episode of one cell |
| `raw_results.csv` | all rows |
| `summary.csv` | one row per (env, dt, controller, attack, eps, variant): `n_seeds`, and for each metric `<m>_mean`, `<m>_std` (population std over seeds), `<m>_ci_lo`, `<m>_ci_hi` (bootstrap over seeds), plus certificate and implementation fields |
| `plots/*.png` | previews (prefix `synthetic_smoke_test_` for synthetic runs) |

### Columns of `rows/*.csv` and `raw_results.csv`

* Per episode, clean and attacked (`_clean`, `_att`): `task_return`, `net_return`, `turnover`, `switches`, `fees`, `task_return_disc`, `steps`, `max_scaled_perturbation`.
* Induced (`_induced` = attacked minus clean on the same plant seed): `task_return`, `net_return`, `turnover`, `switches`, `fees`, `task_return_disc`; `reward_loss` = clean minus attacked task return.
* Certificate (when `eval.certificate` is true and the controller has a finite d): `cert_Md_att`, `cert_method` (`exact` or `greedy_upper`), `cert_switches_att`, `switch_ratio_att`, `cert_holds`.
* Detection (when `eval.detection` is set): `det_onset`, `det_alpha`, `det_fa_reward`, `det_fa_action`, `det_delay_reward`, `det_hit_reward`, `det_delay_action`, `det_hit_action`.
* Cell and controller fields: `env`, `dt`, `seed`, `controller`, `attack`, `eps`, `variant`, `controller_kind`, `base_controller_kind`, `tau`, `L_hat`, `L_used`, `L_source`, `eps_cert`, `cert_d`, `certified`, `cert_reason`, `cert_exogenous_state`, `band`, `attack_impl`, `reimplementation`, `obs_scale`, `gamma`, `result_type`, `episode_seed`.

## Theory-validation files (read by the paper's PGFPlots)

| File | Columns |
| --- | --- |
| `thmA_frequency.csv` | `dt, freq, to_clean, to_att, to_wr_att, lower_A, upper_A, loss_att, loss_wr_att, sw_wr_clean, sw_wr_att, sw_raw_att`, the same with `_std`, `boundC` |
| `thmB_phase.csv` | `ratio, eps, dt, count, count_std, rate, bound_i, pingpong` |
| `thmB_frequency.csv` | `dt, freq, count_clean, count_below, count_above, count_robust` |

## Files written into a copy of the paper (`export_for_paper.py`)

| File | Schema |
| --- | --- |
| `results/theory/*.csv` | as above (copied) |
| `results/theory/table_validation.tex` | Table 4 body rows: `freq & TO clean & TO att & TO DZ att & SW DZ att & loss DZ \\` |
| `results/theory/values.tex` | `\newcommand{\valThm...}{...}` for each number quoted in the text |
| `results/rl/main_table.csv`, `.tex` | finest dt, TIA-PGD, eps = 0.05: `turnover_induced`, `fees_induced`, `task_return_clean` mean and std per (env, controller); `.tex` holds Table 1 body rows in the draft's row order, best value per column in bold |
| `results/rl/ablation.csv`, `.tex` | Table 2 rows: induced turnover, attacked switches, clean task return (mean and std) per variant |
| `results/rl/rq4_adaptive.csv` | `ratio, cdz, hyst, cdz_std, hyst_std` (ratio = eps_att / eps_cert; values = switches / M_d), same first columns as the draft's placeholder |
| `results/rl/rq4_adaptive_all.csv`, `rq1_scaling.csv`, `rq3_certificate.csv`, `rq5_detection.csv`, `sensitivity_<name>.csv` | summaries for the text |
| `results/export_manifest.json` | run ids, code versions and files written |

## External market simulator (not available)

`envs.market_making.ExternalMarketSimulatorAdapter` documents the expected interface (`reset(seed) -> obs`, `step(bid_offset, ask_offset) -> (obs, task_reward, fee, done, info)` with `INFO_KEYS`) and a `tool.path` field. It raises until the simulator exists. The in-package E3 simulator follows the draft's description.
