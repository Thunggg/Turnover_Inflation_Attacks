# Draining the Fee Budget: Turnover-Inflation Attacks on Reinforcement-Learning Controllers and Certified Dead Zones

Artifact code for the paper of the same title (USENIX Security 2027 submission, anonymised). Package name: `tia`.

> No paper-level experimental results are claimed by this repository unless real benchmark outputs are generated and their provenance is recorded.

> This repository does not automatically download datasets or run paper-level experiments. Real experiments are intended to be executed on EC2 after the required datasets, benchmarks, models, and credentials are manually provisioned.

**Dual use.** The repository contains attacks that raise the switching costs (fees, ordering costs, actuator wear) of controllers by perturbing their observations. As the paper's ethics section states, documenting the attack together with a certified defense and a cheap monitor reduces risk more than withholding it. The attack code exists only to evaluate defenses: it targets local simulators and local models, and nothing in the repository connects to a trading venue, broker, exchange API, production control system or third-party service. Adapters for such systems are out of scope and will not be added.

**Paper inconsistencies (read before using the results).** Three settings of the draft fall outside Theorem 3, and the code reports them as uncertified rather than silently certifying them: CDZ on IA-PPO with the held-action input (P1), CDZ on impulse orders in E2 (P2), and the expectation bound on E1/E2/E3, whose observations contain coordinates that jump with the controller's own actions (P6). Details and author questions: `audits/math_to_code_audit.md`, `TODO_IMPLEMENTATION.md`.

## What the paper claims and where the code is

| Paper object | Code | Check |
| --- | --- | --- |
| Eq. (1) switching cost, Eq. (2) threat model | `envs/base.py`, `threat_model.py` | `tests/test_envs.py`, `tests/test_attacks.py` |
| TIA-Alt, TIA-PGD (Eq. 3), TIA-Adaptive, return attack | `attacks/` | `tests/test_attacks.py` |
| IA-PPO, adversarial training (Eq. 4) | `methods/iappo.py`, `agents/sb3_ppo.py` | `tests/test_methods.py`, `tests/test_agents.py` |
| Algorithm 1 (certified dead zone) | `methods/dead_zone.py` | `tests/test_methods.py` |
| Lipschitz bound L_hat, IBP, empirical slope | `methods/lipschitz.py` | `tests/test_methods.py` |
| Lemmas 1-3, Theorems 1-3, Corollary 1, Propositions 1-2, Remark 1, Definition 1 | `theory/bounds.py`, `theory/oscillation.py`, `theory/checks.py` | `tests/test_theory_checks.py`, `tia verify-theory` (41 of 41 checks hold) |
| Numerical validation: Figs. 3, 5, 6, Table 4 | `experiments/theory_validation.py` | regenerates the draft's CSVs byte for byte |
| E0 controlled diffusion, E1 portfolio, E2 inventory, E3 market making, E4 Pendulum/Hopper | `envs/` | `tests/test_envs.py` (Gymnasium `check_env`, fee accounting, market-making accounting identity) |
| Baselines: PPO, SA-PPO, Lipschitz policy, HyRL-style hysteresis | `agents/`, `baselines/` | `tests/test_baselines.py`, `tests/test_agents.py` |
| Metrics, seed statistics, CUSUM detection | `metrics/` | `tests/test_metrics.py` |
| RQ1-RQ5, ablations, sensitivity | `configs/`, `experiments/runner.py` | `tests/test_experiments.py` |
| Tables 1, 2, Fig. 7 and text numbers | `experiments/export_paper_data.py` | `tests/test_experiments.py`, `tests/test_no_fake_results.py` |

The full mapping (71 rows, with status) is `audits/paper_to_code_traceability.csv`; the command and file for every table and figure are in `docs/paper_figure_mapping.md`.

## Installation

Python 3.11 or newer.

```
pip install -e ".[dev]"            # core + tests (numpy, scipy, pandas, gymnasium, matplotlib)
pip install -e ".[rl]"             # + torch, stable-baselines3 (PPO and its variants)
pip install -e ".[mujoco]"         # + MuJoCo (Hopper)
pip install -e ".[all]"            # everything
```

`requirements.txt` lists the full CPU stack; `requirements-gpu.txt` is optional (the paper's 2 x 64 MLPs train on CPU).

## Quick start (synthetic demo, CPU, under a minute, no torch)

```
python scripts/run_synthetic_demo.py --config configs/synthetic_demo.yaml
```

It runs the numerical theory checks, a reduced theory validation, the scripted-controller grid (simulators, attacks, defenses, certificate, detection, aggregation) and matplotlib previews. Output: `outputs/synthetic_demo/`. Every file there is labelled "synthetic smoke-test output, not a paper result" (run record, file names of the previews, plot titles).

Other entry points:

```
python -m tia.cli --help
python -m tia.cli verify-theory [--full]                   # checks of every formal result
python -m tia.cli plan --config configs/rq2.yaml           # cells, trainings, timesteps (no work)
python scripts/run_experiment.py --config configs/smoke/rq2_smoke.yaml --stage all --run-id smoke_rq2
python scripts/make_plots.py --input outputs/smoke_rq2 --output outputs/smoke_rq2/plots
python -m tia.experiments.run_rq4 --smoke                  # per-RQ entry points: run_rq1 ... run_rq5
```

## Real runs on EC2

```
pip install -e ".[all]"
make reproduce-theory                                       # Figs. 3, 5, 6, Table 4 (about 30 CPU seconds)
WORKERS=32 bash scripts/run_all_ec2.sh                      # theory, checks, RQ1-RQ5, sensitivity; resumable
python scripts/export_for_paper.py --input outputs/theory_main outputs/rq1_main outputs/rq2_main \
       outputs/rq3_main outputs/rq4_main outputs/rq5_main --paper-dir <copy of the paper folder>
```

Each part runs in three resumable stages (`prepare`: observation scales, PPO trainings, critics; `run`: one job per cell; `evaluate`: aggregation). Rerunning with the same `--run-id` skips finished work. Instance sizing, derived run times and expected files: `docs/ec2_experiment_guide.md`.

## Folder structure

```
configs/          default.yaml (base), rq1-rq5.yaml, theory_validation.yaml, synthetic_demo.yaml,
                  ablations/ (one Table 2 row each), sensitivity/, smoke/ (tiny versions), ec2/campaign.yaml
src/tia/
  threat_model.py  cli.py
  processes/       bounded OU, Brownian increments, gamma demand, fill model, Avellaneda-Stoikov quotes
  envs/            E0-E4 Gymnasium environments, registry and decision-interval grids
  methods/         dead zone (Alg. 1), Lipschitz bounds and IBP, IA-PPO, band and (s,S) policies
  attacks/         TIA-Alt, TIA-PGD (+ gradient-free fallback), TIA-Adaptive, return attack, outward push
  agents/          SB3 PPO variants (PPO, SA-PPO, Lipschitz, IA-PPO, adversarial), policy export, FQE critic
  baselines/       scripted controllers, hysteresis, dummies (tests only), external reference adapters
  metrics/         turnover, fees, switches, certificate count, seed statistics, CUSUM
  theory/          closed forms, oscillation count, finite MDP, ODE solver, numerical checks
  experiments/     runner, factory, evaluation, theory validation, export, previews, demo, run_rq*.py
  utils/           logging, seeding, io, provenance (run records), validation
scripts/          run_synthetic_demo.py run_experiment.py export_for_paper.py make_plots.py
                  run_all_ec2.sh make_anonymous_archive.py
tests/            one file per component (pytest)
docs/             implementation notes, data format, baseline adapters, reproducibility, EC2 guide, figure map
audits/           spec, traceability, plan vs draft, math audit, gaps, result integrity, evidence/
outputs/          run folders (each with run_record.json); empty in the repository
```

## Implemented components

* **Attacks:** TIA-Alt (black box), TIA-PGD with the smooth switching surrogate and dual ascent on the stealth budget (torch; a gradient-free coordinate search is used when the controller has no differentiable actor, recorded as `attack_impl`), TIA-Adaptive (knows the wrapper threshold and held action, plans two steps), return-minimising critic attack, outward push for bands, random attack.
* **Defenses:** certified dead zone (Algorithm 1) with a certificate object stating why a setting is or is not certified; IA-PPO (hold-or-shift head); adversarial training (Eq. 4, alternating optimisation); Lipschitz-constrained PPO; SA-PPO; HyRL-style hysteresis.
* **Metrics:** turnover, switches, fees, task and net return (paired clean/attacked rollouts on the same plant seed), reward loss, per-episode certificate count M_d, detection delay and false alarms of CUSUM monitors; mean and population std over seeds, bootstrap CIs, IQM with stratified bootstrap.
* **Simulators:** controlled diffusion (Sec. 4), portfolio with proportional and fixed fees (E1), one- and two-sided (s,S) inventory with gamma demand (E2), market making with exponential fill intensities, separate RNG streams for mid price and order flow, and a fee budget that halts trading (E3), Pendulum and Hopper with actuator switching costs at a chosen decision interval (E4).

## Configuration guide

Configs are YAML with `extends:` (string or list, relative paths; dictionaries merge, lists replace). Main keys: `rq`, `result_type` (`real_experiment` or `synthetic_smoke_test`), `seeds`, `eps`, `envs` (per environment: `dts` = `grid` or a list, `dt_select` = `all|finest|coarsest`, `kwargs`, optional `name` for aliases), `controllers` (id, kind, base, params), `attacks` (id, kind, params), `evaluate_envs|controllers|attacks` (selectors), `variants` (Table 2 rows), `train` (PPO budget and hyperparameters, App. C), `critic`, `eval` (episodes, certificate, detection). Configs never execute shell commands.

## Reproducibility

Every run writes `outputs/<run_id>/run_record.json`: code version (git commit or content hash of `src/`), resolved config, seeds, package versions, hardware (no host or user names), start and end time, solver settings, environment steps, completed stages and `result_type`. Seeds control Python, numpy, torch, the simulators and every sampler; evaluation seeds are disjoint from training seeds. Smoke reruns are bit-identical (`tests/test_reproducibility.py`). See `docs/reproducibility.md`.

## Limitations and known gaps

* No RL benchmark has been run; Tables 1-2 and Fig. 7 are placeholders in the draft and must come from EC2 runs.
* SA-PPO, the Lipschitz policy and HyRL-style hysteresis are reimplementations (labelled `reimplementation` in outputs); adapters for the original code are provided as stubs (`docs/baseline_adapters.md`).
* Eq. (4) is optimised in alternating steps, not as one joint loss.
* Theorems 1(iii) and 3(iii) need the action-Lipschitz constant of the task value, which is unknown for learned policies; they are checked on finite MDPs only.
* Full list: `audits/implementation_gaps.md`, `TODO_IMPLEMENTATION.md`.

## Tests and checks

```
pytest -q                     # whole suite, about a minute on 2 CPU cores; RL and MuJoCo tests skip if absent
ruff check .
mypy src
python -m tia.cli check-outputs
make anonymous-archive        # dist/tia_artifact.zip without _backup/, _paper_src/, outputs/
```

## License

MIT (`LICENSE`). Cite as in `CITATION.cff`.
