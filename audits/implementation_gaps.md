# Implementation gaps

Every missing dependency, unverified baseline, ambiguous instruction and decision the draft
leaves open. Each item names its consequence and where it is handled. Items needing an
author decision are repeated in `TODO_IMPLEMENTATION.md`.

## Results not yet produced (by design)

| Gap | Consequence | How to close |
| --- | --- | --- |
| No RL benchmark run exists (Tables 1, 2; Fig. 7; RQ2, RQ4, RQ5 answers) | nothing in `outputs/` is a paper result; only synthetic smoke runs were executed locally | run the campaign on EC2 (`docs/ec2_experiment_guide.md`), then `scripts/export_for_paper.py` |
| Measured numbers are typed into the LaTeX, not macros | text numbers have no automatic provenance | `\input{results/theory/values.tex}` and replace each number by its macro (`audits/result_integrity_audit.md`) |

## External software and data

| Item | Status | Handling |
| --- | --- | --- |
| Stable-Baselines3 + PyTorch | optional extra `[rl]`; installed locally for tests | RL tests are marked `rl` and skip when absent |
| MuJoCo (Hopper-v5) | optional extra `[mujoco]`; installed locally | `test_hopper_frame_skip_and_wrapper` is marked `mujoco` |
| SA-PPO reference code (Zhang et al. 2020) | not vendored | `baselines/external_wrappers.py::SAPPOReferenceAdapter` (TorchScript + JSON schema, raises with a TODO); the default `sa_ppo` is a reimplementation (alternating SA regulariser on SB3 PPO), labelled `reimplementation = true` in every output |
| Lipschitz networks of Barbara et al. 2024 | not vendored | `LipschitzNetworkReferenceAdapter`; the default `lipschitz_ppo` projects each layer onto an l_inf row-norm ball so the product bound equals the target L (labelled reimplementation) |
| HyRL (de Priester et al. 2022) | not vendored | `HyRLReferenceAdapter`; the default `hyrl` is a hysteresis band of width k_noise x std of clean proposal changes (draft: "sized for natural noise"; k_noise = 2 chosen here) |
| The market-making simulator named in the plan ("the student's simulator") | not available; the draft defines its own simulator | E3 implemented in-package (`envs/market_making.py`); `ExternalMarketSimulatorAdapter` raises `NotImplementedError` with the expected interface |
| Real trading venues, brokers, production controllers | out of scope by policy | no adapter exists |

## Decisions the draft leaves open (made here, configurable)

| Decision | Choice | Where |
| --- | --- | --- |
| Base decision interval dt_0 per environment | E0 2^-6, E1 1/16, E2 1/4, E3 1/16, Pendulum 0.05, Hopper 0.032; grid dt_0 / 2^j, j = 0..4 | `envs/registry.py::ENV_SPECS` |
| Observation scale ("units of the observation std", Sec. 3) | std of each coordinate over 3 clean episodes of a zero policy, floor 1e-3, cached per (env, dt, kwargs) | `experiments/factory.py::obs_scale_for` |
| Attackable coordinates | exogenous coordinates only (E1 signal; E3 mid-price change); endogenous ones (weight, inventory, budget) are not written by the adversary | `envs/*.py::attackable_mask` |
| Per-step stealth budget | eta_step = eta / N against a fitted-Q one-step proxy; realised loss measured on paired rollouts | `attacks/tia_pgd.py`, `agents/q_critic.py` |
| Eq. (4) joint loss | alternating optimisation (PPO step, then SA regulariser step); SB3 unmodified | `agents/sb3_ppo.py` |
| Table 2 attack rows | evaluated against undefended PPO (audit P3) | `configs/rq5.yaml` |
| CDZ on IA-PPO | wraps the target head; certified only without the held-action input (audit P1) | `experiments/factory.py`, configs `*_nohold` |
| CDZ on E2 (impulse actions) | order placed only if larger than tau; never certified (audit P2) | `methods/dead_zone.py` |
| Certificate on E1, E2, E3 (coordinates that jump with the controller's actions) | pathwise check on the observed path; expectation bound not quoted (audit P6) | `cert_exogenous_state` column |
| First placement at k = 0 | excluded from the certificate count (audit P7) | `cert_switches_att` |
| Locomotion decision interval | Hopper: MuJoCo timestep 0.002, frame_skip = dt / 0.002; Pendulum: dt set on the env; rewards scaled by dt / dt_ref | `envs/locomotion.py` |
| Discount | gamma = exp(-beta dt) with beta per environment (App. C gives the form, not beta) | `envs/registry.py` |
| CUSUM calibration | threshold = (1 - alpha) quantile of clean-episode maxima on half the clean episodes; false alarms measured on the other half | `experiments/evaluation.py::_detection` |
| Seeds | 5 training seeds, 100 evaluation episodes per cell; evaluation seeds 1,000,000 + 10,000 x seed + episode, disjoint from training seeds | `configs/default.yaml`, `utils/seeding.py` |

## Approximations and limits of the checks

| Item | Note |
| --- | --- |
| Continuous-time results checked in discrete time | Theorem 1 and 3 bounds are evaluated on the decision grid; Proposition 1 Monte Carlo uses a continuity correction for discrete monitoring; refinement shown in `prop1_fd_convergence` |
| Theorem 1(iii), 3(iii) reward bounds | need l_Q (Assumption 4), unknown for learned policies; checked on finite MDPs only |
| Certificates of learned policies | product bound (sound, conservative); IBP available as a second sound method; empirical slope only in its ablation, never certified |
| mypy | runs with `python_version = 3.12` because numpy >= 2.3 ships stubs with 3.12 syntax; the code targets Python 3.11 (ruff `target-version = py311`) |
