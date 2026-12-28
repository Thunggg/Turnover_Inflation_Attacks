# tia: turnover-inflation attacks and certified dead zones

Code for the paper "Draining the Fee Budget: Turnover-Inflation Attacks on
Reinforcement-Learning Controllers and Certified Dead Zones".

Every script writes CSV files under `../results/`. The LaTeX tables and PGFPlots figures read
those files, so placeholders are replaced by re-running the scripts, not by retyping numbers.

## What has been run and what has not

| Part | Status | Command |
| --- | --- | --- |
| Numerical validation of Theorems A, B, C | run; CSVs in `results/theory/` | `python -m tia.theory_sim --out ../results/theory --seeds 5 --paths 300` |
| Environments, attacks (Alt, Outward, finite-difference), dead zone, paired evaluation | run with scripted controllers | `python -m tia.smoke_test` |
| PPO / IA-PPO / adversarial training (`tia/train.py`), `TIAPGD` (torch), `run_rq.py` | written, NOT run (no torch in the build environment) | `python -m tia.smoke_test --rl`, then the RQ commands below |
| SA-PPO and Lipschitz-constrained baselines | not included: train with their reference implementations and load through `SB3Mean`-style adapters | see TODO in `run_rq.py` |
| SA-PPO smoothness regulariser inside adversarial training (alpha_1 term) | TODO in `tia/train.py` | |

## Layout

```
tia/theory_sim.py   synthetic diffusions; Figures 2, 4, 5 and Table 3 of the paper
tia/envs.py         E1 portfolio, E2 inventory, E3 market making, E4 switching-cost wrapper
tia/attacks.py      TIAAlt, TIAOutward, TIAFiniteDiff (also the adaptive variant), TIAPGD
tia/wrapper.py      DeadZone (Algorithm 1), certified bound, Lipschitz bound
tia/iappo.py        gated action wrapper (hold / shift) for impulse-aware PPO
tia/controllers.py  scripted references, HyRL-style hysteresis, SB3 adapters
tia/train.py        PPO, IA-PPO, adversarial training
tia/evaluate.py     paired clean / attacked rollouts, metrics, CSV writer
tia/run_rq.py       runs one config file
tia/make_tables.py  aggregates run CSVs into the files the paper reads
configs/rq*.yaml    one config per research question
```

## Reproducing the paper

```
pip install -r requirements.txt
python -m tia.theory_sim --out ../results/theory --seeds 5 --paths 300   # ~1 min, CPU
python -m tia.smoke_test                                                 # ~10 s, CPU
python -m tia.run_rq configs/rq1_scaling.yaml
python -m tia.run_rq configs/rq2_defenses.yaml
python -m tia.run_rq configs/rq3_certificate.yaml
python -m tia.run_rq configs/rq4_adaptive.yaml
python -m tia.run_rq configs/rq5_ablation.yaml
python -m tia.make_tables ../results/rl/rq2_defenses.csv ../results/rl/main_table.csv
cd .. && latexmk -pdf main.tex
```

After the RL runs, point `\figAdaptive` in `figures/pgfplots_results.tex` to
`results/rl/rq4_adaptive.csv`, fill Tables 1 and 2 from `results/rl/main_table.csv` and
`results/rl/ablation.csv`, and delete the placeholder notes.

## Frequency sweeps

E1-E3 take `dt` directly. For Pendulum and Hopper, `make_env(name, repeat=r)` repeats each
action `r` times on a base environment created with `frame_skip=1`; sweep
`repeat in {16, 8, 4, 2, 1}` and set `dts` in the config accordingly (the runner passes `dt`
only to E1-E3; adapt `run_rq.py` for E4, marked TODO).

## Expected run time (estimates, not measurements)

Hardware assumed: one RTX 5000 Ada (32 GB) and a multi-core CPU. PPO with small MLPs on
state-based tasks is CPU-bound; the GPU mainly helps PGD attacks in batch.

| Experiment | Runs | Estimate |
| --- | --- | --- |
| theory_sim | 1 | 1 min |
| RQ1 (5 envs x 5 dt x 5 seeds, 1M steps each) | 125 trainings | 1-2 days with 8 parallel workers |
| RQ2 (adds 4 controllers) | 500 trainings | 4-6 days; reduce to 3 dt values first |
| RQ3, RQ4 (reuse RQ2 checkpoints if saved) | evaluation only | a few hours |
| RQ5 (one env, highest frequency) | about 40 trainings | half a day |

Memory use is far below 32 GB GPU / 41 GB RAM for all runs. Save checkpoints in RQ2 and
load them in RQ3-RQ5 (checkpoint saving is not implemented in `run_rq.py`; marked TODO).
