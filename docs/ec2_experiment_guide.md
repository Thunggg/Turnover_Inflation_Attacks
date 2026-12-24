# EC2 experiment guide

All stages are CPU-bound (small MLP policies, simulators, Monte Carlo). A GPU is not needed. Instance classes below are suggestions: compute-optimised instances with many vCPUs (for example the c7i/c7a/c6i families) and 50 GB of disk.

## Setup (once)

```
git clone <anonymised artifact> tia && cd tia        # or unpack dist/tia_artifact.zip
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[all]"
pytest -q                                             # about a minute; everything should pass
python -m tia.cli plan --config configs/rq1.yaml configs/rq2.yaml configs/rq3.yaml configs/rq4.yaml configs/rq5.yaml
```

No dataset, model or credential has to be provisioned: every environment is a simulator in the package, and MuJoCo is installed from PyPI by the `mujoco` extra. Optional: exported reference baselines (`docs/baseline_adapters.md`).

## Run order

`bash scripts/run_all_ec2.sh` runs the parts below in this order with fixed run ids (`<part>_main`), resumes after an interruption, uses `WORKERS` processes (default: vCPUs - 1) and logs to `outputs/logs/<part>.log`. Parts can be selected: `bash scripts/run_all_ec2.sh rq2 rq3`. Run parts one after another on one checkpoint store: later parts reuse earlier trainings, and two parts training the same checkpoint at the same time would race.

## Cost estimates

Derived, not measured on EC2. Inputs: job counts from `tia plan`; PPO throughput measured in the 2-core development container with one torch thread per process (about 1,500 environment steps/s for plain PPO and 300 steps/s for adversarial or SA training, at the finest dt); evaluation cost measured there (one clean + attacked episode pair of 2,560 steps: 8.2 s under TIA-PGD, 10 s under TIA-Adaptive, 0.5 s under TIA-Alt). Critic fitting is not included. Training is shared between parts, so the sum over parts overstates the total; record measured wall times here after the first run.

| Part | Config | Cells | PPO trainings (1e6 steps each) | Training core-hours | Evaluation core-hours | Suggested instance | Command | Output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| theory | `configs/theory_validation.yaml` | n/a | 0 | 0 | about 0.01 (31.7 s measured) | any | `make reproduce-theory` | `outputs/theory_main/thm*.csv` |
| verify | (none) | 41 checks | 0 | 0 | minutes | any | `python -m tia.cli verify-theory --full --run-id verify_main` | `outputs/verify_main/theory_checks.{csv,md}` |
| rq1 | `configs/rq1.yaml` | 1,200 | 150 | 28 | 68 | 32-64 vCPU | `make reproduce-rq1 WORKERS=63` | `outputs/rq1_main/summary.csv` |
| rq2 | `configs/rq2.yaml` | 1,500 | 900 | 389 | 161 | 64-96 vCPU | `make reproduce-rq2 WORKERS=95` | `outputs/rq2_main/summary.csv` |
| rq3 | `configs/rq3.yaml` | 1,600 | 400 (mostly shared with rq2) | up to 222 | 90 | 64 vCPU | `make reproduce-rq3 WORKERS=63` | `outputs/rq3_main/summary.csv` |
| rq4 | `configs/rq4.yaml` | 240 | 20 (shared) | up to 4 | 80 | 32 vCPU | `make reproduce-rq4 WORKERS=31` | `outputs/rq4_main/summary.csv` |
| rq5 | `configs/rq5.yaml` | 50 | 20 | 15 | 10 | 16-32 vCPU | `make reproduce-rq5 WORKERS=31` | `outputs/rq5_main/summary.csv` |
| sens_eps | `configs/sensitivity/eps_grid.yaml` | 60 | 5 (shared) | 1 | 14 | 16 vCPU | `bash scripts/run_all_ec2.sh sens_eps` | `outputs/sens_eps_main/summary.csv` |
| sens_margin | `configs/sensitivity/margin.yaml` | 30 | 5 (shared) | 1 | 8 | 16 vCPU | `bash scripts/run_all_ec2.sh sens_margin` | `outputs/sens_margin_main/summary.csv` |
| sens_fee | `configs/sensitivity/fee_ratio.yaml` | 45 | 30 | 6 | 10 | 16 vCPU | `bash scripts/run_all_ec2.sh sens_fee` | `outputs/sens_fee_main/summary.csv` |
| sens_eta | `configs/sensitivity/eta.yaml` | 30 | 5 (shared) | 1 | 7 | 16 vCPU | `bash scripts/run_all_ec2.sh sens_eta` | `outputs/sens_eta_main/summary.csv` |

Rough total, counting shared training once: about 450 training and 450 evaluation core-hours, that is roughly 15 hours on a 64-vCPU instance. Treat this as an order of magnitude.

## Stages of one part

```
python scripts/run_experiment.py --config configs/rq2.yaml --stage prepare  --run-id rq2_main --workers 63
python scripts/run_experiment.py --config configs/rq2.yaml --stage run      --run-id rq2_main --workers 63
python scripts/run_experiment.py --config configs/rq2.yaml --stage evaluate --run-id rq2_main
```

`prepare` estimates observation scales, trains every PPO variant and fits the critics the attacks need; `run` writes `rows/<cell>.csv` per cell; `evaluate` writes `raw_results.csv` and `summary.csv`. Each stage can be repeated; finished work is skipped.

## After the runs

```
python -m tia.cli check-outputs
python scripts/make_plots.py --input outputs/rq2_main
cp -r <paper folder> paper_copy
python scripts/export_for_paper.py --input outputs/theory_main outputs/rq1_main outputs/rq2_main \
       outputs/rq3_main outputs/rq4_main outputs/rq5_main outputs/sens_*_main --paper-dir paper_copy
```

Then follow `TODO_IMPLEMENTATION.md` (macros for text numbers, Fig. 7 source, author decisions P1-P7).

## Monitoring and failures

* `tail -f outputs/logs/rq2.log`; the number of files in `outputs/rq2_main/rows/` against the cell count from `tia plan` shows progress.
* An interrupted instance: start it again and rerun the same command; trained checkpoints (`outputs/checkpoints/`) and finished cells are reused.
* Copy `outputs/` (run folders and `checkpoints/`) to durable storage before terminating the instance.
