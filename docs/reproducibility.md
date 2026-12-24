# Reproducibility

## Seeds

* `utils.seeding.set_global_seed` seeds Python, numpy's global RNG and torch (one thread per worker); simulators and attacks take explicit `numpy.random.Generator` seeds.
* Training seeds are the config's `seeds` (5 by default). Evaluation episode seeds are `1,000,000 + 10,000 x seed + episode`, disjoint from training seeds. Attacks are reseeded per episode (`episode seed + 7919`).
* E3 uses separate generators for the mid price and for order flow, so changing the quotes does not change the price path (tested).

## Bit-for-bit reruns

`tests/test_reproducibility.py` runs the scripted smoke config and the reduced theory validation twice and compares `raw_results.csv`, `summary.csv` and the theory CSVs byte for byte; an RL variant (tiny PPO training and evaluation, separate checkpoint stores) does the same when torch is installed. Across machines, floating-point results of PPO training can differ with BLAS and CPU type; the run record stores package versions and hardware for that reason.

## Regenerating the draft's numerical validation

```
make reproduce-theory          # writes outputs/theory_main/ (about 30 CPU seconds)
```

The three CSVs are byte-identical to the draft's `results/theory/` files (`audits/evidence/theory_validation_regression.md`).

## Provenance rules

* Every run folder has `run_record.json`; `python -m tia.cli check-outputs` lists violations.
* `result_type` is exactly `synthetic_smoke_test` or `real_experiment`; smoke configs declare the former.
* `scripts/export_for_paper.py` exports only finished `real_experiment` runs whose evaluate stage completed.
* No result is written by hand: tables and plots are generated from result files.

## Resuming

All stages are idempotent. Trained checkpoints, critics and observation scales are cached; finished cells (`rows/<cell>.csv`) are skipped; the run record keeps the original start time and the list of completed stages.
