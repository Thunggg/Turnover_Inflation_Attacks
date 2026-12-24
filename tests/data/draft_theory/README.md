# Reference files for the theory-validation regression test

Copies of the draft's `paper/results/theory/*.csv` (the files read by
`figures/pgfplots_results.tex` and Table 4). They are not inputs of any computation:
`tests/test_theory_checks.py::test_theory_validation_reproduces_draft_rows` regenerates
the first rows with `tia.experiments.theory_validation` and asserts the CSV lines are
identical, and `audits/evidence/theory_validation_regression.md` records the full rerun.
