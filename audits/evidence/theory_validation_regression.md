# Theory-validation regression (category (b) numbers)

Command (run from the repository root, CPU, no torch needed):

```
python -m tia.cli --outputs <out> theory-validate --config configs/theory_validation.yaml --run-id theory_main
python scripts/export_for_paper.py --input <out>/theory_main --paper-dir <copy of the paper folder>
```

Run record: `theory_main_run_record.json` in this folder (`result_type: real_experiment`,
content hash of `src/` at the time of the run, wall time 31.7 s on 2 CPU cores).

| File | Compared with | Result | sha256 (first 16 hex) |
| --- | --- | --- | --- |
| `thmA_frequency.csv` | draft `results/theory/thmA_frequency.csv` | byte-identical | 09303cdac5437258 |
| `thmB_phase.csv` | draft `results/theory/thmB_phase.csv` | byte-identical | dc1f86e3dfabfeb9 |
| `thmB_frequency.csv` | draft `results/theory/thmB_frequency.csv` | byte-identical | c1078500e46092a5 |
| `table_validation.tex` (export) | draft `appendix/additional_experiments.tex`, Table 4 rows | the four rows are identical | n/a |
| `values.tex` (export) | numbers quoted in the abstract, Sec. 4, Sec. 8.2 and Sec. 8.4 | every quoted number is reproduced (see `result_integrity_audit.md`) | n/a |

The unit test `tests/test_theory_checks.py::test_theory_validation_reproduces_draft_rows`
repeats a reduced version of this comparison (first rows of each file) in about one second,
and `tests/test_experiments.py::test_theory_value_macros_reproduce_draft_text_numbers`
checks the text numbers against the result files.

Old versus new values: identical (no difference in any byte). The scaffold column
`sw_raw_att` was written as N instead of counted (audit P5); the port counts and the count
equals N on every regenerated path, so the file is unchanged.
