# Result-integrity audit

Every number in the draft's abstract, text, tables and data figures, classified as
(a) analytical, reproduced by a calculation or theory-check script;
(b) a pilot measurement with a script and raw output in the scaffold, ported here so that it
regenerates the number, old and new values compared;
(c) a pilot claim with no script or raw output (`unverified draft claim`);
(d) placeholder or planned, which the code must produce and never copies.

No draft macro holds a measured value: the measured numbers are typed into the LaTeX. The
exporter writes `results/theory/values.tex` with one macro per quoted number
(`\valThmA...`, `\valThmB...`, `\valThmC...`), computed from the result files. To give the
text provenance, `\input` that file and replace each typed number with its macro
(TODO for the authors; this repository never edits the paper).

## Counts

| Category | Count | Where |
| --- | --- | --- |
| (a) analytical | 7 | three abstract claims (Theorems 1-3); (L eps)^2 T = 0.025; "doubles with every fourfold increase"; Theorem 3(ii) bound 4,400; Theorem 2(i) bound curve of Fig. 5 |
| (b) pilot with script and raw output, regenerated identically | 49 quoted values + 3 data files | abstract (7), introduction (2), Sec. 4 (9), Sec. 8.2 (4), Sec. 8.4 (7), Table 4 (20 cells); data of Figs. 3, 5, 6 |
| (c) unverified draft claim | 0 | none found |
| (d) placeholder or planned | 132 cells + 1 figure + 4 pending statements | Table 1 (96 empty cells), Table 2 (24 empty cells), Fig. 7 (12 values in `results/placeholder/rq4_adaptive.csv`), abstract "RL benchmark numbers pending", answers to RQ2, RQ4, RQ5 |

## (a) Analytical

| Location | Statement | Reproduced by |
| --- | --- | --- |
| Abstract, Thm 1 | turnover of order eps T / dt at reward loss O(L eps) | `theory/checks.py` (`thm1_*`, `lemma3_*`), all hold |
| Abstract, Thm 2 | phase transition at 2 eps = w | `thm2_*`, `test_methods.py::test_band_phase_transition_small_instance` |
| Abstract, Thm 3 | tau > 2 L eps bounds switches by M_d for every dt | `thm3_*`, all hold pathwise |
| Sec. 4 | tracking loss (L eps)^2 T = 0.025 | closed form; also measured (b): 0.0250006 at dt = 2^-12 |
| Sec. 4 | attacked/clean factor doubles with every fourfold frequency increase | 2 L eps T / dt against clean turnover of order T / sqrt(dt); the CSV follows it at fine dt |
| Sec. 8.4 | Theorem 3(ii) bound = 4,400 (b = 2, sigma = 1, d = 0.1) | `theory.bounds.thmC_expected_bound`; column `boundC`; macro `\valThmCBound` |
| Fig. 5 | dash-dotted bound of Theorem 2(i) | `theory.bounds.thmB_upper`; column `bound_i` |

## (b) Pilot measurements, regenerated

Script: `tia.experiments.theory_validation` (port of the scaffold's `theory_sim.py` with
identical arithmetic and random draws), config `configs/theory_validation.yaml`. Raw output in
the scaffold: `paper/results/theory/*.csv`. Old and new values: byte-identical
(`audits/evidence/theory_validation_regression.md`).

| Location | Draft value | Source column | Regenerated | Macro |
| --- | --- | --- | --- | --- |
| Abstract, Sec. 4, Intro | 8.0x | to_att / to_clean at freq 4096 | 8.0 | `\valThmATurnoverRatio` |
| Abstract, Sec. 4 | 511 | to_clean (510.599) | 511 | `\valThmATurnoverClean` |
| Abstract, Sec. 4 | 4,096 | to_att (4095.88) | 4,096 | `\valThmATurnoverAttacked` |
| Abstract, Sec. 4, Intro, Sec. 8.4 | 0.025 | loss_att | 0.025 | `\valThmALossAttacked` |
| Abstract, Sec. 4 | 88 | to_wr_att (88.1271) | 88 | `\valThmATurnoverWrapped` |
| Abstract, Sec. 8.2 | 279 | thmB_phase count, dt = 0.001, eps/w = 0.45 | 279 | `\valThmBCountBelow` |
| Abstract, Sec. 8.2 | 5,273 | same, eps/w = 0.55 | 5,273 | `\valThmBCountAbove` |
| Sec. 4 | 12.96 vs 12.85 | to_att, to_clean at dt = 1/2 | 12.96, 12.85 | `\valThmACoarseTurnover*` |
| Sec. 4 | 46 times lower | to_att / to_wr_att (46.48) | 46 | `\valThmAWrapperReduction` |
| Sec. 4, Sec. 8.4 | 0.048 | loss_wr_att | 0.048 | `\valThmALossWrapped` |
| Sec. 8.2 | 36.9 clean interventions | count at eps = 0, dt = 0.001 | 36.9 | `\valThmBCountClean` |
| Sec. 8.2 | 9,865 of 10,000 | count at eps/w = 0.60; T / dt | 9,865; 10,000 | `\valThmBCountSixty`, `\valThmBSteps` |
| Sec. 8.4 | 40,960 | sw_raw_att (= N, counted; audit P5) | 40,960 | `\valThmASwitchesRaw` |
| Sec. 8.4 | 414 and 227 | sw_wr_att, sw_wr_clean | 414, 227 | `\valThmASwitchesWrapped*` |
| Sec. 8.4 | "about ten" | boundC / sw_wr_att (10.6) | 11 after rounding | `\valThmCBoundSlack` |
| Sec. 8.4 | 99% reduction | 1 - sw_wr_att / sw_raw_att | 99 | `\valThmASwitchReductionPct` |
| Table 4 | 20 cells (freq 2, 32, 512, 4096) | thmA_frequency.csv | identical rows | `results/theory/table_validation.tex` |
| Figs. 3, 6 | data series | thmA_frequency.csv | byte-identical file | file copy |
| Fig. 5 | data series | thmB_phase.csv, thmB_frequency.csv | byte-identical files | file copy |

## (d) Placeholders and planned results

| Location | Status in the draft | Produced by | Paper file |
| --- | --- | --- | --- |
| Table 1 | "to be filled", all cells empty | `configs/rq2.yaml` (finest dt, TIA-PGD, eps = 0.05) | `results/rl/main_table.tex` (+ `.csv`) |
| Table 2 | "to be filled", all cells empty | `configs/rq5.yaml` (one variant per row) | `results/rl/ablation.tex` (+ `.csv`) |
| Fig. 7 | "placeholder", hypothesis curves in `results/placeholder/rq4_adaptive.csv` | `configs/rq4.yaml` | `results/rl/rq4_adaptive.csv` (same columns `ratio,cdz,hyst`); repoint `\figAdaptive` and delete the placeholder note |
| Abstract | "RL benchmark numbers pending" | `configs/rq1.yaml` to `rq5.yaml` | text, after the runs |
| RQ2, RQ4, RQ5 answers | "pending" | as above | text, after the runs |
| RQ1, RQ3 RL parts | hypotheses ("our hypothesis is ...") | `configs/rq1.yaml`, `configs/rq3.yaml` | `results/rl/rq1_scaling.csv`, `rq3_certificate.csv` |

The placeholder file is never read by the code (`tests/test_no_fake_results.py`), and none of
its values appear in code or configs. Hypotheses in the text (for example "smooth-policy
defenses lower induced turnover by a constant factor") are not numbers and are not
classified; they must be replaced by the measured answers.

## Integrity tooling

* `run_record.json` in every run folder, `result_type` exactly `synthetic_smoke_test` or `real_experiment`.
* `python -m tia.cli check-outputs` and `tests/test_no_fake_results.py`: every result file under `outputs/` sits in a folder with a complete run record.
* `scripts/export_for_paper.py` refuses synthetic runs, runs without `end_time`, and RL runs whose evaluate stage has not completed.
* Synthetic previews carry "synthetic smoke-test output, not a paper result" in the title and the prefix `synthetic_smoke_test_` in the file name.
