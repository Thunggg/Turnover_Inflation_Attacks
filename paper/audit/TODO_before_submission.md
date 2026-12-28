# Submission Readiness & Audit Status

## Completed Pre-Submission Items

1. **Full experimental execution (`tia` & `v2`):**
   - Numerical validation: `41/41` checks passed (`outputs/verify_main/theory_checks.csv`).
   - Core SB3 RL benchmark: `1,040` trained policies/critics across `4,755` core evaluation cells (`951` summary rows × `5` seeds) + `450` audit/IBP/CUSUM cells (`150` Assumption 4, `150` CDZ-IBP, `90` CDZ-IBP adaptive, `60` 5-detector CUSUM) = `5,205` total seed-level cells.
   - Independent PyTorch/NumPy cross-validation (`r02_v2_unified`, 5 seeds `0..4`, `results/v2/`): Exp 1–5 completed with `0` NaN/Inf.
2. **Numerical & claim audit (A1–A9):**
   - Verified `120/120` stateless global-CDZ cells certified under Theorem 3 (`40/40` state-dependent `cdz_iappo_adv` cells flagged uncertified despite `0.00` switch ratio).
   - Synchronized `CDZ-IBP` `ibp_dfee_std`, added `Lipschitz (L=4)` to Table 1 (`tab:main`), added `CDZ on PPO` to Table 3 (`tab:dt4`), standardized non-negative `\textbf{}` highlighting, aligned $\hat L/\tau$ and cell counts, and clarified within-budget bounds for `2.89e6` switches.
3. **USENIX style & LaTeX:**
   - Official `usenix-2020-09.sty` in place (UTF-8 BOM stripped).
   - All figures compiled via `pgfplots` (`figures/pgfplots_results.tex`, `figures/pgfplots_v2.tex`) directly from `results/` CSVs.

## Remaining Submission / Post-Acceptance Items

1. **Anonymised artifact repository link:** Insert final anonymised URL in `sections/open_science.tex` before camera-ready/artifact submission.
2. **Institutional ethics confirmation:** Confirm institutional exemption/outcome in `sections/ethics.tex` if required by the venue.
3. **After acceptance:** Populate author names, affiliations, acknowledgements, funding, and de-anonymised artifact URL.
