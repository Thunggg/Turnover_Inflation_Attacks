# R02 Paper Writing Bundle (`experimental_results/` + `paper/`)

This bundle contains all experimental outputs and the full LaTeX source folder (`paper/`) for the USENIX Security paper:
**"Draining the Fee Budget: Turnover-Inflation Attacks on Reinforcement-Learning Controllers and Certified Dead Zones"**.

## Folder Structure

### 1. `experimental_results/`
- **`results_paper_v2/` (PRIMARY / LATEST v2 RESULTS — 5 seeds `0..4`)**
  - Raw CSVs: `exp1_portfolio.csv`, `exp2_inventory.csv`, `exp3_market_making.csv`, `exp4_rl_control.csv`
  - Aggregated summaries: `summary_exp1_portfolio.csv`, `summary_exp2_inventory.csv`, `summary_exp3_market_making.csv`, `summary_exp4_rl_control.csv`, `summary_exp5_stealth_detection.csv`
  - Human-readable summary & config: `summary_report.txt`, `run_config.json` (`version: r02_v2_unified`)
  - Figures (`.png` & `.pdf`): `figures/fig1_portfolio_scaling.*`, `fig2_phase_transition.*`, `fig3_rl_control_scaling.*`, `fig4_stealth_detection.*`
- **`ec2_tia_paper_results/`**
  - Exported `tia` pipeline paper tables and theory CSVs (`rl/main_table.*`, `rl/ablation.*`, `rl/rq1_scaling.csv`, `rl/rq3_certificate.csv`, `rl/rq4_adaptive*.csv`, `rl/rq5_detection.csv`, `rl/sensitivity_*.csv`, `theory/thmA_frequency.csv`, `theory/thmB_*.csv`, `theory/table_validation.tex`, `theory/values.tex`).
- **`ec2_tia_outputs/`**
  - Full `tia` EC2 run directories (`rq1_main`–`rq5_main`, `sens_*_main`, `theory_main`, `verify_main`, `smoke_rl`, `checkpoints_smoke`).
- **`results_paper_v1/`**
  - Earlier v1 `results_paper` run (kept only for reference; prefer `results_paper_v2/` for Exp 1–5).

### 2. `paper/` (LaTeX Source Project)
- Entry point: `paper/main.tex`
- Sections: `paper/sections/*.tex`
- Appendices: `paper/appendix/*.tex`
- Figures / TikZ / pgfplots: `paper/figures/*.tex`
- Embedded results / tables: `paper/results/`
- Bibliography & style: `paper/references_verified.bib`, `paper/usenix-2020-09.sty`, `paper/usenix-compat.sty`
- Audits: `paper/audit/*`

## Instructions for AI
1. Use `experimental_results/results_paper_v2/` (especially `summary_report.txt`, `summary_exp1..5.csv`, and `figures/`) together with `experimental_results/ec2_tia_paper_results/` and `experimental_results/ec2_tia_outputs/` as the source of ground-truth experimental numbers.
2. Update the LaTeX files, tables, and figures inside `paper/` so every claim, number, table, and figure aligns strictly with the recorded experimental results.
3. Return a complete, compilable `.zip` archive of the updated `paper/` directory.
