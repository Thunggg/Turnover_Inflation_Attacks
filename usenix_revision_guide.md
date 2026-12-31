# USENIX Security Revision & Patch Guide: Turnover-Inflation Attacks (TIA) & Certified Dead Zones (CDZ)

*Draining the Fee Budget: Turnover-Inflation Attacks on Reinforcement-Learning Controllers and Certified Dead Zones*

**Current USENIX Readiness · 3.0/5 · Borderline Major Revision (no longer outright Reject-Risk, but several internal contradictions remain).**
The strongest defensible contribution is the *pair* "smoothness bounds action size, not action count (Thm 1) + the 2ε = w band threshold (Thm 2) + the pathwise 2ε-margin dead-zone certificate (Thm 3 (i))", demonstrated on the quiet-when-clean victims and the Pendulum enforced-stealth cell. The #1 decision-blocking issue is **headline-to-table misalignment**: the abstract's "1.00×–1.02×" fee ratio for Portfolio/Inventory/Market Making contradicts the text's two-sided Inventory 1.16× (689→800), and several attacked-vs-clean returns move in the "wrong" direction (attacked return > clean return) without explanation. Most fixes are rewrites/re-aggregations from existing CSVs; only 2–3 optional experiments (Section 6) would materially raise the score.

[1. Triage Scorecard](#1-triage-scorecard) · [2. Priority-0 Fatal Fixes](#2-priority-0-fatal-fixes) · [3. Section-by-Section Rewrite Plan](#3-section-by-section-rewrite-plan) · [4. Tables, Figures & Math Patches](#4-tables-figures--math-patches) · [5. Mandatory USENIX Policy Drafts](#5-mandatory-usenix-policy-drafts) · [6. Scope Trade-Off Matrix](#6-scope-trade-off-matrix) · [7. Execution Checklist](#7-execution-checklist)

**Audit Scope.**
- File: `paper/main.pdf` (+ LaTeX sources in `paper/sections/*.tex`, `paper/appendix/*.tex`, result CSVs under `paper/results/rl/`, which I read directly; raw per-episode logs were **not** re-aggregated here).
- Total pages: **26**. Main body (through §11 Conclusion): **13 pages** (Conclusion on p. 13) → at the USENIX limit with **zero slack**; Ethics Considerations and Open Science start on p. 14 (correctly outside the limit).
- Page anchors: Abstract p. 1; §8 Evaluation starts p. 9; §9 Discussion p. 12; Fig. 6, §10 Related Work, §11 Conclusion p. 13. Table-level pages marked `[VERIFY page]` where I did not re-render.
- Glossary: **TO** = turnover (sum of ‖aₖ−aₖ₋₁‖₁); **ΔTO** = attacked − clean TO; **SW** = number of action changes; **Net = G − Fee** (G = task return excluding fees); **CDZ** = global certified dead zone; **CDZ-IBP** = local interval-bound-propagation dead zone; **quiet-when-clean** = victim that switches rarely without attack.

---

## 1. Triage Scorecard

| ID | USENIX Security Dimension | Status | Exact Location | Fix Type | Est. Effort |
|---|---|---|---|---|---|
| D1 | Mathematical & cross-table consistency | FAIL | Abstract p.1 vs §8.2 (Inventory 1.16×); Table 1 vs Table 4 (`tab:ops`) vs Table 10 (`tab:ablation`) Portfolio PPO Net −0.20 / −0.152 / −0.17 | Log audit / Rewrite | Med |
| D2 | Threat model & adaptive adversary | WARN | §3, §8.2(2), §8.5 | Rewrite / Exp | Med |
| D3 | Internal invariant vs. external risk | WARN | Prop. 3(i) "0 violations" §8.3 (RQ3), Fig. 6 p.13 | Rewrite | Low |
| D4 | Executable algorithm & systems lifecycle | WARN | Alg. 1 (CDZ), CDZ-IBP initial-action/tie rules, impulse semantics | Spec / Trace | Med |
| D5 | Statistical validity & run manifest | FAIL | Table 1 (no CI in main text), paired-seed sets differ (100 vs 50 vs 25 ep) | Log audit / Table | Med |
| D6 | Baselines, utility & claim alignment | WARN | Hopper/Pendulum utility loss; Tuned-DB beats CDZ-IBP on Portfolio | Narrow / New Exp | Med |
| D7 | Page limit (≤13p) & double-blind anonymity | WARN | Body = 13.0p, no slack; **repo hygiene risk (`ec2/*.pem`)** | Trim / Scrub | Low |
| D8 | Mandatory `Ethics Considerations` | PASS (minor) | p. 14 | Drop-in Draft | Low |
| D9 | Mandatory `Compliance with the Open Science Policy` | WARN | p. 14 ("No artifact is withheld") | Drop-in Draft | Low |

---

## 2. Priority-0 Fatal Fixes

### P0-1: Abstract fee-ratio range contradicts the evaluation text
- **Where:** `p. 1 (Abstract)`, `§8.2 item (1)`, `Table 1 (tab:main)`.
- **What Is Broken (Proof):** Abstract: "(vs. 1.00×–1.02× on noisy-when-clean raw Portfolio/Inventory/Market Making)". §8.2 (1): Portfolio clean/attacked fee 0.373→0.381 (=1.02×), Market Making 2.00→2.00 (=1.00×), but **two-sided Inventory 689→800 = 800/689 = 1.161×**. Therefore the printed range 1.00–1.02× cannot contain Inventory. (Table 1 prints Inventory TO 5.19→160.8 = 31.0×, which the abstract also omits.)
- **How to Fix:** Recompute ratios from `paper/results/rl/rq2_summary_ec2.csv` (`fees_att_mean / fees_clean_mean`, controller `ppo`, attack `tia_pgd`, dt = Δ₀/4) for all five tasks; propagate to Abstract, §1, §8.2, §11 Conclusion.
- **Drop-In Patch:**
  - **Current:** `"(vs. 1.00×–1.02× on noisy-when-clean raw Portfolio/Inventory/Market Making)"`
  - **Replace With:**
    > (vs. 1.00×, 1.02× and 1.16× on raw Market Making, Portfolio and two-sided Inventory, whose clean policies already pay fees at 31–100% of steps)

### P0-2: Attacked return exceeds clean return in several cells—stealth metric is not reported as a constraint
- **Where:** `Table 1 (Hopper PPO 3.07k→3.42k; CDZ-IBP on PPO Hopper 1.03k→1.44k; HyRL Hopper 1.88k→2.66k)`, `§8.2 (1)`, appendix Table `tab:main_std`.
- **What Is Broken (Proof):** For Hopper PPO, ΔG/|G_clean| = (3.07k−3.42k)/3.07k = −11.4% (attacked return is *higher*). For CDZ-IBP on PPO: (1.03k−1.44k)/1.03k = −39.5%; HyRL −41.7%. Stds are ±0.58k and ±0.94k, i.e., comparable to the gap. A "stealth" claim needs |loss| ≤ η *and* the clean/attacked pairing must be the same episodes; negative loss of this size signals either (a) unpaired episode sets, (b) different initial-state seeds clean vs. attacked, or (c) genuine noise-induced exploration benefit. As printed, a reader cannot tell.
- **How to Fix:** (1) Confirm in `src/experiments/evaluation.py` that clean and attacked rollouts share env seeds per episode `[VERIFY_FROM_LOG: per-episode env_seed equality clean vs attack]`. (2) Report **paired difference ± 95% CI over the 5 seed-level means** (not over pooled episodes). (3) Define stealth as a one-sided test: *loss ≤ η·|G_clean|* with the CI upper bound.
- **Drop-In Patch:**
  - **Current:** `"Note Pendulum and two-sided Inventory raw PPO exceed η=1% under unconstrained TIA-PGD"`
  - **Replace With:**
    > We report the paired relative return loss ΔG/|G_clean| (positive = loss; mean ± 95% CI over 5 seed means). A cell is called *stealthy* only if the upper CI bound is ≤ η = 1%. Negative values (attacked > clean) indicate no measurable loss but are not evidence of a benefit; cells whose CI width exceeds η are marked "inconclusive" (‡).

### P0-3: "Real exchange ticks" overstates the Binance replay
- **Where:** `§8.5 (Binance paragraph)`, `Table 5 (tab:casestudy)`, Abstract p.1, Conclusion p.13.
- **What Is Broken (Proof):** The data are **1-second klines** (aggregate OHLCV bars), not exchange ticks or an order book. Fills, queue position and fees are simulated. The victim is a **scripted linear policy** π(x) = −1.5x (L=1.5; 2Lε = 2·1.5·0.04 = 0.12, consistent). 10,000 s / 25 sessions × 400 s = 10,000, so sessions are *contiguous* non-overlapping blocks of one contiguous history—serially correlated, so 25 sessions ≠ 25 independent samples. The calendar window is not stated `[AUTHOR_TO_CONFIRM: start/end UTC of the 10,000 bars]`.
- **How to Fix:** Replace "real exchange ticks" with "historical 1-second klines"; add the window, a block-bootstrap CI over the 25 sessions, and state explicitly that the attack is a synthetic additive tick spoof applied to the replayed price.
- **Drop-In Patch:**
  - **Current:** `"On real exchange ticks, every configuration with τ<2Lε ... suffers 100% session budget exhaustion"`
  - **Replace With:**
    > On historical 1-second Binance BTCUSDT klines (`[AUTHOR_TO_CONFIRM: UTC window]`; 25 contiguous 400 s sessions, so sessions are serially correlated and we report block-bootstrap 95% CIs), with simulated fills and a synthetic ±ε spoof on the observed price, every band with τ < 2Lε exhausted its budget in 100% of sessions (`[VERIFY_FROM_LOG: bootstrap CI of exhaustion rate]`). This is a scripted linear policy, not a learned one; it validates the *threshold law* of Theorem 2/3, not RL attack strength.

### P0-4: Inconsistent values for the same quantity across Tables 1, 4, 10 (and rounding)
- **Where:** `Table 1 (p. 10 [VERIFY page])`, `Table 4 tab:ops`, `Table 10 tab:ablation`, §8.2 (1), Fig. captions.
- **What Is Broken (Proof):** Portfolio raw PPO Net (attacked): −0.20 (Table 1), −0.152 (Table 4), −0.17 (Table 10). Pendulum raw PPO fee attacked 6.14 (Table 1) vs 6.06 (Table 4/text "6.06→0.48 = 12.6×": 6.06/0.48 = 12.6 ✓. but Table 1 says 6.14/0.479 = 12.8×). Clean Portfolio fee 0.37 (Table 1) vs 0.373 (text). Captions admit "separate seed set", but three differing values for the headline victim remain confusing.
- **How to Fix:** Choose **one** evaluation set (the 5 seeds × 100 ep of Table 1) as canonical. Regenerate Table 4 and Table 10 from the same CSV rows (`rq2_summary_ec2.csv`), or relabel Table 4/10 as "independent replication, different episode seeds" and put Table-1-vs-replication differences in one footnote.
- **Drop-In Patch:**
  - **Current:** `"Separate 50-ep paired seed set from Table 1."`
  - **Replace With:**
    > All main-text tables use the same 5 training seeds and the same 100 evaluation episodes per seed (episode seeds 1000–1099). Tables 4 and 10 report an *independent replication* on episode seeds 2000–2049; differences from Table 1 (e.g., Portfolio PPO attacked Net −0.20 vs −0.152) quantify evaluation-set variance and are within the reported ±std.  `[VERIFY_FROM_LOG: actual episode seed ranges]`

### P0-5: Headline defense claim mixes configurations and is ambiguous on utility
- **Where:** Abstract p.1; §8.2 "Same-base effects" paragraph; Table 1.
- **What Is Broken (Proof):** "CDZ-IBP cuts ΔTO 70.3% on the same base (37.0→11.0)": (37.0−11.0)/37.0 = 70.3% ✓ — but this is Hopper only, Lipschitz L=4. On Pendulum CDZ-IBP(PPO) attacked return is −461 vs −244 for raw PPO (−89% worse in |G| terms: (461−244)/244). Under the paper's own Net, the defense is worse than none on both locomotion tasks (Hopper 3.42k vs 1.44k on PPO). The positive defense result exists only for **quiet-when-clean** victims and the scripted replay. The abstract is honest about this at the end but leads with a mixed bag.
- **How to Fix:** Pre-declare one configuration (μ_a selected on 10 clean validation episodes from {0.02, 0.05, 0.10}; same rule for all tasks, including Table 1's default μ_a = 0.02 or replace it) and report a single "defense-value" row per task: ΔFee, ΔG_clean, ΔNet_att with CI. State a **break-even weight** w* such that Net = G − w·Fee makes the defense neutral.
- **Drop-In Patch:**
  - **Replace With (new paragraph in §8.2):**
    > *Break-even fee weight.* Using Net_w = G − w·Fee, CDZ-IBP improves attacked Net_w over the undefended victim iff w > w* = ΔG_att / ΔFee_att. From Table 1: Hopper (PPO) w* = `[VERIFY_FROM_LOG: (3.42k−1.44k)/(3.20−1.15)]`, Pendulum w* = `[VERIFY_FROM_LOG]`; Portfolio/Market Making w* < 1 (defense wins at w = 1). Operators whose per-switch cost is worth more than w* control-units should deploy the wrapper.

### P0-6: Enforced-stealth attacker needs a critic, yet black-box framing persists
- **Where:** §3 Threat model; §8.2 (2) ("hard per-step critic veto"); Abstract ("stealth-enforced TIA").
- **What Is Broken:** The 34.9× Pendulum result and "−0.32% loss" come from a **white-box** attacker with access to a trained Q-critic of the victim's policy and its own evaluation of return. The attacker is therefore (i) white-box and (ii) uses the same critic that Assumption 4 audit shows is unreliable (ℓ̂_Q grows 14–70× on 3 tasks). The stealth guarantee is empirical on 5 × 25 episodes, not enforced by the critic.
- **How to Fix:** Split the threat-model table into *Black-box (TIA-Alt/Rand; no stealth guarantee)* vs *White-box (TIA-PGD, Enforced, Adaptive)*; in the abstract say "white-box, critic-guided".
- **Drop-In Patch:**
  - **Current:** `"stealth-enforced TIA (≤1% return drop) multiplies fees 34.9× on Pendulum"`
  - **Replace With:**
    > a white-box, critic-guided TIA whose realised return loss was 0.32% (5 seeds × 25 paired episodes; `[VERIFY_FROM_LOG: 95% CI]`) multiplies Pendulum fees 34.9× and Hopper fees 1.8×

### P0-7: Open-artifact / anonymity hygiene (repository content must match the paper)
- **Where:** p. 14 ("No artifact is withheld", "trained policy checkpoints"), repository `Turnover_Inflation_Attacks-DB75`.
- **What Is Broken:** The working directory contains `ec2/Thuan_Tai.pem` (a private key whose filename contains what looks like a personal name) and EC2 host IPs in scripts/logs. If any of these were pushed, the submission is both de-anonymised and a **credential leak**. I did not inspect the anonymised repository itself.
- **How to Fix:** (1) `git ls-files | Select-String -Pattern "pem|ec2|\.ssh|Thuan|54\.158|Lenovo"` must return nothing; (2) rotate the EC2 key irrespective of the outcome; (3) search the entire git history, not just HEAD; (4) rebuild the anonymous mirror from a squashed clean tree.
- **Drop-In Patch (audit spec):** see Section 5.3.

---

## 3. Section-by-Section Rewrite Plan

### Page-Budget & Restructuring Table
| Section | Current Pages | Target Pages | Keep | Rewrite / Add | Move to Appendix / Cut |
|---|---:|---:|---|---|---|
| Abstract & §1 Intro | ~1.9 | 1.6 | Opening market-maker example, Fig. 1 | Fix fee ratios (P0-1); shorten related-work paragraph (already in §10) | Cut ETC-attack enumeration from intro (point to §10) |
| §2–3 Problem & Threat model | ~1.5 | 1.6 | Level/impulse semantics | White-box vs black-box table (P0-6) | — |
| §4–5 Theory & Method | ~3.0 | 2.8 | Thm 1–3, Prop 3 statements | Prop 3(ii) vacuity sentence next to statement | Proof sketches → App. A |
| §8 Evaluation | ~4.3 | 4.4 | Table 1, quiet-victim, Binance | Paired-CI columns; break-even w* | Table 4 ops-baselines details; CUSUM table already App. |
| §9 Discussion | ~0.6 | 0.5 | Utility costs | — | Deduplicate with §8 |
| §10–11 Related & Conclusion | ~0.9 | 0.9 | — | State novelty vs [6], [34], [79], [92] precisely | — |
| **Total Main Body** | **13.0** | **≤ 13.0 (≥0.2 slack)** | | | |

### High-Impact Drop-In Rewrites

**1. Rewritten Abstract (~200 words)**
> RL controllers that trade, reorder, or drive actuators pay per action change, yet robustness evaluations score only task return. We study *turnover-inflation attacks* (TIA): ε-bounded observation perturbations that maximise switching cost while keeping task reward nearly unchanged. For locally monotone L-Lipschitz policies sampled every Δ, alternating perturbations add Ω(εT/Δ) turnover at O(Lε) reward loss, so smoothness bounds the *size* but not the *number* of actions; reset bands of width w switch from bounded to per-step interventions at 2ε = w. We give a *certified dead zone* (CDZ) whose pathwise switch count is bounded by oscillations of the true state of size τ/L − 2ε, and a local variant (CDZ-IBP) that certifies per-switch output separation (its count bound via a global Lipschitz constant is vacuous, 92.6–99.9% of N). On five RL tasks (5 seeds), a white-box, critic-guided TIA with 0.32% return loss multiplies Pendulum fees 34.9× and Hopper fees 1.8×, but only 1.00×/1.02×/1.16× on Market Making/Portfolio/Inventory, whose clean policies already switch at 31–100% of steps. On quiet-when-clean Portfolio and Market Making, validation-tuned CDZ-IBP cuts attacked fees 2.2–2.9× and raises Net return; on locomotion it costs clean return (Hopper L=4: 2.85k→1.87k). On 25 contiguous historical Binance 1-s BTCUSDT sessions with a scripted linear bot, bands below 2Lε exhaust the budget in 100% of sessions, bands above in 0–4%.

**2. Defensible Contributions (§1)**
- **Impossibility:** Lipschitz smoothness lower-bounds turnover growth Ω(εT/Δ) under an alternating attack at O(Lε) reward loss (Thm 1), with an empirical Assumption-4 audit that *fails* on three tasks.
- **Threshold law:** a reset band is attack-safe iff 2ε < w (Thm 2); verified numerically and on a real-price replay of a scripted bot.
- **Certificate with honest scope:** pathwise count bound for global CDZ (Thm 3(i)); CDZ-IBP gives per-switch separation only; impulse mode has no count bound.
- **Evidence with costs:** attack payoff is large only for quiet-when-clean victims and K = 0 tasks; the defense pays off only there.

**3. Threat Model & Security Boundary Patch (§3)**
> *Adversary.* Writes an additive perturbation δₖ, ‖δₖ‖∞ ≤ ε, to **externally sourced** observation coordinates (market tick, warehouse sensor, joint encoder); internal coordinates (own weight, inventory, remaining budget) are unperturbed. *Knowledge classes:* (B) black-box: no policy/critic access, uses only a fixed pattern (TIA-Alt/Rand); (W) white-box: policy gradients and a critic (TIA-PGD, Enforced, Adaptive; the latter also knows τ and the IBP box). *Defender* is billed per change, monitors task return, and (optionally) an action-rate CUSUM. *Out of scope:* attackers who also corrupt reward/fee logs, act on actuators directly, or exceed ε (the certificate is void for ε_att > ε; Fig. 6 shows 10.3% Portfolio and 1.1% Hopper violations at 2ε). Certificate soundness (Prop 3(i), "0 violations at ε_att ≤ ε") is an **implementation check of an internal invariant**, not evidence of robustness against the external attacker.

**4. Systems Lifecycle / Edge-Case Patch (Alg. 1, CDZ-IBP)**
> *Per-step order:* (1) read observation x̃ₖ; (2) compute proposal aₖ* = π(x̃ₖ) (and, for IBP, the box [ℓ, u] = IBP(π, x̃ₖ ± ε)); (3) if k = 0 emit aₖ* (initial action is *not* counted as a switch); (4) else if ‖aₖ* − āₖ₋₁‖ > τ (global) or the box does not contain āₖ₋₁ with margin μ_a (IBP) emit aₖ* and set āₖ = aₖ*; (5) otherwise hold āₖ = āₖ₋₁. *Ties* (equality) hold. *Norm:* the test uses ℓ₁ for the m-dim action; L̂ is ℓ∞→ℓ₁ (multiplied by m). *Impulse mode:* orders below μ_a are suppressed and orders ≥ μ_a emitted once; no frequency-independent count bound. *Fee budget exhaustion:* the wrapper halts exactly as the undefended policy would. Worked example: `[AUTHOR_TO_CONFIRM: 6-step trace with ε = 0.05, τ = 0.12]`.

**5. Claim-Calibration Diff Table**

| Location | Current Overstated / Ambiguous Claim | Drop-In Calibrated Replacement |
|---|---|---|
| p. 1, Abstract | "vs. 1.00×–1.02× on … Portfolio/Inventory/Market Making" | "vs. 1.00×, 1.02×, 1.16× on Market Making, Portfolio, two-sided Inventory" |
| p. 1, Abstract | "exhausts 100% of scripted replay sessions below 2Lε" | "…of 25 contiguous historical 1-s-kline sessions (scripted linear bot, simulated fills)" |
| §8.5 | "On real exchange ticks" | "On historical 1-second klines" |
| §8.2 (2) | "confirming turnover inflation is orthogonal to return attacks" | "showing that, in our two tasks, a return-minimising attack did not raise turnover" |
| §8.3 | "all 2,797,569 audited post-initial switches satisfy Prop 3(i)" | "…satisfy the per-switch separation inequality (an implementation check; it follows from the emission rule)" |
| §9 | "certified dead zones strictly improve net PnL" | "…improved net PnL on quiet-when-clean Portfolio/MM (5 seeds) and the scripted replay; not on locomotion or two-sided Inventory" |
| §11 | Any "certifies switch counts" for CDZ-IBP | "certifies per-switch output separation; count bound vacuous (92.6–99.9% of N)" |

---

## 4. Tables, Figures & Math Patches

**1. Master Numbers & Propagation Audit Table**

| Metric / Field | Current Printed Value | Issue / Bound Check | Required Local Verification / Correction | Dependent Locations |
|---|---|---|---|---|
| Inventory fee ratio | Abstract: ≤1.02×; §8.2: 689→800 | 800/689 = 1.161× | `fees_att/fees_clean`, env=inventory_two_sided | Abstract, §1, §8.2, §11 |
| Pendulum fee ratio | 50.6× (6.144/0.121 = 50.8×) | 6.144/0.121 = 50.78, printed 50.6 | Recompute from unrounded means (`mean(att)/mean(clean)` vs `mean(att/clean)` per seed) | §8.2, Abstract |
| Pendulum Enforced ratio | 34.9× (0.130→4.557 = 35.05×); seed-mean 40.6× | 4.557/0.130 = 35.05 | Declare "ratio of means" vs "mean of ratios" and use one | Abstract, §8.2 |
| Hopper fees | "doubles (2.02×)": 1.58→3.20 = 2.025× ✓ | OK | — | — |
| CDZ-IBP latency share | "<3.9% of a 500 Hz step" | 77.4 µs / 2000 µs = 3.87% ✓ | — | — |
| Hopper ΔG PPO | −11.4% (attacked > clean) | P0-2 | Paired CI | Table 1, Table `tab:main_std` |
| Portfolio PPO Net att. | −0.20 / −0.152 / −0.17 | P0-4 | Single source | Tables 1, 4, 10 |
| Table `tab:main_std` caption | "Market Making's 31.2% = 200/640" | 200·0.01 = 2.00 budget ✓ | — | — |
| Ref count | HotCRP statement: 96 entries | `references_verified.bib` has 96 entries but cited subset may be fewer | `bibtex` unique-cite count | `hotcrp_ai_usage_statement.txt` |

**2. Table-by-Table Repair Specs**
- **Table 1 (`tab:main`):** move to two tables (financial E1–E3, locomotion E4) so that font ≥ 7 pt at print width; add column "Clean SW %" and "ΔG % (CI)"; move std to main text via a separate CI row; keep † rule but define "active" as SW_att > 0.05·N (not > 1), per earlier reviews.
- **Table 4 (`tab:ops`):** add paired-seed footnote (P0-4); replace "Net" with "Net/Ret." consistently; add the Spend-Cap uptime column.
- **Table `tab:casestudy`:** add 95% block-bootstrap CI for Exh. (%) and Surv. (%); add one *tuned-under-attack* fixed-band row (best τ chosen on held-out sessions under attack) so that "certified" is compared to an equally tuned uncertified band.
- **Table `tab:main_std`:** add paired CI for ΔG%; mark cells with CI width > η as "inconclusive".

**3. Figure-by-Figure Repair Specs**
- **Fig. 6 (p. 13):** the left panel plots two different quantities on two axes (Tier-1 SW/bound on a log axis and Tier-2 violation % on the right axis); split into two panels (a) "Tier-1 SW/bound" and (b) "Tier-2 violation %"; drop the "certificate=1" reference line from panel (b) (not meaningful there); verify grayscale distinguishability (7 series).
- **Figs. 4–5 (Pareto/frequency):** enlarge fonts to ≥ 7 pt at final size; use markers + line styles, not colour only.
- **Fig. 1 (overview):** add "(b) holds only for level semantics" to the caption.

**4. Reproducible Evaluation Manifest Template**

| Study | Unique subjects (envs × controllers) | Training seeds | Episodes / seed | Fresh runs | Rescored / cached | Total rollouts |
|---|---|---:|---:|---:|---:|---:|
| Main RL (Table 1) | `[VERIFY: 5 tasks × 11 ctrl]` | 5 | 100 | `[VERIFY]` | 0 | `[VERIFY]` |
| Replication (Tables 4/10) | `[VERIFY]` | 5 | 50 | `[VERIFY]` | 0 | `[VERIFY]` |
| Attack baselines (Enforced/MaxDiff/Critic) | Pend., Hop., Port. | 5 | 25 | `[VERIFY]` | 0 | `[VERIFY]` |
| Quiet victims | Port., MM | 5 | 50 | `[VERIFY]` | 0 | `[VERIFY]` |
| CAPS-PPO | Pend., Port. | 5 | `[VERIFY]` | `[VERIFY]` | 0 | `[VERIFY]` |
| Binance replay | 1 bot × 8 configs | n/a | 25 sessions | 200 | 0 | 200 (serially correlated) |
| Closed-loop diffusion | 1 | 5 | 200 paths | `[VERIFY]` | 0 | 1,000 per setting |

(The appendix's "4,755 core cells (951×5) + 795 audit cells = 5,550" should be reconciled with this manifest.)

---

## 5. Mandatory USENIX Policy Drafts

**5.1 Drop-In `\section*{Ethics Considerations}`**
```latex
\section*{Ethics Considerations}
\paragraph{Stakeholders and harms.}
Operators of fee-billed automated controllers (trading, inventory, actuation) could be harmed if the alternating attack were applied to a deployed agent: unexpected fee bills, premature quoting halts, accelerated actuator wear. Secondary stakeholders are market participants (liquidity withdrawal) and downstream industrial users. Applying the attack requires write access to an observation channel, itself a serious compromise.
\paragraph{Human subjects and data.}
No human subjects, annotators or personal data are involved. The only external data are public aggregate 1-second BTCUSDT klines downloaded once from Binance's public market-data endpoint within published rate limits [AUTHOR_TO_CONFIRM: date, terms-of-use clause]; replay is offline with no order submission or venue load. We therefore did not seek IRB review [AUTHOR_TO_CONFIRM: institutional determination of non-human-subjects research].
\paragraph{Disclosure.}
The attack exploits a design property of fee-billed RL controllers, not a vendor product; no vendor was notified [AUTHOR_TO_CONFIRM]. We will follow coordinated disclosure if future work evaluates a third-party platform.
\paragraph{Dual use and mitigation.}
The released harness contains the attack only for simulators and offline replay, with no live-feed interception. We publish the attack alongside the certified defense and monitoring guidance, and warn that hard spend caps convert fee drain into denial of service (Table~\ref{tab:casestudy}); operators should prefer soft dead-zone widening. We also report that our attack is detected by action-rate CUSUM on smooth tasks (\S\ref{sec:eval}).
\paragraph{AI usage.} [AUTHOR_TO_CONFIRM: mirror the HotCRP AI statement.]
```

**5.2 Drop-In `\section*{Compliance with the Open Science Policy}`**
```latex
\section*{Compliance with the Open Science Policy}
We release, at \url{https://anonymous.4open.science/r/Turnover_Inflation_Attacks-DB75/} (to be archived with a DOI upon acceptance): (1) the \texttt{tia} package (environments, attacks, defenses, wrappers); (2) diffusion and band validation scripts; (3) configuration files and scripts that regenerate every table and figure from the released CSVs; (4) episode-level result CSVs for all 5 seeds, latency logs and the environment manifest; (5) the cached Binance 1-second kline file (public data; redistribution [AUTHOR_TO_CONFIRM: Binance terms]) and a download script as fallback; (6) a metric-verification script that recomputes every ratio quoted in the abstract from the CSVs. Trained checkpoints are included [AUTHOR_TO_CONFIRM: size/hosting]. Nothing is withheld; the full pipeline reruns in about [AUTHOR_TO_CONFIRM] CPU-hours on 16 workers.
```

**5.3 Double-Blind Anonymity Scrub Table**

| Location | Risk | Replacement / Action |
|---|---|---|
| `ec2/Thuan_Tai.pem` (workspace) | Private key; name may identify an author | Never commit; rotate; `.gitignore`: `ec2/`, `*.pem` |
| EC2 IP `54.158.225.64`, `ubuntu@` in scripts/logs/status files | Infrastructure identifier | Remove from repo and logs (`git log -S"54.158"`) |
| Local paths `d:\NCKH\…`, user `Lenovo` in logs/CSV/scripts | Username leak | `git grep -il "Lenovo\|NCKH"` → scrub |
| Appendix "AWS EC2 g6.4xlarge … ~52 h" | Low risk | Keep, no account identifiers |
| PDF metadata | Author = Anonymous, Title correct ✓ | None |
| Self-citations in `references_verified.bib` | Check none are by the authors | `[AUTHOR_TO_CONFIRM]` |
| Repo commit author/email | Likely leak | Squash history with anonymous identity |

---

## 6. Scope Trade-Off Matrix

| Broader Claim Currently in Paper | Option A: Targeted New Experiment | Option B: Narrow Claim (No New Runs) | Recommendation |
|---|---|---|---|
| "Attack drains fee budgets of RL controllers" (Abstract) | Train 3 economical RL victims with fees in the training reward on Portfolio, MM, Inventory (5 seeds, clean switch rate < 30%); run Enforced-Stealth TIA; report fee ratio with CI | "…drains quiet-when-clean/K=0 controllers (Pendulum 34.9×, Hopper 1.8×); on noisy-when-clean RL tasks the ratio is 1.00–1.16×" | **A** if time (Cycle 2 paper deadline Jan 26, 2027 AoE), else B |
| "Defense beats no defense" | Report break-even w* per task (zero new runs, from existing CSV) | "…on quiet-when-clean Portfolio/MM and scripted replay; costs clean return elsewhere" | **B + w\* table** |
| "Real-market validation" | Tuned fixed-band row under attack + 3 other symbols/windows, block-bootstrap CIs | "Historical-kline replay of a scripted linear bot validating the 2Lε threshold" | **A (cheap, local)** |
| "Stealth" | Add a hard action-rate-CUSUM-evading attacker (budgeted to stay under FA 5% alarm) and report ΔFee | "Stealth is against reward monitors; an action-rate CUSUM detects aggressive TIA on smooth tasks (96–100%)" | **A for abstract-level claim**, else B |
| "CDZ-IBP certifies" | Trajectory-local Lipschitz bound via IBP over the visited box to obtain a non-vacuous count bound | "certifies per-switch separation only; count bound vacuous" | **B** (already adopted) |
| "Three RL attack baselines compared" | Add a learned (RL) adversary | Keep Critic-MinQ and MaxDiff only | **B** |

---

## 7. Execution Checklist (Dependency-Ordered)

### Phase 1 · Local Log Audit & Single Source of Truth (Before Editing Prose)
- [ ] **Recompute every fee/TO/Net ratio from unrounded CSV means** (Abstract, §8.2, Tables 1/4/10) — Acceptance: `scripts/verify_headline_numbers.py` prints each abstract number with its source cell; zero diffs > rounding.
- [ ] **Confirm paired seeding** (clean vs attacked share env seed) and record episode-seed ranges (P0-2, P0-4) — Acceptance: assertion in `evaluation.py`; manifest table filled.
- [ ] **Add paired 95% CIs** over 5 seed means to Table 1 / `tab:main_std` — Acceptance: every ΔG cell has `[lo, hi]`.
- [ ] **Compute break-even w\*** per task (P0-5) — Acceptance: table with 5 rows.
- [ ] **Block-bootstrap CIs for the Binance sessions** and record the data window (P0-3).

### Phase 2 · Core Technical, Threat-Model & Systems Patches
- [ ] **Abstract / §1 / §11 rewrite** using Section 3 drafts (pp. 1, 2, 13) — Acceptance: each number in the abstract traceable to a table cell.
- [ ] **Threat-model table: black-box vs white-box; internal invariant vs external risk** (§3, §8.3).
- [ ] **Alg. 1 spec patch** (initial action, ties, norm, impulse) + worked example.
- [ ] **Hopper/Pendulum utility paragraph** with w\*; remove "strictly improve" wording outside quiet victims.
- [ ] **Add tuned-under-attack fixed-band row** to the replay table; relabel "real ticks" → "klines".
- [ ] **Split Fig. 6 and Table 1**; check grayscale.

### Phase 3 · USENIX Format, Policy & Pre-Submission Gate
- [ ] Main body ≤ 13 pages with ≥ 0.2 page slack (currently Conclusion on p. 13 with Fig. 6, Related Work and Conclusion sharing the page) — recompile after every edit.
- [ ] Ethics and Open Science drafts from Section 5 inserted as unnumbered sections after the Conclusion.
- [ ] **Anonymity scrub of repository and history; rotate EC2 key** (P0-7).
- [ ] HotCRP AI-usage statement synced with the paper; reference count consistent with the compiled bibliography.
- [ ] Grep PDF text for stale numbers (`50.6`, `1.02×`, `6.06`, `0.3235`, `immune`, `paradox`) after edits.

**Target Central Claim After All Phase 1–2 Fixes.** Lipschitz smoothness bounds how far an action moves but not how often, so an ε-bounded observation adversary can inflate switching cost by a factor that grows like 1/Δ at near-zero return loss on quiet-when-clean controllers (Pendulum 34.9×, Hopper 1.8×); a dead zone wider than 2Lε provably (pathwise) caps the switch count and, on quiet-when-clean financial victims and a historical-kline replay, preserves net return at a measured clean-return cost on locomotion. Where clean policies already trade almost every step, the attack payoff is small (1.00–1.16×), and the local IBP variant certifies only per-switch separation.
