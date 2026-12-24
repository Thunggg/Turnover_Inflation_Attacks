# Paper implementation spec

Source of truth: `paper/main.pdf` and its LaTeX (`paper/sections/`, `paper/appendix/`, `paper/figures/pgfplots_results.tex`), read in full on 27 Nov 2026. Line references are to the LaTeX files. The draft was not modified.

## Title

Draining the Fee Budget: Turnover-Inflation Attacks on Reinforcement-Learning Controllers and Certified Dead Zones.

## Central problem

Controllers that pay per action change (proportional fee kappa per unit turnover, fixed fee K per change; Eq. (1), `background.tex`) can be attacked through the observation channel: an adversary with per-step l_inf budget eps maximises switching cost while keeping the loss of task return under a stealth budget eta (Eq. (2), `threat_model.tex`). The draft proves that Lipschitz (smooth) policies cannot stop this at high decision frequency (Theorem 1), that band policies have a phase transition at 2 eps = w (Theorem 2), and that a dead-zone wrapper with threshold tau > 2 L eps bounds the number of action changes independently of the decision interval (Theorem 3).

## Method names (as in the draft)

| Name in draft | Section | What it is |
| --- | --- | --- |
| TIA-Alt | 5.1 | black-box alternating attack delta_k = (-1)^k eps v |
| TIA-PGD | 5.1, Eq. (3) | per-step PGD on switching-cost surrogate minus lambda_k times reward-loss proxy; lambda by dual ascent against eta |
| TIA-Adaptive | 5.1 | wrapper-aware: objective ||pi(x+delta) - a_bar|| - tau, short-horizon planning |
| return-minimising critic attack | 8.1 (Attacks) | reference attack of SA-MDP paper, same eps |
| IA-PPO | 5.2 | PPO with an extra gate coordinate thresholded at zero (hold / shift); previous executed action in the observation; reward includes -K per shift and -kappa ||u - a_bar|| |
| adversarial training | 5.3, Eq. (4) | L_PPO + alpha_2 C_hat^TIA + alpha_1 max_delta ||pi(o+delta) - pi(o)||^2; policy and attacker updated alternately |
| CDZ (certified dead-zone wrapper) | 5.4, Algorithm 1 | hold previous action unless ||a_k - a_bar_{k-1}|| > tau, tau = 2 L_hat eps + L_hat mu |
| HyRL-style hysteresis | 8.1 | hold band whose width is set from the clean observation-noise level (baseline) |
| SA-PPO | 8.1 | baseline (cited) |
| Lipschitz-constrained policy | 8.1 | baseline at two values of L (cited) |
| reset band policy, (s,S) policy | 6.3 | analysed policies, used in theory checks and as scripted controllers |

## Algorithms

Algorithm 1 (CDZ), lines 1-12 of the algorithmic block in `method.tex`.

## Equations to implement

| Eq. / statement | Object | Location |
| --- | --- | --- |
| (1) | C_N = sum kappa ||a_k - a_{k-1}|| + K 1{a_k != a_{k-1}}; TO_N, SW_N | `background.tex` |
| (2) | max E[C_N] s.t. ||delta_k||_inf <= eps, E[G] - E[G(delta)] <= eta | `threat_model.tex` |
| (3) | TIA-PGD per-step objective, c(u) = kappa ||u|| + K s_rho(||u||) | `method.tex` |
| (4) | adversarial-training loss | `method.tex` |
| G | task return sum e^{-beta k dt} r(x_k, a_k) dt, excludes C_N | `threat_model.tex` |
| Assumption 1 | rho(dt) = b_bar dt + sigma_bar sqrt(dt) | `theory.tex` |
| Theorem 1 (i)-(iii), Corollary 1 | bounds | `theory.tex`, `proofs.tex` |
| Eq. (5) (pathA) | pathwise lower bound TO_N >= 2 l eps #{x_k in D} - L sum ||x_k - x_{k-1}|| | `proofs.tex` |
| Theorem 2 (i), (ii) | band bounds, P(A_m^c) <= 2N exp(-m^2/(2 sigma^2 dt)) | `theory.tex` |
| Proposition 1 | g(w) = K sigma^2/w^2 + h w^2/6, w*, excess formula, (8h/3) eps^2 | `theory.tex` |
| Proposition 2 | orders <= (D_T + (S + eps - x_0)_+)/(S - s) | `theory.tex` |
| Definition 1 | oscillation count M_d(x) | `theory.tex` |
| Theorem 3 (i)-(iii) | SW_N <= M_d(x); E[SW_N] <= 2 b T/d + 4 sigma^2 T/d^2 (adapted), 4 b T/d + 16 sigma^2 T/d^2 (anticipating); reward bound | `theory.tex` |
| Lemmas 1-3 | increment bound, counting large martingale moves, performance difference | `proofs.tex` |
| Remark 1 | tau < 2 l eps implies switching every step under TIA-Alt | `theory.tex` |
| tracking loss | integral (a_t - pi(x_t))^2 dt (reward proxy in the motivating study) | `motivating_study.tex` |

## Spaces

| Env | Observation | Action | Semantics |
| --- | --- | --- | --- |
| controlled diffusion (Sec. 4) | x (scalar) | a (scalar) | level |
| E1 portfolio | (return signal, current weight) | target weight in [-1, 1] | level |
| E2 inventory, one-sided | inventory level | order quantity >= 0 | impulse (each order is a shift) |
| E2 inventory, two-sided | inventory level | order (>0) or costly return (<0) | impulse |
| E3 market making | (mid-price change, inventory, remaining fee budget) | (bid offset, ask offset) | level (a re-quote is a change of either offset) |
| E4 Pendulum-v1, Hopper-v5 | Gymnasium observation | torque | level |

## Stochastic processes and parameters

| Process | Parameters in the draft | Location |
| --- | --- | --- |
| dx = -clip(x, -2, 2) dt + dW, Euler, x_0 = 0 | T = 10, dt in {2^-1, ..., 2^-12}, eps = 0.05, L = 1, tau = 0.2 (margin 0.1), 5 seeds x 300 paths | Sec. 4, App. B |
| y = W sampled every dt, reset band | w = 0.5, T = 10, dt in {10^-2, 10^-3}, eps/w in {0, 0.05, ..., 1}; frequency sweep dt in {2^-3, ..., 2^-11} at eps in {0, 0.2w, 0.6w} and band w + 2 eps | Sec. 8.2, App. B, Fig. 5 |
| E1 log-price with OU expected return | not given numerically | App. C |
| E2 gamma demand, mean and variance proportional to dt | not given numerically | App. C |
| E3 Brownian mid-price, fill intensity A exp(-k offset) | not given numerically | App. C |
| decision intervals for E1-E4 | dt_0 x {1, 1/2, 1/4, 1/8, 1/16}; dt_0 not given | Sec. 8.1 |

## Threat model

Adversary writes x_tilde_k = x_k + delta_k, ||delta_k||_inf <= eps after per-coordinate scaling ("in units of the observation standard deviation"); cannot change plant, actions, policy or training; adapted by default (pathwise certificate also covers clairvoyant); white box (knows pi and wrapper) or black box (one sensitive coordinate); goal Eq. (2) with eta; out of scope: poisoning, adversarial agents, action perturbations, dynamics attacks. Defender knows an upper bound on eps, may retrain or wrap.

## Metrics

TO_N, SW_N, C_N, task return G, fee-inclusive return; clean, attacked and paired difference (shared plant-noise seed); deterministic mean action; mean and std over 5 training seeds and 100 evaluation episodes per seed; reward-loss proxy (tracking loss) in Sec. 4; certified bound next to measured switch count (RQ3); switches / certified bound (RQ4); CUSUM detection delay on per-step reward and per-step action change at matched false-alarm rate (RQ5).

## Baselines

PPO (undefended), SA-PPO, Lipschitz-constrained policy at two values of L, HyRL-style hysteresis, IA-PPO, IA-PPO with adversarial training, CDZ on PPO / Lipschitz policy / IA-PPO (Sec. 8.1). Table 1 lists CDZ on PPO and CDZ on IA-PPO + adv.

## Experimental protocol per research question

| RQ | Protocol in the draft | Output |
| --- | --- | --- |
| numerical validation (feeds RQ1, RQ3) | Sec. 4, App. B | `results/theory/thmA_frequency.csv`, `thmB_phase.csv`, `thmB_frequency.csv`; Figs. 3, 5, 6; Table 4 |
| RQ1 | induced turnover and fees of TIA vs frequency and eps, PPO on E1-E4 | Table 1 column PPO; scaling data |
| RQ2 | all controllers, TIA-PGD eps = 0.05, highest frequency | Table 1 (`results/rl/main_table.csv`) |
| RQ3 | certified bound next to measured count, clean-return gap of wrapped controllers | text |
| RQ4 | TIA-Adaptive with knowledge of tau, L_hat, held action; eps_att in [0.5 eps, 2 eps]; switches / certified bound for CDZ and hysteresis | Fig. 7 (`results/rl/rq4_adaptive.csv`, columns ratio, cdz, hyst) |
| RQ5 | ablation rows of Table 2 on E1, highest frequency, eps = 0.05; CUSUM detection delay | Table 2 (`results/rl/ablation.csv`) |
| sensitivity (App. B) | eps grid; margin mu in {0.5, 1, 2} x default; fee ratio K/kappa; eta in {0.5%, 1%, 5%} of clean return | text |

Hyperparameters (App. C, "planned"): PPO lr 3e-4, 2048 steps/update, batch 64, 10 epochs, gamma = exp(-beta dt), GAE 0.95, clip 0.2, 2 x 64 tanh; TIA-PGD 10 signed steps of size eps/4, dual step 0.05; adversarial training alpha_1 = 1, alpha_2 = 0.1, attacker refreshed every update; CDZ margin = 10% of observation std.

## Assumptions (formal)

Assumption 1 (bounded plant increments), 2 (Lipschitz policy), 3 (local strict monotonicity with occupancy p), 4 (action-Lipschitz task value). Theorem 2 additionally assumes martingale-difference noise and a reset band; Proposition 1 continuous monitoring of sigma W; Proposition 2 non-negative demand.

## Limitations stated in the draft

Assumption 3 is local and its occupancy is assumed; Assumption 4 not verified for learned critics; Theorem 2 is one-dimensional with fixed cost; global L_hat is conservative; dead zone delays reactions; certificate is for a known eps; evidence is a numerical validation only (Sec. 9).

## Components that are conceptual only

Remark on local time (App. A); Theorem 1(iii) and 3(iii) reward bounds need l_Q, which is not available for learned policies (checked on a finite MDP only).

## Components needing external software

Stable-Baselines3 and PyTorch (PPO), MuJoCo (Hopper-v5). SA-PPO reference code, Barbara et al. Lipschitz networks and the original HyRL code are external and are wrapped, not vendored.

## Placeholders in the draft

Table 1, Table 2 (all cells), Figure 7 (hand-drawn hypothesis, `results/placeholder/rq4_adaptive.csv`), answers to RQ2, RQ4, RQ5, the RL clause of the abstract.

## Implementation decisions forced by gaps in the draft

Listed with their consequence in `audits/implementation_gaps.md` and `audits/math_to_code_audit.md`: dt_0 and process parameters per environment; per-coordinate observation scale; HyRL band rule; how Table 2 attack rows are evaluated; how CDZ is applied to IA-PPO (gate and held-action input break Assumption 2) and to impulse-type actions (E2).
