# Topic alignment check

| Item | Idea PDF | Manuscript | Match |
| --- | --- | --- | --- |
| Title | Turnover-Inflation Attacks and Certified Dead Zones | "Draining the Fee Budget: Turnover-Inflation Attacks on Reinforcement-Learning Controllers and Certified Dead Zones" | yes; both core phrases present; short name plus subtitle as in the style reference |
| Core terms in title, abstract, intro | turnover-inflation attack, certified dead zone, fee budget, denial of wallet, Lipschitz, band / impulse, hysteresis (HyRL), deep hedging attacks | all present in the abstract or introduction, except "deep hedging", which appears in related work (the He et al. anchor is positioned there because the paper is not about hedging) | yes |
| Gap | attacks minimise return; cost per action change can be drained | Section 1, with the "almost always" correction | yes |
| Threat model | per-step budget eps on observations; reward-loss bound for stealth | Section 3, Eq. (2) | yes |
| Method step 1 | PGD attacker maximising turnover under reward-loss bound | Section 5.1, Eq. (3) | yes |
| Method step 2 | impulse-aware PPO, hold or shift, fixed cost K | Section 5.2 | yes |
| Method step 3 | adversarial training | Section 5.3 | yes (the SA-style regulariser term is specified but not implemented in code) |
| Method step 4 | certified dead-zone wrapper | Section 5.4, Algorithm 1 | yes |
| Theorem A | smoothness paradox | Theorem 1, Corollary 1 | yes |
| Theorem B | phase transition at 2 eps vs w*, second-order widening cost | Theorem 2, Proposition 1 | yes, for the reset band |
| Theorem C | tau >= 2 L eps, bound by oscillations, independent of dt | Theorem 3 | yes (strict inequality) |
| Experiments | portfolio; (s,S) inventory; market making with fee budget; Pendulum/Hopper | E1 to E4, plus a two-sided inventory variant | yes; the addition is explained by Proposition 2 |
| Baselines | SA-PPO, Lipschitz policies, HyRL-style hysteresis, wrapper | Section 8.1; PPO added as the undefended reference | yes |
| Metrics | turnover, fees, reward vs frequency and eps | Section 8.1 | yes |
| Risk handling | deterministic mean; natural vs induced turnover | Sections 2, 7, 8.1 | yes |
| Adaptive attacker and ablations | must not be dropped | RQ4, RQ5 (specified, not run) | yes |
| Figure set | overview, pipeline, threat model, theory dependencies, setup, result plots | Figures 1 to 9 | yes |
| Related work centred on the gap | | Section 10; 88% of references on-topic | yes |
| Forbidden drifts | R01 (Girsanov smoothing), new domain or agenda | none introduced; smoothing certificates are only cited | yes |

No failed item. Two points need the author's confirmation: the added Proposition 2 with its two-sided inventory variant, and the placement of deep hedging in related work only.
