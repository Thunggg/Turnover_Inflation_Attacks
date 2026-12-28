# Idea fidelity report: R02

Source read in full: `R02_Turnover_Inflation_Attacks_plan.pdf` (2 pages). No text in any PDF read for this project asked the agent to do anything; nothing to report on that point.

## LOCKED PAPER SPECIFICATION

| Field | Value confirmed against the idea PDF |
| --- | --- |
| Topic ID | R02 (idea 1.2 in the report) |
| Working title | Turnover-Inflation Attacks and Certified Dead Zones |
| Direction | Adversarial robustness of RL |
| Venue | USENIX Security Symposium (PDF: "USENIX Security 2027 / 2028"), 13-page body |
| Novelty verdict | Medium-High (as of Nov 2026) |
| Gap | Known attacks minimise return; controllers pay per action change (fees, fee budgets, wear, energy, orders); an attacker can drain this budget while reward barely changes ("denial of wallet") |
| Method (order kept) | (1) PGD attacker maximising turnover under a reward-loss bound; (2) impulse-aware PPO (hold or shift, fixed cost K); (3) adversarial training; (4) certified dead-zone wrapper |
| Theorem A | L-Lipschitz, locally strictly monotone action map; per-step budget eps induces extra cost of order c L eps T/dt, reward drops O(L eps); Lipschitz regularisation does not stop cost attacks, dead zones do |
| Theorem B | Band policy with optimal width w*: O(eps) extra cost if 2 eps < w*, ping-pong with cost of order 1/dt if 2 eps > w*; widening to about max(w*, 2 eps + margin) costs second order in clean value |
| Theorem C | Hold unless change exceeds tau >= 2 L eps; attack-induced changes bounded by oscillations of size about (tau/L - 2 eps) of the true state, independent of dt |
| Experiments | Portfolio (proportional and fixed fees); (s,S) inventory; market making with fee budget; Pendulum/Hopper with actuator switching cost; baselines SA-PPO, Lipschitz policies, HyRL-style hysteresis, proposed wrapper; turnover, fees, reward vs frequency and eps |
| Risks stated | Hysteresis is known, contribution must sit in A, B, C; Gaussian PPO changes action every step, so evaluate the deterministic mean and separate natural from attack-induced turnover |

## Differences between the prompt's Section 2 and the idea PDF

None of substance. The PDF additionally states "all theorems are conjectures to be proved" and gives a six-month timeline in which the manuscript is written in month 6, after proofs and experiments. This manuscript was built at month 0, so the proofs were done here and the RL experiments do not exist yet (see below).

## How the manuscript departs from, or sharpens, the plan

1. **Theorem A, lower-bound constant.** The plan writes "c L eps T/dt". The proved lower bound uses a directional gain l <= L and an occupancy p: induced turnover >= l eps p T/dt; the upper bound is L(2 eps + rho(dt)) T/dt. Same order, explicit constants. Direction unchanged.
2. **Theorem B, definition of w.** Proved for the one-dimensional reset band, with w the distance from the reset point to the trigger (the analogue of S - s). With that definition the threshold is exactly 2 eps = w as in the plan. For a proportional-cost reflecting band the same threshold holds with w the full width; the constants for that case are not worked out (stated in the paper).
3. **Theorem B, widening.** The plan says max(w*, 2 eps + margin). The paper proves an exact clean-cost formula g(w) - g(w*) = (h/6)(w^2 - w*^2)^2 / w^2 for any w, highlights w* + 2 eps (excess <= (8h/3) eps^2, attacked count bound equal to the clean bound), and notes that max(w*, 2 eps + margin) is covered by the same formula.
4. **Theorem C.** tau > 2 L eps (strict), d = tau/L - 2 eps. Pathwise bound by an oscillation count M_d; expectation bounds via quadratic variation. Upcrossings and local time appear only as a remark, because the proof does not need them.
5. **New, not in the plan: Proposition 2 (one-sided (s,S) policies are immune).** Found while testing the inventory environment: an (s,S) policy orders at least S - s each time, so the number of orders is bounded by cumulative demand whatever the attack. Consequence: the locked "(s,S) inventory" experiment is kept, and a two-sided variant (costly returns) is added so that Theorem B has an inventory test case. This sharpens the experiment; it does not replace it. **The author should confirm this reading.**
6. **Statement "every known attack minimises return" weakened.** The novelty check found attacks with other objectives (safety cost: Liu et al. ICLR 2023; arbitrary adversarial reward: Tretschk et al. 2018; power consumption: Broda-Milian et al. 2024). The paper now says "almost always" and positions against these three explicitly.
7. **Experiments.** No RL result exists. The paper contains real numerical validations of the three theorems on synthetic diffusions (run here) and an unexecuted RL benchmark with empty tables and one placeholder plot.
8. **Appendix title.** The prompt asks for "Ethics Considerations"; the USENIX Security '26/'27 calls for papers require "Ethical Considerations". The call for papers wins (see venue_compliance_check.md).

## Inputs that could not be read

`SOURCE_INDEX` (../../../index.csv) and `SOURCE_METADATA` (../../../source_metadata.json) are outside the folder connected to this session. They were not needed for a cited reference: the only ICLR 2027 anchor in `Reference_Papers` is #33643 (SCORE), a style reference that the manuscript does not cite.
