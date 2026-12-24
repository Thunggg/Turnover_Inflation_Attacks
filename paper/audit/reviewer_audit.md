# Reviewer-style self-audit (written as a critical USENIX Security reviewer)

**Locked topic.** R02, turnover-inflation attacks and certified dead zones. The manuscript matches the idea PDF in problem, threat model, method steps, theorem directions and experiment family (topic_alignment_check.md).

**Contributions as stated.** (1) Attack definition and Theorem 1 with Corollary 1. (2) Theorem 2, Propositions 1 and 2 for band policies. (3) Theorem 3 for the wrapper, plus a benchmark specification.

## Recommendation in its present state: reject, encourage resubmission

The theory is clean and the idea is interesting, but **the paper has no experiment on a learned controller**. Three of five research questions are answered "pending". A security venue will not accept an attack paper whose only evidence is a linear policy on a scalar diffusion.

## Weakest points, in order

1. **No RL results.** Tables 1 and 2 are empty; Figure 7 is a hand-drawn placeholder. Everything about SA-PPO, Lipschitz policies, HyRL, IA-PPO, adversarial training and the adaptive attacker is hypothesis.
2. **Realism of the threat model.** Who can write to the observation channel of a trading agent or a robot, yet cannot do something worse? The alternating +-eps pattern is also trivially visible in the observation stream itself (a high-frequency square wave). A reviewer will ask why a spectral or change-rate detector on observations does not end the discussion. The paper only discusses reward-based detection and a turnover monitor (RQ5, not run). Needs a paragraph and an experiment with a detector on observations, and an attack variant that hides from it (for example a randomised sign pattern, which keeps the 1/dt rate with a smaller constant).
3. **Novelty of the defense.** Dead bands and send-on-delta are decades old; the paper says so. The certificate is a short argument (Lipschitz plus triangle inequality plus quadratic variation). The contribution must be carried by Theorems 1 and 2 and by experiments that do not yet exist.
4. **Assumption 4** (action-Lipschitz value, uniformly in dt) carries both reward claims and is not verified anywhere, not even numerically for a learned critic.
5. **Assumption 3** includes an occupancy bound p "under every eps-bounded attack", which is assumed, not derived.
6. **Theorem 2 is one-dimensional**, fixed cost, reset to a point, driftless noise. Portfolio no-trade regions with proportional costs (the first locked environment) are not covered by a theorem, only by a remark.
7. **Lipschitz bound in practice.** The product of layer norms for an unconstrained PPO network can be orders of magnitude above the local slope, which would make tau so large that the wrapped policy never moves. The paper admits conservatism but shows no number for a real network.
8. **The smoothness paradox is close to obvious once stated** (a bi-Lipschitz map of a square wave is a square wave). Its value is the framing and the reward-side bound; a reviewer may call it a lemma.
9. **Proposition 2 undercuts one of the four benchmark environments**: the classical (s,S) inventory setting is immune. This is honest and arguably interesting, but it means E2 contributes a negative control plus a variant the authors introduced.
10. **Adversarial training** (step 3) has no analysis and no result; its SA-style term is not implemented in the released code.

## Novelty claims and their evidence

| Claim | Evidence | Risk |
| --- | --- | --- |
| No prior attack on RL controllers targets switching cost or turnover | novelty_check.md: four web queries, no hit; nearest are safety-cost, arbitrary-reward, consumption and wear-out attacks, all cited | medium: Google Scholar, SSRN and control venues not searched; "Baiting AI" read at abstract level only |
| Frequency scaling of adversarial cost is new | no prior result found | low to medium |
| Certified dead zone against observation attacks | no prior certificate found; mechanism itself is classical and cited | low for the certificate, high for perceived incrementality |

## Missing citations a reviewer may ask for

Quote stuffing and market-manipulation literature (real-world analogue of the attack); sliding-mode chattering; detection of sensor attacks by change-rate or spectral tests; SA-PPO follow-ups on continuous control (for example PA-ATLA is cited via Sun et al., ATLA via Zhang et al.); randomised smoothing for RL beyond the four cited; CAPS-style temporal smoothness is cited but the temporal term (which penalises action changes directly) deserves an explicit discussion as a baseline, because it is the closest training-time remedy.

## Theorem and proof risks

Proofs are complete on paper but unreviewed. Highest risk: the optional-stopping step in Lemma 2 when the number of stopping times is random (it is bounded by N in discrete time, and the continuous-time greedy times need a short justification that only finitely many occur before T, which holds for continuous paths); the Markov and boundedness conditions in Lemma 3. See math_audit.md.

## Overclaiming

Audited in claim_strength_audit.md. The abstract's numbers are from a synthetic validation and say so. The title promises "attacks on reinforcement-learning controllers"; until the benchmark is run, no reinforcement-learning controller has been attacked in this paper. That is the central overclaim risk and it sits in the title.

## Status lines

- Figures: 9, all rendered and inspected, all pass (figure_quality_audit.md); Figure 7 is a placeholder.
- Compilation: clean; 0 errors, 0 undefined references, one 0.96 pt overfull box in the bibliography.
- Citations: 91, all resolved at a registry; 2 full-text, 57 abstract-level, 32 metadata-level (citation_claim_map.csv).
- Venue: body 10.6 of 13 pages; official style file missing (stand-in in use); '28 call for papers not yet available (venue_compliance_check.md).

## What was fixed after the first pass of this audit

Weakened "every known attack minimises return"; restated Corollary 1 and Remark 1; replaced an unconditional lower bound in Theorem 2(ii) by a pathwise statement; removed unmeasured code-size claims; corrected a wrong percentage; narrowed two related-work statements to what was actually read; made the inventory demand non-negative so the environment satisfies Proposition 2; rebuilt the pipeline figure after label collisions.

## What could not be fixed here

Items 1, 2, 4, 7 and 10 need experiments. Item 6 needs new theory.
