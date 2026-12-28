# Novelty check (27 Nov 2026)

Queries (web search, arXiv listings through search results): "adversarial attack reinforcement learning maximize transaction costs turnover switching cost controller"; "denial-of-wallet attack reinforcement learning agent action switching cost observation perturbation"; "adversarial perturbation induces chattering actuator wear learned control policy attack"; "robust no-trade region adversarial observation noise dead zone certified switching bound reinforcement learning 2026"; plus lookups of every lead named in the plan. Google Scholar and SSRN were not searched (same limitation as the plan).

## Verdict

No paper was found that (a) takes the victim's action-switching cost or turnover as the attacker's objective against an RL controller, (b) studies its scaling with decision frequency, or (c) certifies a dead zone against it. The core contribution stands. Four neighbouring results narrow what can be claimed, and the manuscript's wording was changed accordingly.

## Closest work found

| Paper | What it does | What remains new here |
| --- | --- | --- |
| Liu et al., "On the Robustness of Safe RL under Observational Perturbations", ICLR 2023 (arXiv:2205.14691) | Observation attacks on safe RL that maximise a **safety cost** (MC attack) or reward (MR attack) | Their cost is a function of state and action, not of action changes; no frequency analysis; no switching certificate. **This falsifies the plan's sentence "every known attack minimises return"**; the paper now says "almost always". |
| Tretschk, Oh, Fritz, "Sequential Attacks on Agents for Long-Term Adversarial Goals", 2018 (arXiv:1805.12487) | Imposes an arbitrary adversarial reward on the victim | Not a cost-draining objective with a stealth constraint; no theory in dt |
| Broda-Milian, Al-Mallah, Dagdougui, 2024 (arXiv:2407.05182) | Observation perturbations on a DRL agent in a power system; raises consumption | Resource-type objective in one domain, no switching cost, no frequency scaling, no certificate |
| Pasikhani et al., "Baiting AI", Jan 2026 (arXiv:2601.08481) | DRL-built adversaries run stealthy **wear-out** attacks on ICS actuators | Closest in goal (wear). Abstract-level reading only: the attacker is a DRL agent against an AI-protected ICS; it is not an observation attack on an RL controller with a turnover objective, and has no dt analysis or dead-zone certificate. **Read the full text before submission.** |
| Li, Topcu, Chinchali, 2022 (arXiv:2207.06982) | Adversarial timeseries raise control cost of model-based controllers | Not RL policies, not switching cost |
| Shi, Liang, Shroff, ICLR 2023; Bai et al., NeurIPS 2019 | "Switching cost" in RL theory | Cost of changing policies during learning, a different object |
| HyRL (arXiv:2204.00654) | Hysteresis against small measurement noise | No adversary, no switch bound (as the plan says) |
| He, Sutter, Gonon, NeurIPS 2025; WRAP (arXiv:2610.07162, public version of the ICLR 2027 submission named in the plan) | Distributional attacks / DRO training for deep hedging | Loss-based objectives; He et al. do not report turnover (text search of the PDF). WRAP checked at abstract level only |
| Clawdrain (arXiv:2603.00902) | Token exhaustion of LLM agents | LLM agents, not controllers |
| Lee and Lee, CoDRA, 2026 (arXiv:2603.12110) | Cost-to-disturbance ratio adversarial RL | "Cost" is the control cost in a disturbance game; found by the first query, not relevant to switching |

## Leads from the plan that could not be checked

- VSAD (OpenReview 7YiYBzr2MV, withdrawn): OpenReview returned a browser-verification page; no public copy found. Not cited.
- "Yang and Xu 2026" (market making): no match found. Not cited.

## Residual risk

Medium. The attack idea is simple, and a concurrent paper could appear in the finance (ICAIF, SSRN) or control-security (CDC, ACC) literature, which this check covers poorly. Re-run the check, including Google Scholar and SSRN, immediately before submission.
