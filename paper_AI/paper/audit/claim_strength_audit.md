# Claim strength audit

Searched the sources for: first, optimal, tight, sharp, matching, exact, state-of-the-art, superior, universal, novel, always, never, cannot, completely.

| Where | Wording | Verdict |
| --- | --- | --- |
| Intro, "To the best of our knowledge, within the literature we verified ... no work studies ..." | hedged novelty claim | kept; backed by novelty_check.md |
| Plan: "Every known attack minimises return" | too strong | **weakened** to "almost always score lost return", with the three exceptions cited |
| Plan: "No RL work was found that studies this objective" | | kept in hedged form only |
| Abstract and intro, "Lipschitz regularisation does not stop the attack at high frequency" | follows from Thm A(ii) and Cor. 1 under Ass. 3 | kept; the locality of Ass. 3 is stated as the limitation |
| Intro, "safe exactly up to a threshold" (band policies) | Thm B gives an upper bound below 2 eps = w and a lower bound for one attack above it | kept: "exactly" refers to the location of the threshold, which both parts share; constants are not claimed |
| Fig. 5 caption, "fails completely beyond it" | 98.7% of steps at eps/w = 0.6 | kept; supported by the data and Thm B(ii) |
| Thm B interpretation, "we do not claim the constants are optimal" | explicit disclaimer | kept |
| "optimal" for band policies / (s,S) | attributed to the classical literature, cited | kept; full-text check listed in citation_todo.md |
| Prop. 1, "exact" formula | proved | kept |
| Remark 1, "necessary up to the size of one state increment" | argued for l = L only | **weakened** from "cannot be improved" |
| Thm C, "tight" | not used; text says the bound is conservative by about 10x | - |
| "certified" | used only for statements proved in Thm C | kept |
| "first" | not used for the contribution | - |
| "state-of-the-art", "superior", "universal" | not used | - |
| RQ answers | RQ1 and RQ3 are answered only for the numerical validation and say so in the bold sentence; RQ2, RQ4, RQ5 say "pending" | kept |
| Section 7, size of the code ("about 1,100 lines", "twenty-line class") | not measured | **removed** |
| Motivating study, "5% of the stationary scale" | wrong (0.05 / 0.707 = 7%) | **corrected** |
| Related work, statements about three finance papers not reporting turnover | only one was text-searched | **narrowed** to He et al. |
| Threat model, Pasikhani et al. "outside RL" | not supported by the abstract | **removed** |
