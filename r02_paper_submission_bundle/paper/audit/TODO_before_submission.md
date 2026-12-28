# TODO before submission

## Blocking

1. **Run the RL benchmark** (RQ1 to RQ5). Nothing in `code/tia/train.py`, `run_rq.py` or `TIAPGD` has been executed: torch and stable-baselines3 were not available where the project was built. Start with `python -m tia.smoke_test --rl`.
2. **Fill Table 1 and Table 2** (all cells empty) and **replace Figure 7** (hand-drawn placeholder, `results/placeholder/rq4_adaptive.csv`). Remove the red placeholder notes and the red "pending" answers to RQ2, RQ4, RQ5 and in the abstract.
3. **Official USENIX style file.** Download the file named in the call for papers into `paper/`, recompile, re-check the 13-page limit. `usenix-compat.sty` is a stand-in and must not be submitted.
4. **Baselines not in the code:** SA-PPO and a Lipschitz-constrained policy must be trained with their reference implementations and loaded through an adapter; the SA-style regulariser (alpha_1) in adversarial training is a TODO in `tia/train.py`.
5. **Independent check of the proofs** (Appendix A). They are complete drafts written in one pass and verified only numerically.
6. **Anonymised artifact repository**; insert the link in the Open Science appendix.

## Theory

7. Assumption 4 (action-Lipschitz value) is unverified for learned policies: estimate l_Q numerically or weaken the reward claims.
8. Assumption 3: the occupancy p under attack is assumed.
9. Theorem 2 covers a one-dimensional reset band with fixed cost; the proportional-cost band and multi-asset regions are open.
10. Pin or delete the remark on local time (theorem numbers in Revuz and Yor / Karatzas and Shreve are not given).
11. Confirm with the author that Proposition 2 (one-sided (s,S) immunity) and the added two-sided inventory variant are an acceptable sharpening of the locked experiment family.

## Experiments still to design in detail

12. Detector on the observation stream and a stealthier (randomised) attack pattern: the reviewer audit flags this as the main threat-model objection.
13. A CAPS-style temporal-smoothness baseline (penalises action changes at training time); add only if confirmed as a standard comparison.
14. Checkpoint saving and the E4 frequency sweep are marked TODO in `run_rq.py` and the README.
15. Hyperparameters in Appendix C are starting values.
16. Run-time figures in the README are estimates, not measurements.

## Citations

17. Full-text check of the entries listed in `citation_todo.md` (only 2 of 91 were read in full).
18. Add page numbers for conference entries (DBLP was unreachable); replace five arXiv citations by their published versions.
19. Confirm that arXiv:2610.07162 is the WRAP submission named in the plan. No reference is currently cited as an anonymous ICLR 2027 submission.
20. Re-run the novelty check with Google Scholar and SSRN; read "Baiting AI" (arXiv:2601.08481) in full.
21. Retraction status not checked.

## Venue

22. The USENIX Security '28 call for papers did not exist on 27 Nov 2026. Re-check: template name, page limit, titles and position of the mandatory appendices ("Ethical Considerations" in '26/'27, not "Ethics Considerations"), page cap of those appendices, artifact deadline.
23. Ethical Considerations: confirm with the institution that no ethics review is needed and state the outcome; no approval or disclosure is claimed as done.
24. Confirm licence statements (Gymnasium, Stable-Baselines3: MIT; MuJoCo: Apache 2.0) against the installed versions.

## LaTeX and figures

25. One overfull box of 0.96 pt in the bibliography; two "h float changed to ht" warnings; one pgfplots notice about a domain restriction on the bound curve. All harmless.
26. Figure 8 (theory dependencies) is dense; Figure 9 sits alone on the last page.
27. Rename `kappa_0` and the martingale `M` to remove two notation overloads.

## After acceptance

28. Author names, affiliations, acknowledgements, funding, de-anonymised repository.
