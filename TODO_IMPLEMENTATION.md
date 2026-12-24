# TODO

## Author decisions (cannot be settled from the draft)

1. **CDZ on IA-PPO (audit P1).** The draft's "full defense" wraps IA-PPO, which reads the held action and has a discontinuous gate, so Theorem 3 does not apply. Choose: (a) keep the held-action input and report the wrapper as uncertified (current `cdz_iappo_adv`), or (b) train IA-PPO without it (`cdz_iappo_adv_nohold`, certified). Table 1 and Table 2 rows depend on this.
2. **CDZ on impulse actions (audit P2).** E2 orders are impulses; state in the paper that the wrapper there is a minimum-order-size rule without certificate, or drop the E2 CDZ cells from RQ3.
3. **Table 2 attack rows (audit P3).** Confirm they are evaluated against undefended PPO.
4. **State definition on E1, E2, E3 (audit P6).** The current weight, inventory and budget jump with the controller's own actions, so Assumption 1 fails for them. Confirm that the certificate is stated on the observed path and that Theorem 3(ii) is not quoted there.
5. **SW_N convention (audit P7).** State that SW_N in Theorem 3 counts changes after the first placement.
6. **Text numbers.** `\input{results/theory/values.tex}` and replace the typed numbers in the abstract, Sec. 4, Sec. 8.2 and Sec. 8.4 by macros.
7. **Fig. 7.** After RQ4 runs, repoint `\figAdaptive` from `results/placeholder/rq4_adaptive.csv` to `results/rl/rq4_adaptive.csv` and remove `\placeholdernote`.
8. **Reference baselines.** If the original SA-PPO, Lipschitz-network or HyRL code must be used instead of the reimplementations, export each policy as `policy.pt` + `policy.json` (schema in `src/tia/baselines/external_wrappers.py`) and point the adapter's `tool_path` at it.

## Before submission (USENIX Security 2027)

- Confirm the artifact-evaluation call (badges Available, Functional, Reproduced; deadlines; required appendix template) and update `ARTIFACT_APPENDIX.md` if the template changed.
- Insert the anonymised artifact link in `sections/open_science.tex` (draft placeholder).
- Confirm licence statements (Gymnasium MIT, Stable-Baselines3 MIT, MuJoCo Apache 2.0) against the installed versions (draft placeholder in App. C).
- Ethics: confirm with the institution that no review is required (draft placeholder in Sec. "Ethics").
- Build the reviewer archive with `make anonymous-archive` and check it once more by hand.

## Engineering

- Run the full campaign on EC2 in the order of `configs/ec2/campaign.yaml`; record wall times in `docs/ec2_experiment_guide.md` after the first run (the estimates there are derived from job counts, not measured).
- Optional: GPU training is not needed for the 2 x 64 MLPs; `requirements-gpu.txt` exists only for larger networks.
