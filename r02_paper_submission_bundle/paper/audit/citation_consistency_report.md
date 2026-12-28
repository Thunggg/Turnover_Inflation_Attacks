# Citation consistency report (final compile)

| Check | Result |
| --- | --- |
| Every `\cite` key exists in `references_verified.bib` | pass (91 distinct keys, 0 missing; checked by script) |
| Every .bib entry is cited | pass (5 uncited entries removed; 91 remain) |
| Undefined citations or references in `main.log` | 0 |
| Identifier matches title | pass for all 91: arXiv ids and DOIs were written from the registry response, not typed by hand |
| Duplicate entries | none; Lutjens et al. (CoRL 2019) and Everett et al. (TNNLS 2022) are two distinct papers and both are cited for the certified-defense line |
| Claims stronger than the source | Checked sentence by sentence against `citation_claim_map.csv`. Three sentences were weakened during this pass: market-making models (no claim that venues meter re-quotes is attributed to the cited papers), Pasikhani et al. (no claim about the victim being a conventional controller), finance attacks (the "no turnover" statement is attributed to He et al. only, which was text-searched) |
| Off-topic cluster dominating | no; see cluster table in citation_search_log.md |
| Share of references directly relevant to the locked topic | 80 of 91 (88%), above the 60% requirement |
| Verification level | 2 full text, 57 abstract only, 32 metadata only. The 32 metadata-only entries support generic or textbook statements; those that carry a specific claim are listed in citation_todo.md |
