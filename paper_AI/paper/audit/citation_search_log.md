# Citation search log

Date: 27 Nov 2026.

## Sources and how they were used

| Source | Use | Result |
| --- | --- | --- |
| arXiv API (export.arxiv.org, `id_list` queries in batches of 10) | Exact title, full author list, year, comment and journal reference, abstract for every arXiv-hosted candidate | 58 ids queried, 58 resolved, all titles matched the intended paper |
| Crossref API (`query.bibliographic`) | DOI, title, authors, venue, volume, issue, pages for journal and proceedings papers and books | 69 queries; a hit was accepted only if title and first author matched |
| Publisher pages through web search (JMLR, PMLR, USENIX, Springer) | Four entries without DOI in Crossref, and the Perninge abstract | all four resolved |
| Web search | Discovery and the novelty check | see novelty_check.md |
| DBLP API | Intended for venue and page numbers of conference papers | **unreachable from the build environment** (requests timed out); page numbers are therefore missing for several conference entries |
| OpenReview | ICLR 2027 leads (WRAP, VSAD, Clawdrain) | browser-verification page only; WRAP and Clawdrain were resolved to public arXiv versions instead |
| Google Scholar, Semantic Scholar, SSRN | not used | |

## Inclusion and exclusion

Included: a paper that (1) resolved at a registry with matching title and first author, and (2) supports a specific sentence in the manuscript. Excluded: unresolved leads; candidates that resolved but ended up supporting no sentence.

## Resolved seeds

- HyRL: arXiv:2204.00654; published at ACC 2022, pp. 2663-2668, doi:10.23919/acc53348.2022.9867627.
- He, Sutter, Gonon: arXiv:2508.14757; NeurIPS 2025 (arXiv comment and NeurIPS virtual page).
- Perninge 2023: "Non-Markovian Impulse Control Under Nonlinear Expectation", Applied Mathematics & Optimization 88, article 72, doi:10.1007/s00245-023-10049-7.
- WRAP (plan: OpenReview PAuiNuuuNV): public version "Adversarial Training for Deep Hedging in Nonstationary Markets", Schneider, Looser, Garin, Liu, Kuhn, arXiv:2610.07162. Cited as the arXiv preprint. Matching the OpenReview id to this arXiv paper rests on the method name (WRAP) and topic; confirm.
- Clawdrain (plan: OpenReview 9xiMjRLKDP): arXiv:2603.00902. The author list changed between versions (v1: Dong, Feng, Wang; v3: Dong, Guo, Lu, Wang); the bibliography uses v3.
- SCORE (#33643): style reference only; not cited, so no public-version search was needed.

## Literature clusters in the final bibliography (91 entries)

| Cluster | Count |
| --- | --- |
| 1 Anchors and seeds (HyRL, He et al., Perninge, WRAP, Clawdrain) | 5 |
| 2 Closest competing work: observation attacks, non-return objectives, robust and certified RL, smooth and Lipschitz policies | 37 |
| 3 Foundational theory: impulse control, transaction costs, bands, hybrid and event-triggered control, probability, time discretisation | 25 |
| 4 Security background: sensor attacks on control systems, resource-exhaustion attacks, detection | 13 |
| 5 Baselines, tools, environments, RL-for-finance | 9 |
| 6 Peripheral (switching cost in learning theory) | 2 |

Clusters 1 to 4 concern the locked topic directly: 80 of 91 entries (88%).

## Candidate pool versus final list

127 candidates were checked at a registry (58 arXiv, 69 Crossref queries, some overlapping); 96 received a BibTeX entry; 91 are cited. See references_rejected.md for the rest.
