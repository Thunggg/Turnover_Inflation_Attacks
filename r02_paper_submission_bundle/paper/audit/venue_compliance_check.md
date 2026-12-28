# Venue compliance check: USENIX Security

Sources for the rules: USENIX Security '26 and '27 calls for papers and the '26 instructions for authors, read through web search snippets on 27 Nov 2026. **The USENIX Security '28 call for papers did not exist at that date**, so every rule below must be re-checked when it appears. The prompt targets "2028 cycle 1 (about Aug 2027)"; the '27 cycle 2 deadline found is 26 Jan 2027.

| Rule | Status | Evidence / note |
| --- | --- | --- |
| Official author kit | **FAIL (blocking)** | `usenix-2020-09.sty` could not be downloaded: usenix.org is not reachable from the build environment. `main.tex` loads the official file if it is present in the folder and otherwise a labelled stand-in (`usenix-compat.sty`) that reproduces the documented layout. The USENIX templates page currently lists `usenix2019_v3.sty` and `usenix2019_v3.2.tex`; the prompt names `usenix-2020-09.sty`. Download the file named in the call for papers, drop it next to `main.tex`, adjust the `\IfFileExists` line if the name differs, recompile, re-check the page count |
| `\documentclass[letterpaper,twocolumn,10pt]{article}` | pass | main.tex line 1 |
| US letter, two columns, 10 pt Times, 7 in x 9 in text block | pass with the stand-in (0.75 in side margins, 1 in top and bottom, 0.33 in gutter); re-check with the official file | |
| No change to margins, fonts, spacing; no `\vspace` tricks, `savetrees`, `titlesec` | pass | none used |
| Body at most 13 pages | pass | body (Introduction to Conclusion) ends on page 11; about 10.6 pages with the stand-in style |
| Paper understandable without appendices | pass | all statements, proof sketches, protocol and results are in the body |
| Appendix titled "Ethical Considerations" | pass, with a difference from the prompt | The prompt says "Ethics Considerations"; the '26/'27 calls say "Ethical Considerations". The call wins. Starts on page 11 |
| Appendix titled "Open Science" | pass | starts on page 12 |
| Position of the two appendices | pass | after the body, before the references and optional appendices, as the '26 instructions require |
| Anonymous submission | pass | author block "Anonymous Author(s)"; PDF metadata author "Anonymous"; no acknowledgements, grants or identifying links; the artifact link is a red placeholder to be filled with an anonymised URL. One phrase to check: Section 8.1 says "our simulator" for E3, which is fine if the simulator is not otherwise public under the authors' names |
| Numeric citations, style `plain` | pass | |
| Section order | pass | Introduction, Background, Threat Model, Motivating Study, Design, Analysis, Implementation, Evaluation (by RQ), Discussion and Limitations, Related Work, Conclusion, Ethical Considerations, Open Science |
| Responsible disclosure | pass | discussed in Ethical Considerations: no real system involved; pending items marked |
| Figure widths | pass | single-column figures use `\columnwidth`, full-width ones `figure*` |
| Fonts embedded | pass | `pdffonts`: all 13 fonts embedded |
| Total length | 19 pages (body 10.6, mandatory appendices 1, references 4, optional appendices 3.5) | within the expected 18 to 24 |
| LaTeX errors, undefined references or citations | none | |
| Overfull boxes over 2 pt | none | one of 0.96 pt in the bibliography |
| Artifacts available at submission | **not yet**: anonymised repository link missing | |
| Submission terms, ORCIDs, topic selection on HotCRP | author action | |

Items to confirm in the call for papers: the template file name; whether the two mandatory appendices have a page cap (one page each in the '26 final-paper instructions); whether artifact submission has a separate deadline (three days after the paper in '27 cycle 2).
