# Reference style report

What was read. `00_Reading_guide.pdf` and `00_Reading_list.md` in full. For the three PDFs: text extracted for all pages; read closely: abstract, introduction, contribution list, section headings and every figure and table caption. Pages rendered to `reference_figures/` at 110 dpi: SCORE pages 2 and 8; HyRL pages 1 to 5; He et al. pages 6 to 9. Inspected by eye: SCORE pages 2 and 8 (the only reference with an overview diagram and a house style worth copying). The HyRL and He et al. renders were produced but not inspected one by one; their figures are trajectory plots and loss curves, described from captions.

## Per paper

| | SCORE (#33643, style reference) | HyRL (arXiv:2204.00654) | He, Sutter, Gonon (arXiv:2508.14757) |
| --- | --- | --- | --- |
| Title pattern | Short name, colon, subtitle with the gap ("... and the Center-to-Neighborhood Gap ...") | Name, colon, mechanism | Descriptive, no name |
| Abstract | about 190 words, 9 sentences: setting, gap, framework, theory, 4 sentences of concrete counts (215/606, 34/313, 13/224), scope disclaimer | about 80 words: setting, failure, method, examples | about 160 words: setting, vulnerability, method, results, no numbers |
| Intro opening | Three sentences to the failing case, then a named gap | Autonomous vehicle and obstacle: noise makes it crash (concrete failing example with Fig. 1) | Market context, then model misspecification |
| Contributions | Inline numbered (i) to (iv), each tied to a number or guarantee, closed by a scope sentence | Narrative | 3 bullets |
| Section order | Intro, Related Work, Method, Theory, Evaluation, Limitations, statements | Intro, Preliminaries, Motivating examples, Method, Results | Intro, Framework, Attacks, Algorithms, Experiments, Conclusion |
| RQs | Four bold "RQk: name." paragraphs in the intro; evaluation answers each | none | none |
| Main table | booktabs, counts with denominators, proposed/audit row last | none | loss tables in appendix |
| Limitations | Dedicated paragraph; negative results stated plainly | brief | brief |

## Figure grammar observed (SCORE Fig. 1, page 2)

Full width, one row of six rounded boxes, left to right; pastel fill with a darker border of the same hue (blue, purple, orange, cyan, green, red); small circled icon above each box; bold title line and a smaller second line in each box; thin dark arrows with small heads that stop short of the boxes; one green routed arrow with an inline label; a second row of three wide "guarantee" boxes in green, blue, red; caption with a bold first sentence stating the point and a closing sentence that colour is redundant with labels. Text in boxes is about caption size for titles and one step smaller for sublabels. SCORE Fig. 2 (page 8): single PGFPlots axis, light grid, legend above the axis, marks plus error bars.

## House style derived (implemented once in `figures/tikz_styles.tex`)

- Palette: blue honest, red adversarial, green defense, purple theory, gray infrastructure; pastel fills, darker border of the same hue.
- Shapes carry the same information as colour: adversarial boxes are dashed and sharp-cornered, defense boxes have a thick border, theory boxes a double border.
- Arrows: solid for data, dashed for control or verification, dotted red for adversarial flow; Stealth heads, `shorten` 2pt; labels on white background.
- Box text: bold title in `\footnotesize`, one sublabel line in `\scriptsize` (7pt at 10pt body).
- Captions: bold first sentence states the finding; plots that are numerical validation say so; placeholders carry the mandated label.
- Plots: one `hs/axis` style, light grid, same colour and mark per role in every plot (clean blue circles, attacked red dashed triangles, defense green squares, bounds purple dash-dotted).
- No icons: `fontawesome5` is not installed in the build environment, and the diagrams read without them.

## Patterns applied from the 236-paper statistics in the prompt

Abstract of 9 sentences with concrete numbers (about 215 words); concrete failing example in the first paragraph of the introduction; exactly 3 contribution bullets, each with a number or a guarantee; overview Figure 1 on page 2 with panels (a) failing and (b) proposed, same entities in the same positions; evaluation organised by RQ with a bold one-line answer; booktabs tables with direction arrows and the proposed method last.

Nothing was copied from the reference papers: no sentence, figure, table or number.
