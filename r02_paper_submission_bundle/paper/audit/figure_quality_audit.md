# Figure quality audit

Every page with a figure was rendered at 150 dpi to `figure_previews/page_XX_fig_YY.png` and looked at after the final compile. Comparison reference: SCORE Fig. 1 and Fig. 2 (`reference_figures/score-02.png`, `score-08.png`). Icons: none (fontawesome5 not installed). Smallest text in any figure: `\scriptsize` (7 pt), drawn at final size, no `\resizebox`.

| File | Label | Page | Width | Arrows routed cleanly | Arrow over text | Text overlap | Readable at print size | House colours | Grayscale cue | Caption states finding | Rendered and inspected | Compared with reference | Fixes made | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fig_overview.tex | fig:overview | 2 | full | yes | no | no | yes | yes | dashed/sharp red, thick green, double purple | yes | yes | yes, same row-of-boxes grammar | moved float so it lands on page 2; widened gap between fee-budget and certificate boxes | pass |
| fig_threat_model.tex | fig:threat | 3 | single | yes | no | no | yes | yes | dotted red arrow, dashed observe arrow | yes | yes | yes | moved the eps label off the dotted arrow | pass |
| pgfplots (figFrequency) | fig:frequency | 4 | single | n/a | n/a | legend sits in the empty upper-left corner | yes | yes | marks and dash patterns differ per series | yes | yes | yes (SCORE Fig. 2) | y-range set so the legend clears the curves | pass |
| fig_pipeline.tex | fig:pipeline | 5 | full | yes | no | no | yes | yes | as above | yes | yes | yes | first render: arrow labels collided with boxes and the trust-boundary label sat on the feedback arrow; boxes narrowed, labels shortened, boundary label moved inside the top of the region | pass |
| pgfplots (figPhase) | fig:phase | 9 | full, two panels | n/a | n/a | no | yes | yes | yes | yes | yes | yes | none | pass |
| pgfplots (figWrapper) | fig:wrapper | 10 | single | n/a | n/a | no | yes | yes | yes | yes | yes | yes | y-range raised so the legend clears the bound line | pass |
| pgfplots (figAdaptive) | fig:adaptive | 10 | single | n/a | n/a | no | yes | yes | yes | caption says "placeholder", states no finding by design | yes | n/a | legend moved below the axis; placeholder label in a red box inside the axis | pass as a placeholder; **must be replaced by real data** |
| fig_theory_dependencies.tex | fig:deps | 16 | single | mostly: eleven arrows in a small space, several crossings | no | no | yes | yes | four node styles (gray rounded, blue, purple double, green thick) | yes | yes | no close analogue in the references | rows respaced, trunks separated | pass, but dense; a wider layout or dropping the experiment node would make it cleaner |
| fig_experimental_setup.tex | fig:setup | 19 | full | yes | no | no | yes (fractions in the frequency box are the smallest text) | yes | as above | yes | yes | yes | none | pass |

Remaining cosmetic points: Figure 9 floats alone on the last page; Figure 8 is dense.
