# Summary

Numbers are in bps a month unless stated, with the source file in backticks. Registered results were fixed
before the data were read. Post-registration results were run after, and replace none of them.

## The question, and a warning about it

The proposed question is "How much do conclusions about stock-return anomalies depend on the researcher's
choices?" It is not new. Scheuch and Voigt (arXiv 2612.01559, version read in part) run 23,040
specifications of each of 170 characteristics. Chen and Welch (arXiv 2607.06502, first pages read) compare
sample period and universe on about 200 OSAP portfolios. Coqueret and Perignon, Walter, Weber and Weiss, Soebhag, van Vliet and Verwijmeren, and Meng and Chen cover
close versions (`docs/revision/literature.md`, sections 2 and 6). A paper framed that way would not be novel.
The search used web search, Crossref and arXiv only, and should be repeated on SSRN and Google Scholar.

## A better and narrower framing

What the results support is smaller. A pre-registered test asked which published anomalies still earn a
positive return after publication. This pack shows how that one verdict moves under pre-listed alternatives:
1,944 combinations of return measure, weighting, window start, sample period, lag rule and correction, plus
eras, costs and borrow fees. The contribution is a registered anchor, the spread around it, and a plain
statement of what the data cannot separate.

Candidate titles or questions:

1. **How many published stock anomalies still pay after publication? A pre-registered test and what moves its
   verdict.** Recommended. It matches the strongest results (the survivor count and its sensitivity) and
   claims no new method.
2. **Publication or calendar era? What a pre-registered test of anomaly decay can and cannot separate.**
   Honest, but the answer is "not cleanly".
3. **Eleven survivors and 1,944 alternatives: how fragile is a registered survivor count?** Sharp, but reads
   as a pure robustness exercise.

Recommendation: title 1, with the specification curve as the central exhibit and the era question as the
main caveat.

## Main findings, in order of strength

Sources: decay in `results/h1_decay_pooled.csv` and `results/revision_decay_*.csv`; survivors in
`results/h2_summary.csv` and `results/revision_spec_curve_*.csv`; other files are named in the text.

1. **Pooled returns are lower after publication.** The registered coefficient is -24.33 (t -4.76), 41% of the
   in-sample mean of 58.94. With anomaly and month fixed effects it is -23.08 (t -2.95).
2. **That fall cannot be pinned on publication.** Adding a calendar break takes the coefficient from -38.73
   (break after 1995) to between +1.60 and -4.08 (breaks after 2002 to 2005). Shuffling each anomaly's pair of
   dates never gives a coefficient as negative as the real one (0 of 1,000, though almost every draw leaves some
   anomaly without in-sample months). Shuffling only the publication years does so 23.1% of the time. So the
   anomalies' own dates matter, but publication timing is not shown to matter beyond the end of the original
   sample.
3. **The survivor count moves a lot with reasonable choices.** The registered rule gives 11 of 208. Across the
   1,944 combinations the median is 7, the quartiles 3 and 18 and the range 0 to 85. Only 2.1% give exactly 11,
   and 61.1% give fewer. Three signals survive in at least half of the combinations that test them: SmileSlope,
   AnnouncementReturn and Mom12mOffSeason, the last not one of the registered 11. The grid was designed after
   most separate results were known, and its combinations overlap heavily.
4. **Value weighting and liquidity screens cut the registered survivors.** 2 of the 9 testable survive in
   value-weighted deciles, against 9 of 9 for the same signals in the original file, and 4 of 11 above the NYSE
   20th percentile (`results/revision_tiny_counts.csv`). "Not detected" is not "gone".
5. **Net of costs, little is testable and the one pass is fragile.** Only 22 signals have validated costs, and 6
   of the 11 gross survivors have no cost series (`results/revision_costs_status.csv`). ShortInterest passes (net
   65.68, BY p 0.0449, `results/revision_survivors_net.csv`), but stops passing at an assumed borrow fee of about
   0.08% a year (`results/revision_survivors_shortinterest.csv`), and its gross return fails BY in all five
   alternative files (`results/revision_tiny_survivors.csv`). Borrow fees are not in the data.
6. **Weak or inconclusive.** The 24-month holdout (net 85.19, p 0.212, `results/h5_holdout.csv`) had 24% power even
   if the in-sample net mean were true (`results/revision_costs_power.csv`). The cost and decay link (H4) is not a
   finding: p 0.048, but t -0.94 with a control (`results/revision_costs_h4.csv`). The international check met its
   registered "strong" label, but only 2 of 4 signals pass and DivYieldST is an approximate match
   (`results/v2_i1_signals.csv`; attribution in `README.md`). Part 1 could only have detected an edge of about
   6.7% a year or more (`momentum-trading-strategy/results/revision_power.csv`).

## What we cannot claim

* That the question or the grid is new, or that publication caused the decay.
* That the other 197 anomalies are "gone". Tests have low power for modest anomalies.
* That ShortInterest, or any anomaly, earns money after all costs.
* That the 11 survivors are real, or that 11 is the right number.
* That the registration is proven to have been public before the results. GitHub shows it was pushed first, not
  that the repository was public at that minute (status header of `PREREGISTRATION.md`).
* That the later checks were blind: their reference numbers were seen first.
* That a person has independently checked the work. Only automated review has been done.
