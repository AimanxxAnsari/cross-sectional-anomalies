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

1. **Returns are lower after publication.** The registered pooled coefficient is -24.33 (t -4.76), 41%
   of the in-sample mean of 58.94 (`results/h1_decay_pooled.csv`). It stays at -23.08 (t -2.95) with anomaly
   and month fixed effects (`results/revision_decay_models.csv`). This is the most robust result. Its cause
   is the next point.
2. **The survivor count is not stable under other reasonable choices.** The registered rule gives 11 of 208
   (`results/h2_summary.csv`). Across the 1,944 combinations the median count is 7, quartiles 3 and 18, range
   0 to 85. Only 2.1% of combinations give exactly 11, 61.1% give fewer, and 142 give none
   (`results/revision_spec_curve_summary.csv`). The registered combination returns exactly the registered 11.
   Medians: BY 5, BH 18; raw 2, CAPM 13 (`results/revision_spec_curve_by_choice.csv`).
   Only 3 signals survive in at least half of the combinations in which they are tested: SmileSlope, AnnouncementReturn
   and Mom12mOffSeason, the last not one of the registered 11 (`results/revision_spec_curve_by_signal.csv`).
   The grid was designed after most separate results were known.
3. **Publication and calendar era are not separated.** A calendar break dummy removes the publication
   effect for breaks after 2002 to 2005 (+1.60, +0.37, -2.18 and -4.08 for 2002, 2003, 2004 and 2005) and leaves it
   large for breaks in the 1990s (-38.73 for 1995) (`results/revision_decay_models.csv`). In-sample returns
   fall with the calendar too (87.70 in 1995 to 2004, 34.36 in 2005 to 2014, `results/revision_decay_era_means.csv`).
   Shuffling date pairs destroys the result (0 of 1,000 draws as negative). Shuffling only the publication
   year, with the same fixed effects, gives 23.1% as negative (`results/revision_decay_permutation_pairs.csv`).
   Each anomaly's dates matter, but the publication year adds little beyond the end of the original sample.
4. **Value weighting and liquidity screens cut the registered survivors.** 2 of the 9 testable survive in
   value-weighted deciles and 4 of 11 above the NYSE 20th percentile, against 9 of 9 for the same signals in
   the original file (`results/revision_tiny_counts.csv`). "Not detected" is not "gone".
5. **Net of costs, almost nothing is testable, and what passes is fragile.** Only 22 signals have validated
   costs, and 6 of the 11 gross survivors have none (`results/revision_costs_status.csv`). One passes,
   ShortInterest (net 65.68, BY p 0.0449, `results/revision_survivors_net.csv`). It fails in all five alternative
   files (`results/revision_tiny_survivors.csv`). Its raw net test stops rejecting at an assumed borrow fee of
   about 0.08% a year, though its mean reaches zero only at 7.9% (`results/revision_survivors_shortinterest.csv`).
   The data have no borrow fees, and the cost proxy is an upward-biased estimate of the bid-ask spread only.
6. **Weak or secondary results.**
   * The 24-month holdout (net 85.19, p 0.212, `results/h5_holdout.csv`) had simulated power of 24%
     (`results/revision_costs_power.csv`). It says nothing either way.
   * The international check met its registered "strong" label, but only 2 of 4 signals pass and DivYieldST
     is an approximate match (`results/v2_i1_signals.csv`). Derived from JKP Global Factor Data
     (https://jkpfactors.com), Jensen, Kelly and Pedersen (2023), CC BY-NC 4.0. Changes: monthly returns
     summarised into means, t-statistics and tests.
   * H4, the cost and decay link, is not a finding (slope -0.331, p 0.048, falling to -0.150 with a control,
     `results/revision_costs_h4.csv`).
   * Part 1 is a short case study. The smallest detectable annual outperformance is 6.7% (one-sided) or 7.6%
     (two-sided) (`momentum-trading-strategy/results/revision_power.csv`).

## What we cannot claim

* That the question or the grid is new.
* That decay is caused by publication. The data do not separate it from the calendar.
* That the other 197 anomalies are "gone". Tests have low power for modest anomalies and value-weighted
  files have fewer signals.
* That ShortInterest, or any anomaly, earns money net of all costs. There are no borrow fees and no price impact.
* That the 11 survivors are real, or that 11 is the right number. It moves with the choices in the grid.
* Anything that needs independent human review. The checking was done by AI review agents (`disclosure.md`).
* Anything out of sample beyond 24 months. The registered forward test has not run.
* That the checks are blind. The reference numbers were seen beforehand.
