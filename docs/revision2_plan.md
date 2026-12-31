# When do stock anomalies fade? Analysis plan

**Authors:** Aiman Ansari and Kaustubh Jagtap
**Date:** 31 December 2026
**Status:** fixed before the analysis described here was run on returns

**Version note.** The design was first committed to the project repository on 30 December 2026 (commit
`ca2185f`). This version changes the wording and layout only. The models, decision rule, settings and
checks are the same.

## Summary

Returns on published stock anomalies are lower after publication than in the original samples. This study
asks when the fall begins: at the end of the original sample, or at publication. The two are often
combined in one estimate, but they point to different explanations.

The study uses 208 published predictors and estimates the two changes separately. This plan fixes the
primary model, the size of effect that counts as large, the rule for reading the result and the
robustness checks.

**This plan is not blind.** It follows an earlier registered study on the same data, and many related
estimates have already been seen. Section 2 lists them. The plan changes no result of the earlier study.

## 1. Data and windows

Returns are monthly long-short portfolio returns from the October 2026 release of Open Source Asset
Pricing (Chen and Zimmermann, 2022), up to December 2023. The sample is the 208 predictors in the earlier
registered decay test, in every version of the analysis. The holdout period, January 2024 to December
2025, is not used.

The source gives years, not months. Each anomaly has four windows, which do not overlap and cover every month:

| Window | Months |
|---|---|
| Pre-start | before January of the first year of the original sample |
| In-sample | January of the first year to December of the last year of the original sample |
| Post-sample | the next January to December of the publication year |
| Post-publication | the following January to December 2023 |

The earlier study counted pre-start months as in-sample. By start and end years, at least 36,782 of its
110,474 in-sample months (33%) came before the original samples, across 165 of the 208 predictors. This
study corrects that and reports the exact count. After the correction no predictor should have fewer than 12 in-sample months; the
lowest, from dates alone, is 49. Any that do are listed.

## 2. Evidence already seen

These estimates come from the earlier study and use its uncorrected in-sample window. Units are basis
points (bps) a month. Here b1 is the change from the in-sample to the post-sample window, and b2 is the
change from the in-sample to the post-publication window.

| Model | b1 | b2 | b2 - b1 |
|---|---|---|---|
| Registered pooled model | -14.8 | -24.3 | -9.6 |
| Anomaly fixed effects | -14.2 | -26.4 | -12.2 |
| Month fixed effects | -21.9 | -19.8 | +2.0 |
| Anomaly and month fixed effects | -21.2 | -23.1 | -1.9 |

The last column is simple subtraction. No standard error for b2 - b1 had been calculated.

Also seen:

* **Primary model on the old window.** b1 has a two-way clustered t of -3.32. Whether the outcome is A or C
  (section 3) is therefore likely to depend on how precisely b2 - b1 is estimated.
* **Stacked design around publication.** -12.3, with t of -1.74 clustered by month and -1.50 clustered by
  month and anomaly (standard error 8.17). This leans towards a publication effect. With any unpublished
  predictor as a control it is -6.8 (t -0.93 by month, -0.81 two-way).
* **Published minus unpublished in the same months.** With all unpublished predictors as controls, +0.3
  (t 0.03) overall and -23.3 (t -2.38) in 1995 to 2004. With controls past their sample end, +10.7 (t 1.06) and -8.7 (t -0.84).
* **Calendar breaks after 2002 to 2005.** b2 is -7.5 to -15.6 in value-weighted deciles and +1.5 to -7.5
  above the NYSE 20th size percentile.
* **Reassigned dates.** Shuffling pairs of dates between predictors gave 0 of 1,000 draws as negative as the
  estimate. Shuffling publication years only gave 23.1%.
* **Published work.** McLean and Pontiff (2016), Table I, report mean returns of 0.582, 0.402 and 0.264% a
  month in sample, out of sample and after publication. Meng and Chen (2026), Table 1, report -0.16%
  post-sample and -0.28% post-publication on nearly the same data.
* **Feasibility counts** in section 5.3, which use dates and no returns.

## 3. Primary model and decision rule

### 3.1 What is estimated

* **Sample-end effect:** b1, the post-sample mean minus the in-sample mean.
* **Publication effect:** b2 - b1, the post-publication mean minus the post-sample mean.

### 3.2 Primary model

Monthly returns are regressed on post-sample and post-publication indicators, with anomaly and month fixed
effects. Pre-start months are dropped. Standard errors are clustered by month and anomaly (CR1). Tests and
95% intervals use a Student t reference with degrees of freedom equal to the smaller number of clusters
minus one. Tests of both effects are two-sided at 5%. The variance of b2 - b1 comes from the full
clustered covariance matrix.

**Assumption.** The last original sample ends in 2014 and the last publication is in 2016. From 2017 every
predictor is published, so later months contain no comparison with an unpublished one. They enter
through the anomaly effects, and b2 relies on decay not varying by predictor or by time since
publication. The estimates are read as averages under that assumption. A version ending in December 2016 is always reported beside the primary model.

### 3.3 What counts as a large publication effect

The benchmarks come from McLean and Pontiff (2016), as a share of the in-sample mean:

* **Main benchmark, 23.7%.** From their raw means: (0.402 - 0.264) / 0.582.
* **Larger benchmark, 32%.** From their headline declines of 26% out of sample and 58% after publication.

On the earlier in-sample mean of 58.9 bps, these are about 14.0 and 18.9 bps. The study uses the re-estimated
in-sample mean, taken from the pooled model without fixed effects on the corrected window. The benchmark
is treated as fixed. A version that lets the in-sample mean vary, using the block bootstrap in section 4 (A2),
is reported beside it.

### 3.4 Decision rule

"Interval" means the 95% interval for b2 - b1.

| Outcome | Condition | Conclusion |
|---|---|---|
| A | b1 is significantly negative, and the interval includes zero and excludes a fall as large as the main benchmark | The decay begins before publication. A publication effect as large as the main benchmark is ruled out in these data |
| B | b2 - b1 is significantly negative | Returns fall further after publication, on top of any fall at sample end |
| C | Neither A, B nor D | The data cannot separate the two. The width of the uncertainty is reported |
| D | b2 - b1 is significantly positive | Returns are higher after publication than between sample end and publication |

If the interval excludes only the larger benchmark, the outcome is C and this is stated. Results against
both benchmarks are always reported.

Outcome A is about timing only. It does not show why returns fall at sample end. Selection in the original
papers, calendar time and early trading could each produce it.

### 3.5 Role of the stacked design

The stacked design (section 5.3) is a second way to estimate both effects. Its 24-month version, with
two-way clustering and the main benchmark, is classified by the same rule.

* The publication stack counts as **informative** if 2.80 times its two-way standard error is smaller than the
  main benchmark.
* If it is informative and its outcome differs from the primary model's, the overall outcome is C.
* If it is not informative, the primary model stands, unless the two contradict each other (A against B, or D
  against A or B). In that case the outcome is C.

The abstract of the paper will state the stacked design's outcome and precision in either case.

Only the primary model and the 24-month stacks can determine the outcome. All other analyses are reported
beside it, including any that disagree.

## 4. Core estimates

**A1. Corrected window.** Every decay model is estimated in three ways: with the earlier study's window, with
pre-start months dropped (main), and with pre-start months kept under their own indicator. The earlier
study's decay test (H1) and its test of trading costs and decay (H4) are repeated on the corrected window
with their original settings and one-sided tests, with two-sided p-values beside them. For H4, both the
in-sample mean and the in-sample spread are recalculated. As a check, the earlier window must
reproduce the published estimate of -24.3307 bps and 110,474 in-sample months.

**A2. Both effects in every model.** For each model in the earlier study, b1, b2 and b2 - b1 are reported with
standard errors, t-statistics, two-sided p-values and 95% intervals. Clustering by month and by month and
anomaly are shown side by side. Two further versions are reported:

* **Block bootstrap.** Whole months are resampled across all predictors in circular blocks of 12 months, with
  2,000 draws (seed 20261230). All fixed effects are re-estimated in each draw, and a month drawn twice has
  weight two and one month effect. The standard error and the 2.5 to 97.5 percentile interval are reported,
  with the number of draws that could not be estimated. This is done for the primary, pooled and
  anomaly-effects models.
* **Equal weight per anomaly.** Weighted least squares with weight equal to one over the number of months kept,
  applied to the fixed effects as well,
  because pooling gives more influence to predictors with long histories.

An early estimate of precision, 2.80 times the standard error of b2 - b1, is reported beside the benchmark.
The power analysis (A9) replaces it.

All estimators are first tested on simulated data with known effects. The core estimates are accepted only if they
recover known values of b1 and b2, and if b2 - b1 equals the estimate from a re-parameterised regression in
which it is a single coefficient.

## 5. Robustness

### 5.1 Event-time path (A3)

Mean returns are plotted by year relative to sample end, from -5 to +10, and separately relative to
publication. Years at or beyond the end points are grouped. With anomaly and month effects and no
never-published group, the path is identified only up to a linear trend, so two reference years are set: the
last year before the event and the earliest grouped year. The path is descriptive.

### 5.2 Calendar time (A5)

Month fixed effects absorb every possible break date, so a single break dummy is not a stricter control.
Break-year estimates are reported for every year from 1995 to 2010, for b1 and b2 - b1, with an explanation
of why they differ from the month-effects model. They are repeated in value-weighted deciles and above the
NYSE 20th size percentile. Same-month comparisons of published and unpublished predictors are shown by era
for both control groups together.

### 5.3 Stacked design (A4)

The earlier stacked design could mix in-sample and post-sample months before publication. Two separate stacks
replace it.

* **Sample-end stack.** The months before are in-sample only. The months after stop at the treated predictor's
  publication, so a publication effect cannot enter. Controls are past their own sample start and still in
  sample.
* **Publication stack.** The months before are post-sample only, and treated predictors must have the full number
  of them. A version that allows fewer is reported beside it. Controls are past their sample end and
  unpublished.

Controls must keep their status through the whole window, and the number of cohorts and predictors lost to this
is reported. Fixed effects are cohort by month and cohort by predictor. The stacked b1 comes from the first
stack and the stacked b2 - b1 from the second. Both are reported with clustering by month and with clustering by month and anomaly, side by side. The two-way version is the
one used in the decision rule.

Counts from dates alone:

| Months each side | Publication stack: cohorts of 35 | Treated predictors | Median controls per cohort | Sample-end stack: cohorts of 34 | Treated predictors |
|---|---|---|---|---|---|
| 24 | 29 | 193 | 11 | 33 | 205 |
| 36 | 19 | 142 | 5 | 32 | 201 |
| 60 | 4 | 16 | 1 | 30 | 189 |

The gap between sample end and publication ranges from 2 to 11 years, with a median of 4. The 24-month
version is the main one because only it has wide coverage. The 36- and 60-month versions are reported in full
and described as thin.

The stacks measure the first 24 months after an event, while the primary model averages over all later
months. The two can differ if the effect grows with time, and the paper will say so.

One estimator that is robust to staggered timing with varying effects will be added. The method and its citation
will be verified first. The choice will then be made using simulated data and design counts only, and
recorded as an amendment before the estimator is applied to returns.

### 5.4 Reassigned dates (A6)

In the earlier test, 996 of 1,000 draws left at least one predictor with no in-sample window. Two constrained
versions replace it, both with two-sided p-values:

* **For b2 - b1:** the publication lag, the publication year minus the last sample year, is swapped between
  predictors. Sample dates stay fixed and the real lags of 2 to 11 years are kept.
* **For b1:** the sample start, sample end and publication dates are swapped as one set.

A swap is accepted only if both predictors keep at least 12 in-sample and 12 post-publication months. A
rejected swap counts as a step without change, which keeps the draws uniform. Each version uses 1,000 kept
draws from each of four chains with different seeds. Acceptance rates, autocorrelation and agreement between
chains are reported. If the chains disagree, the test is reported as failed. The earlier results are kept and
labelled.

### 5.5 Imprecise dates (A7)

The publication year is moved one year earlier, as a stand-in for circulation as a working paper, and one and
two years later. The last sample year is moved one year each way. One date moves at a time. Cases where
publication would fall before sample end are skipped and counted. Actual working-paper dates are not in the
data, which is a limitation.

### 5.6 Related predictors (A8)

The 208 predictors come from about 139 papers, a count that will be confirmed. The core estimates are
repeated with clustering by paper and month, and with one randomly chosen predictor per paper over 1,000 draws
(seed 20261230). For the second, the median and the 2.5 to 97.5 percentile range are reported. This range
shows sensitivity to the draw and is not a confidence interval. The estimates are also repeated on the 162
predictors classed as "clear" by the data source, leaving out the 46 classed as "likely".

### 5.7 Statistical power (A9)

Residuals from the primary model are resampled in 12-month blocks of whole months, a known b2 - b1 is added, and
the primary test is applied. Effects run from 0 to 40 bps in steps of 5, with 1,000 draws each (seed 20261230).
The rejection rate at zero effect is reported. A second version lets the effect differ between predictors, with
a spread estimated from the individual contrasts net of sampling error, because resampling whole months
alone may make detectable effects look too small. The smallest effect detectable with 80% power is reported
beside the benchmark in the main text.

### 5.8 Selection (A10, exploratory)

Each predictor's fall at sample end is related to its in-sample t-statistic. A steeper fall for weaker
t-statistics would be consistent with selection but would not prove it. The in-sample mean enters both
measures, so noise alone creates a negative link. That link is simulated under no true relation and shown
beside the estimate.

## 6. Supporting evidence: which anomalies survive

The earlier study's survivor tests are supporting evidence. They are reported more completely than before.

* **B1. Gross and net.** The earlier registration defined survival on returns net of costs. The 11 of 208 that
  pass before costs are called gross survivors, and the registered net result, 1 of 22, is reported beside
  them. Net mean, turnover and cost are reported for all 22 predictors with a cost estimate. Three gross
  survivors have negative net means: SmileSlope (-51 bps), AnalystRevision (-153) and dCPVolSpread (-161).
* **B2. Short interest.** Adjusted p-values are reported at 0, 2, 4, 8, 12 and 18 lags (0.396, 0.117, 0.045,
  0.026, 0.025 and 0.012), and without the six best months (0.75).
* **B3. Specification grid.** Results are reported by return measure and correction, not as one pooled median.
  Median counts are 2 for raw returns, 13 for CAPM alphas and 10 for six-factor alphas. Of the 216 raw-return
  specifications with the Benjamini-Yekutieli correction, 9 give 11 or more survivors. Of the 142
  specifications with none, 131 start in 2006 or 2014. Alpha tests ask about incremental return, and the six
  factors overlap with predictors in the sample.
* **B4. Weighting.** For the 11 gross survivors, the difference in means between original and alternative
  portfolios is tested on common months, with Newey-West errors and a Benjamini-Yekutieli correction over
  the 11.
* **B5. Reporting.** The Romano-Wolf count is given as 7 to 8, because EarningsSurprise passes in 6 of 10 random
  seeds. dCPVolSpread (97 months) is flagged as a short window. The registered deflated Sharpe ratio for
  the best anomaly (SmileSlope, 0.970) is reported. The earlier registered p-values are labelled one-sided;
  the H4 value is 0.097 two-sided. Detectable effects use one convention throughout.
* **B6. Costs.** The accuracy check compares portfolio sizes, not turnover, and is described that way. The
  separate check on portfolio membership, which 21 of 22 predictors pass (AnalystRevision does not), is
  reported beside it.

Every figure in this section will be reproduced from the results files or reported as not reproducing.

## 7. Order of work and reporting

1. The corrected windows and core estimates (A1, A2), the supporting evidence (section 6), and a search for
   papers that already separate sample end from publication.
2. The robustness analyses (A3 to A10).
3. The outcome is classified under section 3.4 before any results are written up.

Every specification that is run is reported, whatever it shows. If existing work already answers the question,
or the results do not support the study's framing, work stops, that is reported, and the design is not changed
to fit.
Any later change is listed below with its date, the reason and what had been seen by then.

## 8. Code and data

The code and results are at https://github.com/AimanxxAnsari/cross-sectional-anomalies. New code is in
`src/csa/revision/` (including `windows2.py` for the windows and `contrast.py` for the contrasts) and
`scripts/revision2_*.py`. New results are in `results/revision2_*.csv`. The earlier study's results,
registrations and access logs are not altered.

## References

* Chen, A. Y. and Zimmermann, T. (2022). Open source cross-sectional asset pricing. *Critical Finance Review*, 11(2), 207-264.
* McLean, R. D. and Pontiff, J. (2016). Does academic research destroy stock return predictability? *The Journal of Finance*, 71(1), 5-32.
* Meng, S. and Chen, X. (2026). Published return predictors from machine learning to large language models. Working paper, arXiv:2605.23905v2.

## Amendments

### Amendment 1, 31 December 2026: settings for A4 and A6

**Reason.** Sections 5.3 and 5.4 left these settings open. They are fixed here before either analysis is
applied to returns. The models, benchmarks and decision rule do not change. The deposited version of this
plan is the file at commit `2348458` (doi 10.5281/zenodo.25817625).

**Already seen.** The core estimates (A1, A2), the supporting evidence (section 6) and the literature
search. In the primary model b1 is -20.16 bps, and b2 - b1 is -0.45 with a 95% interval of -13.30 to 12.40.
No stack, staggered-timing or date-swap result on the corrected window had been seen.

**A4, choosing the staggered-timing estimator.** The candidates are the imputation estimator of Borusyak,
Jaravel and Spiess (2024) and the estimator for several treatments of de Chaisemartin and
D'Haultfoeuille (2023). Callaway and Sant'Anna (2021) is simulated for comparison only. Sun and Abraham
(2021) is left out, because it would rest on the few predictors in the last publication cohort.

* **Estimand.** The mean effect of publication over months 1 to 24, with equal weight on each treated
  predictor-month, for predictors the estimator can support. The 24-month publication stack is also run on
  those same predictors.
* **Simulated cases.** The real windows, with common month shocks. Publication effects are zero, constant
  (-16 bps) or growing in a straight line from zero to -16 bps over 24 months. The fall at sample end is
  -20 bps, reached at once or in a straight line over 24, 48 or 96 months, and either equal across
  predictors or varying by sample-end cohort from half to one and a half times that size. Real returns are
  not used to set the noise: volatility is 300 bps a month for each predictor, with a pairwise correlation of
  0.1.
* **Choice, in this order.** (1) It supports at least half of the stack's treated predictors. (2) Its largest
  absolute bias in any case is at most 1.6 bps, a tenth of the main benchmark. (3) Its 5% test rejects a true
  zero effect 3 to 7% of the time. (4) The lowest root mean squared error. If none passes, the least biased
  one is reported and labelled as failed.
* **Inference.** Clustered by calendar month and predictor, with a check that flips signs in 12-month blocks.
* The chosen estimator is named in a second amendment before it is applied to returns. It does not enter the
  decision rule.

**A4, stacks.** Clusters are the original predictor and the calendar month, never specific to a cohort. If a
two-way variance is negative, the larger of the two one-way variances is used and this is stated.

**A6, date swaps.** Each chain makes 100,000 attempted swaps before its first kept draw and 10,000 between kept
draws. One chain starts from the real dates and three from other valid assignments. The chains agree if the split
R-hat is at most 1.01 and the total effective sample size is at least 1,000, both for the coefficient and for
the indicator of a draw as extreme as the estimate. Otherwise the test is reported as failed and is not
extended. The two-sided p-value is twice the smaller tail, capped at one, with one added to each count and to
the number of draws. The draws are not recentred, and their mean is reported. Predictors from the same paper
share dates, so swapping single predictors may make p-values too small. This is stated with the result.

### Amendment 2, 31 December 2026: the staggered-timing estimator

**Choice.** The estimator for several treatments of de Chaisemartin and D'Haultfoeuille (2023), on cells of
one predictor and one calendar year. It compares predictors that share a sample-end year. It was chosen by the
four criteria in Amendment 1, on simulated data and design counts. It had not been applied to returns.

| Candidate | Supported, of 193 | Largest absolute bias (bps) | Rejection of a true zero | Root mean squared error (bps) | Result |
|---|---|---|---|---|---|
| Imputation | 193 | 5.1 | 5.6 to 9.5% | 9.3 | fails on bias and rejection |
| Several treatments, yearly cells | 147 | 0.0 | 4.4 to 4.5% | 14.7 | chosen |
| Several treatments, monthly cells | 147 | 0.0 | 4.0 to 4.1% | 39.4 | passes, less precise |

Source: `results/revision2_stacks_sim_selection.csv`. The monthly version is applied and reported as well.

**Limits, stated with the result.**

* The zero bias follows from the simulation's design, in which the fall at sample end differs only between
  sample-end years. Real falls may also differ within them.
* The estimator is imprecise. In the simulations it found a 16 bps fall about 20% of the time.
* The check that flips signs rejected a true zero 7.5% of the time, so it is slightly too lenient.
* The choice between yearly and monthly cells was not in Amendment 1. It was made on the simulations.

**Already seen.** The core estimates, the supporting evidence, the calendar-time and date-shift results, and
the stacks. The 24-month publication stack gives +11.8 bps (95% interval -20.8 to 44.5) and the sample-end
stack -16.3 (-37.1 to 4.5). This estimator does not enter the decision rule.
