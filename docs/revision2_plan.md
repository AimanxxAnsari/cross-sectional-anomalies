# Revision round 2: plan (post-registration)

Status: approved by the owner on 2026-12-30 (Gate 1). Written 2026-12-30 on branch
`revision-2`, from `main` at `9ad8ac3`. No round 2 analysis had been run on returns when this was
written.

Everything in this round is **post-registration and not blind**. It changes no registered result.
The question moves from "how many anomalies survive?" to "when does the decay start: at the end of
the original sample, or at publication?"

Sections 1 and 2 are the owner's design, copied as given. IDs such as [D2] refer to the owner's
review list. Section 3 adds the details that design left open. Where section 3 is more specific, it
applies.

## 0. What was already seen

| Evidence already seen | Post-sample b1 | Post-publication b2 | b2 - b1 |
|---|---|---|---|
| Registered pooled model | -14.8 | -24.3 | -9.6 |
| Anomaly fixed effects | -14.2 | -26.4 | -12.2 |
| Month fixed effects | -21.9 | -19.8 | +2.0 |
| Anomaly and month fixed effects | -21.2 | -23.1 | -1.9 |

Units: bps a month. Source: `results/revision_decay_models.csv`; the last column is simple subtraction.
No standard error for b2 - b1 exists yet. The stacked design gives -12.3 (t -1.74) around publication
against controls past their sample end, which leans towards a publication effect. All of these
numbers also use an in-sample window that is wrong for this question (task A1).

### Other evidence seen before this plan

* **Stacked design.** The t of -1.74 above is clustered by month. Clustered by month and anomaly it is
  -1.50 (standard error 8.17). With any unpublished signal as a control the estimate is -6.8 (t -0.93
  by month, -0.81 two-way). `results/revision_decay_stacked.csv`.
* **The primary model on the old window.** b1 is -21.2 with a two-way t of -3.32, so outcome A or C is
  likely to turn on how precise b2 - b1 is. `results/revision_decay_models.csv`, model 3c2.
* **Same month, published minus unpublished.** The figures in A5 (+0.3 overall, -23.3 in 1995 to 2004)
  use all unpublished signals as controls, including those still in sample. With controls past their
  sample end they are +10.7 (t 1.06) and -8.7 (t -0.84). `results/revision_decay_same_month.csv`.
* **Breaks after 2002 to 2005 in other portfolios.** The range in A5 (-7.5 to -15.6) is for
  value-weighted deciles. Above the NYSE 20th size percentile it is +1.5 to -7.5.
  `results/revision_tiny_decay.csv`.
* **Shuffles.** Shuffling pairs of dates gave 0 of 1,000 draws as negative as the estimate. Shuffling
  publication years only gave 23.1%. `results/revision_decay_permutation_pairs.csv`.
* **Published work.** McLean and Pontiff (2016), Table I, report mean returns of 0.582, 0.402 and
  0.264% a month in sample, out of sample and after publication. Meng and Chen (2026), Table 1,
  report post-sample -0.16 and post-publication -0.28% a month on nearly the same data.
* **Dates.** The feasibility counts in section 3.4 were made from `results/family.csv`, which holds
  dates and no returns.

## 1. Question, estimands and decision rule

Four windows per anomaly:

| Window | Months |
|---|---|
| pre-start | before January of `sample_start_year` |
| in-sample | January of `sample_start_year` to December of `sample_end_year` |
| post-sample | the next January to December of the publication year |
| post-publication | the January after that, to December 2023 |

Two estimands:

* **Sample-end effect** = b1 (post-sample minus in-sample).
* **Publication effect** = b2 - b1 (post-publication minus post-sample).

**Primary model.** Monthly returns on the post-sample and post-publication indicators, with anomaly and
month fixed effects, pre-start months dropped, standard errors clustered by month and anomaly. Tests
of both estimands are two-sided at 5%. All other models are robustness checks.

**Benchmark for "large".** McLean and Pontiff (2016) report returns 26% lower out of sample and 58%
lower after publication, a gap of 32 points. Benchmark = 0.32 x the re-estimated in-sample mean.

**Decision rule, fixed now.** "Interval" means the 95% interval for b2 - b1.

| Outcome | Condition | What the paper may say |
|---|---|---|
| A | b1 is significantly negative; the interval includes zero and excludes a fall as large as the benchmark | The decay begins before publication. A publication effect of the size in the literature is ruled out here |
| B | b2 - b1 is significantly negative | There is a further fall after publication, on top of any fall at sample end |
| C | Anything else, including an interval that contains both zero and the benchmark | The data cannot separate the two. The paper reports how wide the uncertainty is |

If the primary model and the stacked design (A4) land on different outcomes, the paper says so in the
abstract and uses the weaker claim.

## 2. Analysis tasks

### Block A: the new core

**A1. Fix the in-sample window. [D2]**
* Now, "in-sample" starts at the first available month. Measured against `sample_start_year`, at least
  36,782 of 110,474 in-sample months (33%) come before the original samples, across 165 of 208 signals.
* `label_windows` in `src/csa/stats/decay.py` is frozen. Put a wrapper that adds a
  `pre_start` flag in a new file, `src/csa/revision/windows2.py`. `results/family.csv` already has `sample_start_year`.
* Run each decay model three ways: registered window, pre-start dropped (main), and pre-start kept with
  its own indicator.
* List any signal left with under 12 in-sample months. Do not drop it silently.
* Re-run H1 and H4 on the corrected window. For H4, both the in-sample mean and the in-sample spread change.
* Accept when: the registered-window run reproduces -24.3307 and 110,474 exactly, and the exact
  pre-start count is written to file.

**A2. Estimate both effects everywhere. [D1, D20]**
* For every model in `run_models` (`src/csa/revision/decay_models.py`, reused, not edited), report b1, b2 and b2 - b1 with
  standard error, t, two-sided p and 95% interval, using the full covariance matrix. `Fit` stores only
  standard errors today, so the new module
  `src/csa/revision/contrast.py` needs its own fit that keeps the covariance.
* Report month clustering and two-way clustering side by side, for the stacked design too.
* Add a bootstrap that resamples blocks of 12 months, since month clustering ignores serial correlation.
* Add a version that weights each anomaly equally. The current pooling favours long histories.
* Accept when: a test on synthetic data with known b1 and b2 recovers both, and the contrast equals the
  one from a re-parameterised regression.

**A3. Event-time path.**
* Plot returns by year relative to sample end (-5 to +10), and separately relative to publication.
* With anomaly and month fixed effects and no never-treated group, a full event-time path is only
  identified up to a linear trend. Bin the end points, state the reference periods, and say this in the
  caption.

**A4. Two clean stacked designs.**
* The current `build_stack` uses 60 months before publication, which can mix in-sample and post-sample
  months. Build two:
  * Sample-end stack: before = in-sample only; controls = signals still in sample.
  * Publication stack: before = post-sample only; controls = signals past sample end and unpublished.
* Controls must keep their status through the comparison window. Report how many cohorts and signals
  are lost to this.
* Run windows of 24, 36 and 60 months. The gap between sample end and publication has a median of 4
  years and ranges from 2 to 11, so 60 months will be thin.
* Add one estimator that is robust to staggered timing with varying effects. Verify the method and its
  citation before using it.

**A5. Calendar time. [D7, D8, D9]**
* Month fixed effects absorb every possible break date, so the paper must not present a break dummy as
  the stricter control. Re-run the break-year curve for b1 and b2 - b1 and explain why it differs from
  the month-effects model.
* Repeat in value-weighted deciles and above the NYSE 20th size percentile. With breaks after 2002 to
  2005, the value-weighted b2 is -7.5 to -15.6, not near zero.
* Report the same-month comparisons by era, including +0.3 (t 0.03) overall and -23.3 (t -2.38) in
  1995 to 2004.

**A6. Repair the shuffle test. [C3]**
* In 996 of 1,000 paired draws, some signal had no in-sample window. Build a constrained shuffle that
  leaves each signal at least 12 in-sample and 12 post-publication months. Plain rejection will almost
  never succeed, so use random valid swaps and check that they mix.
* Run it for b1 and for b2 - b1. Keep the old results and label them.

**A7. Imprecise dates.**
* Move publication one year earlier (a stand-in for working-paper circulation) and one and two years
  later. Move sample end one year each way. Skip and count any case with no valid window.
* Working-paper dates are [MISSING] from the data. Do not fill them in. State it as a limitation.

**A8. Dependence between signals. [D14]**
* The 208 signals come from about 139 papers (author and year strings in `SignalDoc.csv`; confirm the
  count). Re-run A2 clustered by paper and month, and with one randomly drawn signal per paper, 1,000 draws.
* Re-run on the 162 "clear" predictors, leaving out the 46 "likely" ones.

**A9. Power.**
* Simulate the smallest b2 - b1 detectable with 80% power, keeping the real windows and correlation.
* Put it beside the benchmark in the main text. If it exceeds the benchmark, outcome C is likely and the
  owner should know before the paper is written.

**A10. Why would returns fall at sample end? (exploratory)**
* Relate each signal's fall at sample end to its in-sample t-statistic. A steeper fall for weaker
  t-statistics would fit selection, but would not prove it.

### Block B: the survivor count, now supporting evidence

**B1. Gross and net. [D3, D10, C1, C5]** `PREREGISTRATION.md` section 6 defines "survives" on net returns.
Write "gross survivors" for the 11 of 208 and give the registered net result, 1 of 22, beside it. Add net
mean, turnover and cost to the survivor table. SmileSlope is -51, AnalystRevision -153 and dCPVolSpread
-161 bps net. Add a full table for all 22 signals.

**B2. Short interest. [D11, C7]** Report p at lags 0, 2, 4, 8, 12 and 18 (0.396, 0.117, 0.045, 0.026,
0.025, 0.012), and without the six best months (p 0.75).

**B3. Specification grid. [D12, D13]** Report by return measure and correction, not one pooled median.
Medians are 2 raw, 13 CAPM and 10 six-factor. Only 9 of 216 raw-return BY specifications reach 11 or more.
Of the 142 with zero survivors, 131 start in 2006 or 2014. Say that alpha tests ask about incremental
return, and that the six factors overlap with signals in the family.

**B4. Weighting. [C4]** Either test the difference in means between the original and alternative
portfolios, or replace "depend on small stocks" with "are not detected".

**B5. Smaller fixes. [D17, D18, D19, D23]**
* Romano-Wolf: say 7 to 8. EarningsSurprise passes in 6 of 10 seeds.
* Flag dCPVolSpread (97 months) as a short window, as the registration promised.
* Report the registered deflated Sharpe ratio for the best anomaly (SmileSlope, 0.970).
* Label all registered p-values as one-sided. H4 is 0.097 two-sided.
* Pick one convention for detectable effects (6.7% one-sided, 7.6% two-sided) if the case study is kept.

**B6. Costs wording. [C6]** The check validates leg sizes, not turnover. Say so, and report the membership
check (21 of 22 agree; AnalystRevision fails).

## 3. Details fixed here, before anything is run

### 3.1 Primary model and decision rule

* **Family.** The 208 signals of the registered H1 sample, in every version of the window. After
  pre-start months are dropped, no signal falls below 12 in-sample months (the lowest is 49, from
  dates alone). The worker confirms this on the real months.
* **Primary standard errors.** Two-way clustered by month and anomaly, CR1 as in statsmodels. Tests
  and intervals both use Student t with (smaller cluster count - 1) degrees of freedom, so a test and
  its interval cannot disagree.
* **In-sample mean for the benchmark.** The intercept of the pooled model without fixed effects, on
  the corrected window. The fixed-effects model has no intercept. The benchmark is treated as a fixed
  number. A version that lets the in-sample mean vary, by the bootstrap of 3.3, is reported beside it.
* **What the primary model assumes.** The last sample ends in 2014 and the last publication is in 2016.
  From 2017 every signal is published, so later months compare no published signal with an unpublished
  one. They enter through the signal effects, and b2 relies on decay not varying by signal or by time
  since publication. The estimates are read as averages under that assumption. A run that stops at
  2016-12 is always reported beside the primary model.
* **What cannot change the outcome.** Only the primary model and the 24-month stacks enter the rule.
  The bootstrap, equal weighting, the 2016-12 run, A3 and A5 to A10 cannot change it. Any that disagree
  are reported beside it.
* **Wording.** Outcome A is a statement about timing. It does not say why returns fall at sample end.
  Selection in the original papers, calendar era and early trading could all produce it.

**Changes to the rule in section 1, decided by the owner at Gate 1.** Where these differ from
section 1, these apply.

1. **Benchmark.** Outcome A must exclude a fall of 0.237 x the in-sample mean, not 0.32. It comes from the
   raw means in McLean and Pontiff's Table I: (0.402 - 0.264) / 0.582 = 23.7%. On the registered
   in-sample mean of 58.9 bps the two are about 14.0 and 18.9 bps. If only the larger fall is excluded,
   the outcome is C and the paper says so. Both are always reported.
2. **When the stack and the primary model differ.** The publication stack counts as informative if 2.80
   times its two-way standard error is below the 0.237 benchmark. If it is informative, any disagreement
   gives C. If it is not, the primary model stands, unless the two contradict each other (A against B,
   or D against A or B), which gives C. The abstract states the stack's outcome and precision either way.
3. **Outcome D.** If b2 - b1 is significantly positive, the outcome is D: "returns are higher after
   publication than between sample end and publication". It is no longer part of C.
4. **Stack window.** 24 months each side counts for the rule. 36 and 60 are run and reported.

### 3.2 A1: windows and counts

* `windows2.py` adds `pre_start`, `in_sample`, `post_sample` and `post_publication` flags. The four are
  exclusive and cover every row. "Pre-start kept" adds a pre-start dummy, so b1 and b2 are still
  measured against the corrected in-sample window.
* H1 and H4 are re-run with their registered settings and one-sided tests. Two-sided p-values are
  shown beside them.

### 3.3 A2: estimates, bootstrap and weighting

* **Contrast.** Var(b2 - b1) = Var(b1) + Var(b2) - 2 Cov(b1, b2), from the full clustered covariance.
* **Bootstrap.** Circular blocks of 12 calendar months, resampling whole months across all signals.
  2,000 draws, seed 20261230. A month drawn twice counts with weight two and keeps one
  month effect. Every fixed effect is re-estimated in each draw. Reported: the bootstrap standard error and the 2.5 to 97.5 percentile interval. Draws that cannot be estimated are counted.
  Run for the primary model, the pooled model and the anomaly-effects model.
* **Equal weight per anomaly.** Weighted least squares with weight 1 / (number of kept months), applied
  to the fixed effects as well.
* **Early view of power.** With A2, report 2.80 times the standard error of b2 - b1, the usual
  approximation for a two-sided 5% test with 80% power, beside the benchmark. A9 replaces it.

### 3.4 A4: stacks

Feasibility, from dates only. "Controls" keep their status through the whole window, before and after.

| Months each side | Publication stack: cohorts of 35 | Treated signals | Median controls per cohort | Sample-end stack: cohorts of 34 | Treated signals |
|---|---|---|---|---|---|
| 24 | 29 | 193 | 11 | 33 | 205 |
| 36 | 19 | 142 | 5 | 32 | 201 |
| 60 | 4 | 16 | 1 | 30 | 189 |

* **24 months is the headline stack,** because it is the only one with wide coverage. It was chosen
  from these counts. 36 and 60 are reported in full and labelled thin.
* **Sample-end stack:** the "after" months stop at the treated signal's publication month, so a
  publication effect cannot enter. Controls are past their own sample start.
* **Publication stack:** treated signals need the full number of post-sample months before
  publication. A version that allows shorter ones is reported beside it.
* **Fixed effects:** cohort by month, and cohort by signal.
* **For the decision rule,** the stack's b1 comes from the sample-end stack and its b2 - b1 from the
  publication stack, both at 24 months with two-way clustering and the same benchmark.
* A stack measures the first 24 months after an event. The primary model averages over all later
  months. They can differ because the effect grows with time, and the paper must say so.
* **Staggered-timing estimator.** Chosen after the citation is verified, on synthetic data and design
  counts only. The choice is added to this file as an amendment and committed before it runs on
  returns.

### 3.5 A3 and A5 to A10

* **A3.** Years at or beyond the end points are binned. The two reference years are the last year
  before the event and the earliest binned year. The path is descriptive and decides nothing.
* **A5.** Break years 1995 to 2010, all reported, for b1 and b2 - b1. Same-month comparisons are shown
  for both control groups, always together.
* **A6.** Two shuffles, both always reported, with two-sided p-values. Neither enters the decision rule.
  * *Main for b2 - b1:* the publication lag (publication year minus sample-end year) is swapped between
    signals. Starts and sample ends stay fixed, so the panel does not change and the real gaps of 2 to
    11 years are kept.
  * *Main for b1:* the start, sample-end and publication dates move together as one set. This changes
    which months are dropped, so the fixed-panel shortcut in `FastTwoWay` cannot be reused as it is.
  * A swap is accepted only if both signals keep at least 12 in-sample and 12 post-publication months.
    A rejected swap counts as a step that stays where it is, or the draws would not be uniform.
  * 1,000 kept draws from each of 4 chains with different seeds. The acceptance rate, autocorrelation
    and agreement between chains are reported. If the chains do not agree, the test is reported as failed.
* **A7.** One date moves at a time. A shift that puts publication before the sample end is skipped for
  that signal and counted.
* **A8.** Clustered by paper and month. The one-signal-per-paper version reports the median and the 2.5
  to 97.5 percentile range over 1,000 draws, seed 20261230. That range shows sensitivity to the draw.
  It is not a confidence interval.
* **A9.** Residuals from the primary model are resampled in 12-month blocks of whole months, a known
  b2 - b1 is added, and the primary test is run. Effects from 0 to 40 bps in steps of 5, 1,000 draws
  each, seed 20261230. The size of the test at zero effect is reported too. A second version
  lets the effect differ by signal, with a spread estimated from the per-signal contrasts net of their
  sampling error, because whole-month resampling alone may make detectable effects look too small.
* **A10.** Exploratory. The in-sample mean enters both the fall and the t-statistic, so noise alone
  gives a negative link. The worker simulates that link under no true relation and shows it beside the
  estimate.

### 3.6 Block B

* B4 tests the difference in means between original and alternative portfolios for the 11 gross
  survivors, on common months, with Newey-West errors and a BY correction over the 11.
* Every reference number in Block B is reproduced from a results file or reported as not reproducing.

### 3.7 Files, order and stops

* New code: `src/csa/revision/` and `scripts/revision2_*.py`. New results: `results/revision2_*.csv`.
  Existing results, both pre-registrations, `logs/`, `src/csa/v2/` and existing `csa.stats` behaviour
  are frozen. Returns are read only through `csa.data.load_returns`, which stops at 2023-12. The
  holdout stays shut.
* **Wave 1:** A1 and A2, Block B, and a literature search for papers that already separate sample end
  from publication. Then stop and report.
* **Wave 2:** A3 to A10. Then stop and name the outcome (Gate 2). No results prose is written before
  that.
* If a paper already settles the question, or a result goes against the framing, the work stops and it
  is reported. The design is not adjusted to fit.
* Any later change to this plan is added below as a dated amendment, with what had been seen by then.

## Amendments

None yet.
