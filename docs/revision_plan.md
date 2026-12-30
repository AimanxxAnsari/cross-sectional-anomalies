# Revision round 1: plan (post-registration)

Written 2026-12-27 on branch `revision-1`, from `main` at `c50d1ad`. Everything in this round
is **post-registration**. None of it changes a registered result: v1 (tag `v1.0.0`) and v2
(tag `v2-prereg`) stay as they are. The round builds the evidence pack for a white paper. It
does not write the paper.

## Ground rules

* **Frozen.** These are never edited: existing `results/*.csv`, `PREREGISTRATION_v2.md`,
  `PREREGISTRATION.md` (apart from its status header), `logs/`, `src/csa/v2/`, and the
  behaviour of existing `csa.stats` functions.
* **New code** goes in `src/csa/revision/` and `scripts/revision_*.py`. New results go in
  `results/revision_*.csv`.
* **Data.**
  * No return after 2023-12 is read. All OSAP returns come through
    `csa.data.load_returns`, which cuts 2024 onward on read.
  * The 2024-2025 holdout and the JKP file are not reopened.
* **Report everything.** Every specification that is run is reported, including bad ones.
  Every number in prose traces to a `results/revision_*.csv` file.
* **Reference numbers were already seen.** The W1 to W3 reference numbers below came from an
  external review of this repo. They were seen before this plan was written, so these checks
  are not blind. Each one is reproduced from code or reported as not reproducing, with the
  reason. Nothing is tuned to match.
* **Units.** Numbers are in bps a month unless stated. Tests are one-sided (`greater`, or
  `less` for decay), Newey-West with the registered lag rule `floor(4 (T/100)^(2/9))` and a
  Student t reference, as in `csa.registered.REGISTERED`, unless a spec says otherwise.

## Shared module (wave 0, lead)

`csa.revision` provides the following. Every worker uses these instead of writing their own.

* `panel`: the v1 test family (`results/family.csv`, `included_h2`), the long return panel
  (anomaly, date, month, ret in decimals) from the locked loader, the sample-end and
  publication windows, and labels (in-sample, post-sample, post-publication).
* `inference`: a per-anomaly one-sided Newey-West mean test (wrapping `newey_west_mean`), and
  family tables with BY, BH and Holm (wrapping `adjust_pvalues`).
* `factors`: Fama-French five factors plus momentum, monthly, as decimals. Downloaded by
  `scripts/revision_download_french.py`, checksummed in `data/manifest_french.json`, never
  committed. Also CAPM and six-factor alphas (wrapping `factor_alpha`).

Its acceptance check: rerunning the registered H2 test through `csa.revision` gives 11 BY
survivors, the same as `results/h2_gross.csv`.

## Wave 1

### W1 Decay: publication or era?

The family is the registered H1 sample (the same anomalies and windows as
`results/h1_decay_per_anomaly.csv`). The dependent variable is the monthly long-short return.
Every model is reported with its coefficient on post-publication, se, t, p and n.

1. **Registered.** Post-sample and post-publication dummies with anomaly intercepts, clustered
   by month (`csa.pipeline.decay_test`).
2. **Clustering.** As 1, clustered by month, and clustered two ways (month and anomaly).
3. **Fixed effects.** Anomaly, month, and both, each with month and two-way clustering.
4. **Calendar break.** Model 1 plus a dummy for month > December of year Y, one model for each
   Y = 1995 to 2010 (16 models). All 16 are reported.
5. **Linear trend.** Model 1 plus a linear calendar-time trend.
6. **Means by window and era.** Pooled mean return by window (in-sample, post-sample,
   post-publication), crossed with era (before 1995, 1995 to 2004, 2005 to 2014, 2015 to 2023).
7. **Same-month comparison.** Each month, the mean return of anomalies already published
   minus those not yet published (and past their sample end), with a Newey-West t on the
   monthly difference series.
8. **Permutation.** Publication years are shuffled across anomalies 1,000 times (seed
   20261227). Each permutation keeps each anomaly's sample-end order by redrawing only from
   publication years at or after that anomaly's sample end, and reruns model 1. The result is
   the share of permuted coefficients at or below the actual one.
9. **Stacked design.** Each anomaly's 5 years before and 5 years after publication, matched to
   not-yet-published anomalies in the same calendar months, with cohort-by-month fixed effects.

Reference (seen): registered -24.3 (t -4.76); both fixed effects -23.1 (t -2.95); break
after 2003 +0.4; after 2001 -15.0; after 2005 -4.1.

### W2 Survivors

The family is the 208 v1 gross families (`included_h2`). The windows are post-publication up
to 2023-12.

1. **Return measures.** Gross test on raw returns, CAPM alpha and six-factor alpha (FF5 plus
   momentum). BY at 5% within each measure.
2. **Samples.** Raw, CAPM and six-factor, restricted to months from 2006-01 and from 2014-01.
3. **Publication date shifted by +1, +2 and +3 years.** Raw.
4. **Net.** The 22 primary net signals (`results/h3_net_primary.csv` family and costs), net of
   the v1 cost rule, on raw, CAPM and six-factor returns.
5. **ShortInterest.**
   * Signal lags of 0, 2, 4, 8, 12 and 18 months, if the stock-level signal allows a rebuild;
     if not, this is reported as not done.
   * Sub-periods (each half of the post-publication window).
   * A borrow-fee grid of 0% to 10% a year in 0.5% steps, charged on the short leg every
     month (fee / 12). This is an assumption, not data. The test is net raw and net CAPM.
     The result is the smallest fee at which BY (raw, in the 22 net family) or a single test
     (CAPM) stops rejecting.

Reference (seen): BY survivors 11 raw, 40 CAPM, 33 six-factor; 4 from 2006; 1 from 2014.
ShortInterest raw fails BY at a fee of about 0.08% a year; net CAPM alpha 107 (t 4.64),
passes at 3%, fails at 4%.

### W3 Costs and power

1. **H4 with a control.** The registered H4 regression, plus the in-sample mean as a control.
   Also run on validated signals only.
2. **Cost status of the 11 gross survivors.** Validated, unvalidated, or no cost.
3. **Signal check.** For the rebuilt signals, the leg's average signal versus the published
   `signallag` sign and direction, counting matches out of 22.
4. **Holdout power.** The power of the registered H5 test (24 months, block bootstrap, block
   3) for ShortInterest's v1 net mean and volatility, by simulation (seed 20261227, 2,000
   paths).
5. **Part 1 (momentum repo).**
   * A 95% interval for the momentum quintile spread.
   * The smallest detectable annual outperformance at 80% power.
   * The US momentum factor (French UMD) over 2003 to 2023 as context.

   These read only Part 1's existing results and the French file, never Bloomberg data in
   bulk.

Reference (seen): H4 slope from -0.331 to -0.150 (t -0.94); 4 validated, 1 unvalidated, 6 no
cost; 20 of 22 match; power about 19%; interval about -10% to +7% a year; detectable about
7.6% a year.

### W4 Tiny stocks (files fixed before download)

**Files.** All from the pinned OSAP release, Hugging Face commit
`dd1054254c4501776432caa6d7ce5ecd9586f6a9`, folder `Portfolios/Full Sets Alt/`, with the
sha256 below taken from the Hugging Face LFS metadata before download. Each file is checked
against its sha256 on download and added to `data/manifest.json` by the lead.

| File | Role | sha256 |
|---|---|---|
| `PredictorAltPorts_DecilesVW.parquet` | primary: value-weighted deciles | `95409cb1014d6b20d5ddf0468e98baeb8fec68ef514bef0e777565eb884679a8` |
| `PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet` | primary: size above the NYSE 20th percentile | `fcd2ae4053d7262868f5531be051ab6039161f7422091651116cf4a6990f3734` |
| `PredictorAltPorts_LiqScreen_Price_gt_5.parquet` | secondary: price above $5 | `3fc4d8a4a56cc507859b31da76c39ff2e8cf94d42b5ddada88b158e9b4272a05` |
| `PredictorAltPorts_LiqScreen_NYSEonly.parquet` | secondary: NYSE stocks only | `dcacda8ab441054295fcf2145ac99d64f60fe3ec8aa85d998d9b3fc03bf0580a` |
| `PredictorAltPorts_LiqScreen_VWforce.parquet` | secondary: forced value weighting | `e64df0fc189f1a4f4ce3ba39fdbba2ee83dfce871c6bf60f5660cbc9222158db` |

* **Reading.** The long-short series (`port` "LS") is read with the locked loader, so 2024
  onward is cut on read. If a file has no "LS" rows or a different layout, the worker stops
  and reports it. Nothing is guessed.
* **Family.** The 208 v1 gross families. A signal missing from a file is listed as missing and
  left out of that file's family. BY is applied within each file over the signals it has.
* **Decision rule.** One of the 11 registered BY survivors "survives" in a file if its one-sided
  Newey-West test rejects under BY at 5% within that file's family. The result is reported per
  file and per signal, with the count of the 11 that survive in each primary file.
* **W1 models repeated.** Model 1 (registered), model 3 with both fixed effects, and the
  2001, 2003 and 2005 breaks, on the primary files only.

### W5 Literature

Read, summarise and place:

* Muravyev, Pearson and Pollet (2025, Journal of Finance, doi 10.1111/jofi.13501)
* Meng and Chen (2026, arXiv 2605.23905)
* Jacobs and Muller (2020, Journal of Financial Economics)
* Chen, Lopez-Lira and Zimmermann (arXiv 2212.10317)
* Hartzmark and Solomon (2013, Journal of Financial Economics)

Then search for existing "multiverse" or specification-curve studies of anomalies, and say
plainly if this repo's angle is already taken. Write `paper/references.bib` with entries checked
against the publisher or arXiv page only. Unchecked entries are left out and listed.

## Corrections to this plan found while running wave 1

* **W1 model 1.** The registered regression has a common intercept, not anomaly intercepts as
  written above. W1 followed the registered code so that model 1 reproduces
  `results/h1_decay_pooled.csv` exactly; anomaly fixed effects are model 3a.
* **W1 model 9.** The plan did not say which anomalies are controls in the stacked design. W1
  ran and reported both: controls past their sample end but not yet published, and any
  not-yet-published anomaly.
* **W2 file name.** The module is `src/csa/revision/survivor_specs.py`, because a module called
  `survivors.py` would hide the `survivors` function that `csa.revision` exports.
* **W2 ShortInterest signal lags** were not done. A lagged long-short return needs stock-level
  returns, which this repo does not have.

## Amendment 1 (2026-12-27): additions fixed before they are run

The plan above was written from a shortened version of the owner's brief. The full brief asks for
more. This amendment lists the additions and the specification curve. It was committed and pushed
before any of them was run. Wave 1 results above were already known when it was written.

### What was already seen

* **Seen in the external review before any run here:** R1 (decay), R2 (risk adjustment), R3
  (ShortInterest), R4 (recent samples), R5 (costs) and parts of R6 (power). These are checks of
  known numbers, not blind tests.
* **Not seen in the review:** R7, the value-weighted and liquidity-screened portfolios. Its files,
  family and decision rule were fixed above before download. Its main results have been seen since.
* **R8** combines choices whose separate results are now mostly known. Its grid is fixed here
  before it is run, but it was designed with that knowledge.

### R1 additions (W1)

1. **Break years with anomaly fixed effects.** Anomaly fixed effects plus a dummy for months after
   December of Y, for every Y from 1995 to 2010 (16 more models, clustered by month).
2. **Same month, relative to own in-sample mean.** Each return has its anomaly's own in-sample mean
   subtracted. Each month, the published average minus the not-yet-published average, with a
   Newey-West t, for both control groups of item 7 and by era. In-sample controls average near zero
   by construction, so the group past its sample end is the more informative one.
3. **Permutation of date pairs.** The (sample end, publication year) pairs are shuffled together
   across anomalies, 1,000 times, seed 20261227. Each draw refits the model with anomaly and month
   fixed effects. Result: the share of draws at or below the actual coefficient, and the +1
   corrected p-value. The earlier permutation (item 8) shuffled publication years only, in the
   pooled model. Both are reported, because they test different things.
4. **Means split at the end of 2003,** by window. 2003 is the review's year, not one chosen here;
   the full break-year curve is the main evidence.

Reference (seen): two-way clustering t -4.21; anomaly fixed effects -26.4 (t -4.70); in-sample mean
59.8 to 2003 and 32.6 after; post-publication 64.0 and 29.6; 0 of 300 permutations as negative.

### R3 additions (W2)

The "signal lags" in W2 item 5 were a misreading: the review meant **Newey-West lags**.

1. ShortInterest net raw return with 0, 2, 4, 8, 12 and 18 Newey-West lags applied to all 22 primary
   signals, with BY over the 22. The registered lag rule is shown beside them.
2. ShortInterest net raw and net CAPM without its six highest-return months. This is a sensitivity
   check that is biased against the signal by design. The same with the six lowest months removed is
   reported beside it.
3. Break-even borrow fee: 12 times the net mean, and 12 times the net CAPM alpha.
4. The CAPM borrow-fee result is stated for the 22-signal BY family first, and as a single test second.

Reference (seen): BY p 0.396, 0.117, 0.045, 0.026, 0.025, 0.012; break-even 7.9% and 12.9% a year.

### R5 and R6 additions (W3)

1. **Membership agreement.** For each of the 22 validated signals and each leg, the share of months
   in which the rebuilt leg's average signal is within 5% of the published `signallag`. A signal
   agrees if this holds in at least 96% of months for both legs, with a one-month signal lag. Months
   that cannot be compared are counted and explained, in particular for AnalystRevision and
   ForecastDispersion.
2. **Months needed** for 80% power for the holdout test at the in-sample effect, by normal
   approximation, and simulated power with the registered bootstrap at that length.
3. **Part 1, detectable outperformance over the index.** The standard error of the baseline
   strategy's active return over the S&P 500 proxy, 2010 to 2023, and the smallest annual
   outperformance found with 80% power by a one-sided 5% test. This replaces the quintile-spread
   figure as the answer to that question; the spread figure stays, with its own label.
4. **US momentum factor, 2003 to 2023.** The mean is computed from this repo's pinned French file and
   from Part 1's pinned factor file, to see if the data vintage explains the mismatch.

Reference (seen): 20 of 22 agree; about 241 months; about 7.6% a year; momentum 0.13% a year (t 0.04).

### R7 additions (W4)

The signals that survive in each file but are not among the registered 11, by name, and the
anomaly-fixed-effects model on both primary files. All 16 break years, pooled, on both primary files.

### Literature additions (W5)

Full texts are read where a legal free copy exists, and each quoted number gets a page or table
reference. The mapping of DivYieldST to its source paper is checked in the OSAP documentation.

### R8 specification curve (wave 2)

Gross post-publication returns of the 208-anomaly family, one-sided tests, 5% level. The grid is the
full product of:

| Choice | Values | Registered |
|---|---|---|
| Return measure | raw, CAPM alpha, six-factor alpha | raw |
| Weighting and universe | original, value-weighted deciles, size above NYSE 20th percentile, price above $5, NYSE only, forced value weighting | original |
| Window start | publication year +0, +1, +2, +3 | +0 |
| Sample period | all months, from 2006-01, from 2014-01 | all months |
| Newey-West lags | 0, registered rule, 12 | registered rule |
| Correction | BY, BH, Holm | BY |

That is 3 x 6 x 4 x 3 x 3 x 3 = 1,944 combinations. All are reported. The minimum of 60 months applies
to each. The correction runs over the signals tested in that combination, and the number tested is
reported because the value-weighted decile file lacks 31 signals. Reported: survivors per
combination, how many of the registered 11 are among them, each anomaly's survival share over the
combinations in which it was tested, and the median and range of the count for each value of each
choice. The combinations overlap heavily, so the curve describes sensitivity. It is not a joint test
and the shares are not probabilities. Net returns are outside the grid, because only 22 signals have
validated costs. The registered combination must return exactly the registered 11.

## How the reference numbers came out

* **Reproduced:** all of R1; the raw and CAPM survivor counts, recent samples and shifted dates in
  R2 and R4; the Newey-West lag p-values and break-even fees in R3; the H4 control; 242 months for
  80% power.
* **Six-factor survivors:** 34 here, 33 in the review. Cause not found. The next four signals have an
  adjusted p of 0.050003, and the count moves from 27 to 40 across lag rules and reference
  distributions.
* **Membership:** 21 of 22 agree here, 20 in the review. AnalystRevision fails on one leg.
  ForecastDispersion agrees wherever it can be compared, but 518 of its 575 published short-leg
  averages are infinite in the source file.
* **Detectable outperformance:** 7.6% a year in the review matches a two-sided 5% test. The one-sided
  test used elsewhere in this repo gives 6.7%. Both are reported.
* **US momentum:** 0.13% a year in the review matches Part 1's daily factor file compounded to months.
  The monthly file gives -0.28% a year. Both are close to zero.
* **ShortInterest CAPM fee:** failure at 4% a year is the 22-signal BY family result. As a single test
  it fails at 8.5%.

## Reading the two permutation tests

Shuffling pairs of dates with both fixed effects gives 0 of 1,000 draws as negative as the actual
estimate. Shuffling only publication years, with the same fixed effects, gives 23.1%. So each
anomaly's own dates matter, but the publication year adds little beyond the end of the original
sample. The two results must be quoted together.

## Wave 2 files

| Worker | Output |
|---|---|
| W1 | R8: `results/revision_spec_curve*.csv` |
| W2 | Part 2 claims: README, findings, international findings, literature, claims table, status |
| W3 | Part 1 claims: README, docs, research note |
| W4 | `paper/pack/figures/`, `paper/pack/tables/` and two README charts |
| W5 | `paper/pack/*.md` |

## Wave 2

Wave 2 starts only after the lead has accepted wave 1, including amendment 1. It runs R8 as fixed
above, corrects the claims in both repos, and builds the figures, tables and text in `paper/pack/`.
Wave 3 builds `numbers.json` and has the pack checked by two AI review agents.
