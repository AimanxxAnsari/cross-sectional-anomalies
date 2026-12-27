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

## Wave 2

Wave 2 starts only after the lead has accepted wave 1. Its specification is added here before
it starts.
