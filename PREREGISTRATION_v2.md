# Pre-registration v2: forward test, international check and empirical Bayes

**Status: draft for the owner's approval. Design decisions made by the owner on 2026-12-26. Not yet the registered version.** This document
counts from the public commit that adds its final version. No 2026 return and no international
return had been read when it was written. v1 ([PREREGISTRATION.md](PREREGISTRATION.md)) stays
frozen, and so do its results at tag `v1.0.0`. Nothing in v1 is recomputed.

Background and sources for every choice below are in [docs/v2_feasibility.md](docs/v2_feasibility.md).

## 1. Why a v2

v1 found strong in-sample evidence for decay (H1) and for gross survivors (H2). Three results were
weak:

* H3: one net survivor, ShortInterest, which passed Benjamini-Yekutieli only narrowly.
* H4: the cost-decay link sat just under 5% and failed robustness checks.
* H5: a 24-month holdout test of a single signal, which was not significant.

The same data cannot be re-analysed into stronger evidence. v2 collects evidence nobody has seen:

* the months from 2026-01 onward, which no public release contains yet;
* anomaly returns outside the US.

It also fixes an empirical Bayes estimator in advance, so that it can be scored on that new data.

**What v2 cannot do.** H4 is not addressed. The international data has no turnover or cost
information, and the forward test has too few signals for a cross-anomaly regression. v2 says so
plainly and does not claim otherwise.

## 2. Data

* **Forward data.** The next Open Source Asset Pricing (OSAP) releases after 2026.10. Each file is
  pinned by sha256 in `data/manifest.json` on first download, and so is the Hugging Face commit.
  Only months from 2026-01 onward are scored. v1 history stays on the 2026.10 release.
* **International data.** The Jensen, Kelly and Pedersen (JKP) Global Factor Data, monthly factor
  returns in USD, region `world_ex_us`, capped value weighting (`vw_cap`). Two rules apply:
  * **Licence.** The data is licensed CC BY-NC 4.0. This repository is non-commercial research and
    portfolio work. Only summary tables derived from JKP are published, each marked "derived from
    JKP Global Factor Data, CC BY-NC 4.0, Jensen, Kelly and Pedersen (2023)". JKP files are never
    committed, and the code stays MIT.
  * **Pinning.** JKP files carry no version in their URL. The sha256 and download time of each file
    are recorded in `data/manifest_jkp.json` at first download, and that list is committed. If JKP
    later overwrites a file, the exact vintage may not be downloadable again. The report says so.
* **Order of access.** Neither source is downloaded until this document is public. The JKP files
  are downloaded and read once, for section 5, through a loader that writes an access log line
  (`logs/jkp_access.jsonl`) first. Forward months are opened only through the locked loader in
  section 4.3.

## 3. Signals

* **Forward pool, 9 signals.** These are the v1 gross survivors that still have data in 2026:
  * DivYieldST
  * AnnouncementReturn
  * AnalystRevision
  * VolumeTrend
  * ShortInterest
  * STreversal
  * EarningsSurprise
  * ExchSwitch
  * Tax

  SmileSlope and dCPVolSpread end in 2023-01 in the 2026.10 release, so they cannot be scored.
  They are listed as such. If a later release restores them, they are reported separately, never
  added to the pool. The list and the rule are in `results/v2_pool_narrow.csv`.
* **Wide forward pool, 36 signals (secondary).** These are the 40 Benjamini-Hochberg gross
  survivors, all with a positive mean, minus the 4 whose data end in 2023-01 (CPVolSpread,
  dVolCall, dCPVolSpread, SmileSlope). The list is in `results/v2_pool_wide.csv`. The owner first
  chose to make this the main pool. The power simulation then showed it has less power than the
  narrow pool at the same pool Sharpe, because its monthly returns are positively autocorrelated,
  so it became the secondary test (see section 8).
* **Net forward tests.** ShortInterest, the H3 primary survivor, and VolumeTrend, the H3 secondary
  survivor with unvalidated turnover.
* **International, 4 mapped signals.** The mapping is fixed now, from documentation names only:

  | OSAP signal | JKP factor | Note |
  |---|---|---|
  | STreversal | `ret_1_0` | same paper |
  | EarningsSurprise | `niq_su` | same paper |
  | Tax | `pi_nix` | same paper |
  | DivYieldST | `div12m_me` | same paper, different construction, approximate |

  Effect sizes are not comparable across the two datasets, so only sign and significance are
  compared.

## 4. Forward test

### 4.1 Hypotheses

| ID | Role | Hypothesis | Test |
|---|---|---|---|
| F1 | primary | The pooled gross return of the narrow forward pool is positive from 2026-01 on | Equal-weighted portfolio of the 9 signals. One-sided stationary block bootstrap of the mean, as in v1's H5 (mean block length 3, 10,000 replications, seed 20261225), but **studentised with a Newey-West standard error** (`studentise="hac"`), cumulative from 2026-01 |
| F1w | secondary | The same for the wide 36-signal pool | As F1, with its own calibrated cutoffs. Not gated, its own alpha schedule, labelled secondary |
| F2 | secondary, gated | ShortInterest is positive net of costs | One-sided Newey-West t-test of the net mean, Student t reference, v1 cost rule |
| F3 | secondary, gated | VolumeTrend is positive net of costs | As F2. Labelled unvalidated turnover, as in v1 |

F1 uses v1's H5 bootstrap with one change: the t-statistic uses a Newey-West standard error, so
monthly autocorrelation in the pool cannot inflate the false-positive rate (section 8). A month
counts towards F1 only if every pool signal has a return that month (the balanced rule). Missing
months are reported, never filled.

### 4.2 Looks and alpha spending

* There is at most one look per release. A look uses all months from 2026-01 to the last month in
  that release.
* The alpha of a look depends on how many full calendar years of forward data it holds:

  | Look | Years held | Alpha |
  |---|---|---|
  | 1 | 2026 | 0.01 |
  | 2 | 2026 to 2027 | 0.02 |
  | 3 | 2026 to 2028 | 0.02 |

  The total is 0.05. These are the target false-positive rates per look, not the raw p-value
  cutoffs. A small-sample bootstrap does not hit its nominal rate, so each look's p-value cutoff
  (c1, c2, c3) is set by simulation, so that the look rejects a true null at exactly its alpha.
  The calibration uses the pool's v1 noise (section 8), and the cutoffs are committed in
  `results/power_v2_cutoffs.csv`. F1 is rejected if any look gives p below its cutoff.
* If one release holds two new years at once, only the later look happens, and the skipped look's
  alpha is lost. It is not carried forward.
* **Cutoffs.** Look 1 must happen by 2028-06-30, look 2 by 2029-06-30 and look 3 by 2030-06-30. A
  look whose release has not appeared by its cutoff is reported as "not run", and its alpha is lost.
  The cutoff may be extended once, by a logged deviation made before the release appears.
* The study ends after look 3 or the last cutoff, whichever comes first. There is no further look.
* **Gating.** F2 and F3 are tested only at the first look where F1 rejects. They use Holm over the
  two at that look's alpha. If F1 never rejects, F2 and F3 are reported at the last look that ran,
  labelled descriptive, with no test.

### 4.3 Revisions and the order of operations

The forward months are sealed, as the v1 holdout was. When a new release appears:

1. Download it and record its checksums.
2. **Revision check.** Read only the months up to 2025-12 for the signals of both pools. For each signal,
   compute the R-squared of its monthly long-short series against the same months in 2026.10.
   This reads only months v1 already used. It is logged.
3. **Fix the pool.** A signal with R-squared below 0.95 (OSAP's own threshold for a non-trivial
   revision) is labelled "definition changed" and leaves its pool (F1 or F1w) for every later look. It is
   reported separately. A signal whose data now ends before 2026-01 also leaves, and is listed. The
   final pool for the look is committed before step 4.
4. **Open the forward months** through a locked loader. It writes `logs/forward_unlocks.jsonl`
   (time, reason, commit, clean-tree flag, file sha256, months) before returning any 2026-on
   month.
5. Run F1, then F2 and F3 if gated in. Commit the results together with the log.

### 4.4 Costs for F2 and F3

* **Primary cost.** The v1 rule, unchanged. Turnover is rebuilt from the new release's stock-level
  signals with `csa.costs`, and the cost is half the `BidAskSpread` of each traded stock. The
  turnover validation is rerun on the new release. ShortInterest stays in F2 only if it still
  passes. Otherwise F2 is labelled unvalidated, as F3 is.
* **Break-even cost** is reported for both, as in v1.
* **Second scenario, if available.** Andrew Chen's public "low-frequency effective spreads" file
  (linked from his publications page) may be used as a second cost scenario only if two conditions
  hold. First, the lead has inspected its documentation, columns, years and licence, and the
  inspection is committed before the first look. Second, it covers the forward months. If either
  fails, it is not used. It never replaces the primary cost.

## 5. International check (secondary)

| ID | Role | Hypothesis | Test |
|---|---|---|---|
| I1 | secondary | The 4 mapped signals earn positive long-short returns outside the US after their US publication | Per signal, a one-sided Newey-West t-test of the mean `world_ex_us` `vw_cap` return over the post-publication window, with Holm over the 4. Also an equal-weighted pool of the 4, one-sided, with the same bootstrap as F1 |
| I2 | descriptive | US decay after publication is larger than ex-US decay | For the 4 signals, the post-publication change in the US minus the change ex-US. No test |

* **Windows.** These use the US publication year and the original sample end from `SignalDoc.csv`,
  as in v1. Post-publication runs from January after the publication year to the last month in the
  JKP vintage.
* **Separate family.** I1 uses its own 5% level, because it is a separate secondary question. It is
  run once, as soon as this document is public and the data is downloaded. It does not wait for
  the forward data and is not gated by F1.
* **What it cannot show.** Neither net survivor has a JKP counterpart, so I1 says nothing about H3,
  H4 or H5. Ex-US returns are correlated with US returns, so I1 is weaker evidence than its sample
  size suggests.

## 6. Empirical Bayes estimator (registered)

The estimator is fixed now. It is fitted on v1 data only and scored on the forward data. Its v1
exploratory run (`results/exploratory_shrinkage*.csv`, on means) is not evidence.

1. **Unit.** Annualised Sharpe ratio of the post-publication gross return. Its standard error is
   the Newey-West standard error of the mean, divided by the sample standard deviation, times the
   square root of 12.
2. **Prior.** Normal, N(mu0, tau^2), with the grand mean mu0 estimated, not fixed at zero.
3. **Hierarchy.** Flat, with no clusters.
4. **Dependence.** Anomalies are treated as independent. This makes the posterior intervals too
   narrow, so a stationary block bootstrap over months (block length 3, seed 20261225) is reported
   beside every posterior interval.
5. **Estimator.** Marginal maximum likelihood, with tau^2 floored at 0. If tau^2 hits the floor,
   the report says so.
6. **Prior sample.** The 208 v1 gross post-publication Sharpe ratios, from v1 data only.
7. **Sensitivity.** A t prior with 4 degrees of freedom, reported beside the normal one.
8. **Forward prediction (E1).** Before any forward month is opened, the posterior mean and interval
   of the pool's Sharpe ratio are committed (equal weights over the final pool of section 4.3).
   Two numbers are reported at each look:
   * whether the forward pool Sharpe falls inside the 95% predictive interval;
   * whether the forward pool Sharpe is closer to the EB prediction than to the raw v1 mean.
9. **Updated posterior.** At each look, the committed posterior for the pool is combined with the
   forward estimate, using a normal update with the bootstrap standard error of the forward mean.
   The result is Pr(pool Sharpe > 0).

## 7. What counts as strong evidence

These rules are fixed now. Anything that falls short is labelled "directional".

* **Strong evidence for persistence.** All three of the following hold:
  * F1 rejects at some look;
  * the pool's mean is positive in at least two of the first three calendar years;
  * the updated EB posterior gives Pr(pool Sharpe > 0) of at least 0.975 at that look.
* **Strong evidence against.** At the last look that ran, the cumulative pooled mean is below zero
  with a one-sided p-value below 0.05 in the negative direction.
* **F2 and F3.** These are strong only if Holm rejects at the gated look and the break-even cost is
  above the primary cost actually charged.
* **I1.** This is strong only if at least 3 of the 4 signals have a positive ex-US mean and both the
  pooled test and Holm reject at least one signal. With 4 signals, "directional" is the expected
  label.

## 8. Power and size (from simulation, before any new data)

`scripts/power_v2.py` writes every number here to `results/`. It is calibrated on each pool's v1
noise only: monthly volatility and lag-1 autocorrelation of the balanced pool, from post-publication
months before 2024 (`results/power_v2_calibration.csv`). The v1 means are never used as the effect.
It runs the exact rule of section 4.2 with the registered bootstrap (Newey-West studentised, mean
block length 3, 10,000 draws). Cutoffs come from 20,000 null paths (seed 20261225) and are checked on
10,000 fresh paths (seed 20261226).

**Calibrated cutoffs** (`results/power_v2_cutoffs.csv`):

| Pool | Signals | Balanced months | Lag-1 autocorrelation | c1 (12m) | c2 (24m) | c3 (36m) | Size, fresh paths |
|---|---|---|---|---|---|---|---|
| narrow (F1) | 9 | 228 | -0.07 | 0.0026 | 0.0110 | 0.0147 | 4.1% |
| wide (F1w) | 36 | 132 | 0.19 | 0.0012 | 0.0077 | 0.0114 | 4.1% |

Without calibration the same rule rejects a true null 6.5% (narrow) and 7.9% (wide) of the time.

**Size if the autocorrelation is misjudged**, with the cutoffs held fixed
(`results/power_v2_size_check.csv`): the narrow pool stays between 4.2% and 4.6% across the
plausible range. At an autocorrelation of 0.3, well above the estimate, it reaches 5.3%
(standard error 0.4). The wide pool stays between 3.8% and 4.3%. The iid-studentised version
reached 8.3% in the same narrow case (`results/power_v2_size_check_iid.csv`), which is why the
Newey-West version is registered.

**Power: chance of rejecting at any of the 3 looks** (`results/power_v2.csv`):

| True pool Sharpe (annual) | Narrow (F1) | Wide (F1w) |
|---|---|---|
| 0.25 | 9% | 7% |
| 0.50 | 16% | 12% |
| 0.75 | 27% | 18% |
| 1.00 | 41% | 27% |
| 1.50 | 70% | 48% |

A pool Sharpe of 1.0 corresponds to a per-signal Sharpe of about 0.37
(`results/power_v2_per_signal.csv`). The pools' v1 post-publication Sharpe ratios are higher (1.60
narrow, 1.74 wide), but those were selected for being high, so the forward values are expected to
be lower. **A non-rejection is therefore weak evidence.** It does not show that the anomalies have
gone, and the report will say so.

**Code changes this needed, all with v1 unchanged.** `pooled_mean_bootstrap` gained
`studentise="hac"` and accepts 12 or more months, down from 20. v1's `run_registered.py` was rerun
after each change, and all 15 result files were byte-identical.

## 9. What is reported whatever the outcome

* Every look that ran, its p-value, alpha and pool membership.
* Every look that did not run, and why.
* The revision check for each signal, the I1 and I2 tables, and the E1 scores.
* A null result is a valid result. Nothing is dropped because it looks weak.

## 10. Code

The forward loader, the revision check, the JKP loader and the v2 scripts are written and tested on
synthetic data only. They are committed before the first access to the data they read. This
document cites them by commit when they exist.

## 11. Decisions (made by the owner on 2026-12-26)

* **D1. JKP licence.** Use it, as a secondary check only, publishing summary tables only with the
  CC BY-NC attribution. Rejected: dropping the international arm, and asking the authors first.
* **D2. International weight.** Secondary, with 4 signals, sign and significance only.
* **D3. Multiplicity.** F1 is primary under the alpha-spending rule. F2 and F3 are gated on F1,
  with Holm at the alpha of the look. I1 is a separate secondary family at 5%.
* **D4. Order of operations.** Revision check on pre-2026 months first, then the pool is fixed and
  committed, then the forward months are opened, as section 4.3 describes.
* **D5. Horizon.** Up to 3 looks (2026 to 2028), with alpha 0.01, 0.02 and 0.02 and the cutoffs in
  section 4.2. Rejected: a single look at 2026, because one year cannot detect anything short of a
  very large effect.
* **D6. Empirical Bayes.** A family-mean prior on Sharpe ratios, with a t(4) prior as sensitivity.
  Rejected as primary: a prior with its mean fixed at zero.
* **D7. Costs.** The v1 cost proxy, plus break-even cost. Chen's spread file is a second scenario
  only under the conditions of section 4.4.
* **D8. Missing release.** "Not run" after the cutoff, with at most one logged extension.
* **D9. Size calibration.** The simulation showed the pooled bootstrap rejects a true null 6.3% of
  the time under the 3-look rule. Decision: keep the bootstrap and calibrate each look's cutoff by
  simulation. Rejected: switching to a Newey-West t-test, and using block length 1.
* **D10. Pool.** The owner first chose to widen the pool to the Benjamini-Hochberg survivors. The
  simulation then showed the wide pool has less power (section 8). Final decision: the narrow
  9-signal pool is primary and the wide 36-signal pool is secondary.
* **D11. Studentisation.** With the iid standard error, the calibrated size drifted to 5.6% if
  autocorrelation was higher than estimated. Decision: studentise the bootstrap with a Newey-West
  standard error and recalibrate. Rejected: calibrating at a pessimistic autocorrelation, and
  keeping the iid version with a disclosure.

**How the lead applied D3 and D5 together.** The memo's D3 tested F1 at 5% and then passed to the
secondary tests. D5 splits F1's 5% over three looks. So the gate opens at the first look where F1
rejects, and F2 and F3 inherit that look's alpha. I1 does not depend on the forward data, so it sits
in its own secondary family and is not gated.

## 12. Deviations log

| Date | Section | Change | Reason | Before or after data |
|---|---|---|---|---|
