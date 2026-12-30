# Pre-registration v2: forward test, international check and empirical Bayes check

**Status: final draft for the owner's approval.** It becomes the registered version when the owner
approves it and it is pushed to GitHub with a release tagged `v2-prereg`. The release time recorded
by GitHub is the timestamp. No 2026 return and no international return had been read when this was
written.

v1 ([PREREGISTRATION.md](PREREGISTRATION.md), results at tag `v1.0.0`) stays frozen. Nothing in v1
is recomputed, and no v1 result file has changed since `v1.0.0`; later commits only add files.
Background for every choice is in [docs/v2_feasibility.md](docs/v2_feasibility.md).

**Frozen inputs.** The analysis code is at commit `491f14d` on branch `part2-polish`, and the tag
covers it. These files are frozen with it (sha256):

| File | sha256 |
|---|---|
| `results/power_v2_cutoffs.csv` | `3b597f3af2f9ab7cc9599fce82970054bba167c955ea2ba8e33f5e7fd5d880e6` |
| `results/power_v2_cutoffs_lower.csv` | `e6f773d6e682f5ca523912a5f738a5680a50cdb6b6ebeedacd32cea913204dd8` |
| `results/v2_eb_posteriors.csv` | `43cbd8c3c2b8404d555cc5db7c363a0fa93a6552805e919ff8e71be774d5b5df` |
| `results/v2_pool_narrow.csv` | `b11ac1066bdedbd93ce7646a6e0dd23c9e07d24296fa8c02778480e318835a12` |
| `results/v2_pool_wide.csv` | `0e79cbefb0cc9d19dc66957263e8f51e9b3a0e65bff07ebef79fbeee18ea31ce` |

The table lists the files the tests depend on; the other `results/` files cited below are fixed by
the same tag. The code is tested on synthetic data only. Where this text and the code disagree, the text wins:
the code is fixed, the disagreement is logged as a deviation, and the fix is committed before the
data it affects are opened.

## 1. Why a v2, and what it cannot do

v1 found strong in-sample evidence for decay (H1) and for gross survivors (H2). Three results were
weak:

* H3: one net survivor, ShortInterest, which passed Benjamini-Yekutieli only narrowly
  (adjusted p 0.045).
* H4: the cost-decay link sat just under 5% and failed robustness checks.
* H5: a 24-month holdout test of one signal, which was not significant (p 0.21).

Re-analysing the same data cannot make these stronger. v2 collects data nobody has seen: months from
2026-01 onward, and anomaly returns outside the US up to 2025-12.

**What v2 cannot do, stated now:**

* **H4 is not tested.** The international data has no turnover or cost information, and the forward
  pool is too small for a cross-anomaly regression.
* **H3 is not tested.** The net results for ShortInterest and VolumeTrend are reported descriptively.
  Even after 36 months, the expected 95% interval around each net mean is wider than the v1 net mean
  itself (section 8), so a test would almost never reject. H3 and H4 therefore stay "weak", as v1
  reported them.
* **A forward non-rejection does not show that the anomalies have gone.** Power is modest
  (section 8).

**What the owner had seen before this design.** The v1 results at `v1.0.0`, including H5: for
ShortInterest in 2024-2025, a gross mean of 146.3 bps a month, a cost of 61.1 bps, a net mean of
85.19 bps and p 0.212 (`results/h5_holdout.csv`). The holdout was unlocked
once, at 2026-12-26T03:01:44Z. The v1 holdout loader returned the 2024-2025 returns of every
predictor to `scripts/run_holdout.py`, which aggregated and reported only ShortInterest. No other
signal's 2024-2025 returns were printed, summarised or inspected. The forward pool and the
descriptive net reports were chosen after H5 was seen. That is disclosed here; it does not touch
any 2026 month.

## 2. Data

**Forward data.** These are the next Open Source Asset Pricing (OSAP) releases after 2026.10, with
the same layout as `PredictorPortsFull.parquet` (signalname, port, date, ret in percent; port "LS").
* On first download, each file's sha256 and the Hugging Face commit are added to
  `data/manifest.json` and committed before anything is read.
* Only months from 2026-01 onward are scored.

**International data.** This is the Jensen, Kelly and Pedersen (JKP) Global Factor Data: monthly
factor returns in USD, location `world_ex_us`, weighting `vw_cap`.
* **Direction.** JKP signs each factor so that it has a positive expected return according to its
  original paper, so `ret` is used as given. On first download, before any return is read, the
  `direction` column and the file documentation are checked and the finding is committed. If the returns
  turn out not to be signed, they are multiplied by `direction`, and that is logged as a deviation.
* **Window.** Months after 2025-12 are cut before any return is returned, whatever the vintage holds.
  This stops a correlated ex-US 2026 return being read before the US forward looks.
* **Pinning.** JKP files have no version in their URL. The sha256 and download time of each file are
  committed in `data/manifest_jkp.json`. If JKP later overwrites a file, the exact vintage may not be
  downloadable again, and the report will say so.

**JKP licence.** The JKP data is licensed CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
* The licence defines NonCommercial as "not primarily intended for or directed towards commercial
  advantage or monetary compensation".
* The owner considers this repository non-commercial research. It is also part of the owner's
  public portfolio, and whether that counts as non-commercial is not settled by the licence text.
  This is the owner's judgement, not a legal opinion.
* Only summary tables derived from JKP are published. Each is marked "Derived from JKP Global Factor
  Data (https://jkpfactors.com), Jensen, Kelly and Pedersen (2023), CC BY-NC 4.0. Changes: monthly
  returns summarised into means, t-statistics and tests."
* JKP files are never committed. The code stays MIT.

**Order of access and logs.** Nothing is downloaded until this document is public. Every read of new
returns goes through a loader that writes a log line before returning anything. The one exception is
`read_forward_extent`, which reads only the dates each signal covers, never a return, and does not
log. Each line records the
time, reason, git commit, clean-tree flag, file sha256, signals and months. The log files are
committed with the results they lead to.
* `logs/v2_revision_checks.jsonl`: pre-2026 months of a new release (section 4.4).
* `logs/forward_unlocks.jsonl`: forward months (section 4.4).
* `logs/jkp_access.jsonl`: JKP returns (section 5).

**Running the analysis.** The study is led by Aiman Ansari, who set the research question, made the
design decisions, directs the analysis and approves each forward unlock before it happens. A
separate review step checks each unlock and result before it is reported.

## 3. Signals

* **Narrow forward pool (F1), 9 signals** (`results/v2_pool_narrow.csv`):
  * DivYieldST
  * AnnouncementReturn
  * AnalystRevision
  * VolumeTrend
  * ShortInterest
  * STreversal
  * EarningsSurprise
  * ExchSwitch
  * Tax

  These are the v1 Benjamini-Yekutieli gross survivors whose 2026.10 data run to 2025-12.
  SmileSlope and dCPVolSpread end in 2023-01 and are excluded. If a later release restores them,
  they are reported separately, never added.
* **Wide forward pool (F1w), 36 signals** (`results/v2_pool_wide.csv`). These are the 40 v1
  Benjamini-Hochberg gross survivors, all with a positive mean, minus 4 whose data end in 2023-01:
  CPVolSpread, dVolCall, dCPVolSpread and SmileSlope.
* **Descriptive net signals.** ShortInterest and VolumeTrend.
* **International, 4 mapped signals.** These come from documentation names only:

  | OSAP signal | JKP factor | Note |
  |---|---|---|
  | STreversal | `ret_1_0` | same paper |
  | EarningsSurprise | `niq_su` | same paper |
  | Tax | `pi_nix` | same paper |
  | DivYieldST | `div12m_me` | same paper, different construction, approximate |

## 4. Forward test

### 4.1 Hypotheses

| ID | Role | Hypothesis |
|---|---|---|
| F1 | primary | The equal-weighted gross return of the narrow pool is positive from 2026-01 on |
| F1w | secondary | The same for the wide pool |
| N1, N2 | descriptive | Net return of ShortInterest and of VolumeTrend from 2026-01 on |

### 4.2 The F1 test statistic

At a look with n months:

1. **Pool series.** Take the first n balanced months from 2026-01. A month is balanced if every pool
   signal has a return that month. Months are ordered by date. If a month is not balanced, it is
   skipped, and the next balanced month follows it directly in the series. The pool series is the
   equal-weighted mean of the pool signals each month, in decimals.
2. **Bootstrap.** Call `csa.stats.pooled_mean_bootstrap` on that series with these settings:
   * `block_length=3` (stationary bootstrap, mean block length 3 months);
   * `n_boot=10000`;
   * `rng=20261225`, passed as the integer, so it is re-seeded at every look;
   * `alternative="greater"`;
   * `studentise="hac"`.

   HAC means a Newey-West standard error of the mean with the Bartlett kernel and
   `floor(4 (n/100)^(2/9))` lags, capped at n - 1. That gives 2 lags at 12 months, 2 at 24 and 3
   at 36. It applies to the observed t-statistic and to every bootstrap t-statistic, which are
   centred at the sample mean.
3. **Count.** The count is `1 + #{bootstrap t >= observed t}`, so the p-value is count / 10001.
   F1w uses the same procedure on the wide pool.

### 4.3 Looks, cutoffs and decisions

| Look | Months used | Target false-positive rate | Max count, narrow | Max count, wide |
|---|---|---|---|---|
| 1 | first 12 balanced | 0.01 | 18 | 10 |
| 2 | first 24 balanced | 0.02 | 85 | 62 |
| 3 | first 36 balanced | 0.02 | 121 | 101 |

* **Decision rule.** A look rejects if and only if count <= max count. For example, count 18
  rejects at narrow look 1 and count 19 does not. F1 is rejected if any look rejects. The max counts
  are in `results/power_v2_cutoffs.csv`, which is the authority.
* **How the max counts were set.** At each look, the max count is the strictest of three
  calibrations, each with 20,000 simulated null paths (seed 20261225):
  * block resampling of the pool's demeaned v1 months;
  * Gaussian AR(1);
  * AR(1) with t(4) innovations.

  The t(4) null was the binding one at every look. The calibration is
  `csa.v2.calibration.calibrate_robust_cutoffs`. These max counts are the "cutoffs"; the dates by
  which looks must happen are called "deadlines".
* **When a look happens.** Each new release is checked once.
  * First the pool exits of section 4.4 step 3 are applied. They depend only on the release, never
    on which look is being tried.
  * The trigger is counted on the narrow pool's remaining members: the release triggers the highest
    look n (12, 24 or 36) such that those members have at least n balanced months from 2026-01
    (`csa.v2.forward.trigger_look` with `balanced_month_count`, which reads dates only).
  * Looks run in increasing order. Once look k has run, every look below k is lost, and a release
    can only trigger a look above k.
  * Example: if the first release holds 2026-01 to 2027-12, it triggers look 2 on the first 24
    balanced months, and look 1 is lost.
  * A release with too few balanced months for the next look triggers nothing. The loader refuses
    before writing any log, so nothing is used up. Example: a release ending in 2026-09.
  * A release with more months than a look needs uses only the first n.
  * F1w runs at the same look n if the wide pool's remaining members have n balanced months.
    Otherwise F1w is "not run" at that look.
  * Each look reads its months fresh from the release that triggered it. If a later release revises
    2026 months already used, earlier looks are not redone.
* **Lost looks.** A look that never runs loses its target rate. It is not carried forward.
* **Deadlines.** The release that triggers look 1 must appear on Hugging Face by 2028-06-30, for
  look 2 by 2029-06-30, and for look 3 by 2030-06-30. A look whose release has not appeared by its
  deadline is "not run". Once, for the whole study, all remaining deadlines may be moved 12 months
  later. That is done by a deviation committed before any release on Hugging Face holds the months
  the next look needs; the commit time and the Hugging Face release time show the order.
* **End of the study.** The study ends after look 3 or the last deadline, whichever comes first.
* **Looks continue after a rejection.** They run even after F1 rejects, so that every look is
  reported. A later non-rejection does not undo an earlier rejection.

### 4.4 Revisions, pool changes and the order of operations

When a new release appears:

1. Download it and commit its checksums.
2. **Revision check.** Load the months up to 2025-12 for the signals of each pool with
   `csa.v2.forward_data.load_revision_window`. It cuts 2026-on rows before returning, and logs.
   `scripts/v2_run_look.py revision` is run once per pool, each with its own `--out` file.
   * Some of these 2024-2025 months were returned in v1 but never inspected, so this is partly new
     reading of pre-2026 data. It cannot affect any forward result.
   * For each signal, over its post-publication months up to 2025-12 that appear in both the new
     release and 2026.10, compute R2 = 1 - SSE/SST, with SST taken around the 2026.10 mean
     (`csa.v2.revision.revision_r2`). This statistic penalises a change of scale. The squared
     correlation is reported too.
   * A signal is "definition changed" if R2 < 0.95, if any month in that window is present in one
     release but not the other, or if R2 cannot be computed (fewer than 12 common months, or a
     constant old series).
3. **Fix the pool.** At every release check, whether or not it triggers a look, a signal leaves its
   pool for good if any of these holds:
   * it is "definition changed";
   * its data end before 2026-01;
   * its last month is more than 12 months before the release's last month, which counts as
     discontinued (`read_forward_extent`, which reads dates only);
   * it has been renamed or dropped by OSAP.

   A signal that leaves never returns. The code is `csa.v2.forward.pool_exits` with
   `read_forward_extent`, which reports an absent signal as not present instead of stopping.
   Absent signals are found first, from dates only, and passed with `--drop` before the revision
   check, because the revision loader stops on an absent name. Each release's membership (release
   sha256, kept, dropped with reasons, trigger) is written with
   `scripts/v2_run_look.py membership --membership-out` and committed. `run` refuses unless the
   current membership matches that file and every earlier dropped signal is in `--drop`.
4. **Recalibrate if the pool shrank.** Run `scripts/v2_run_look.py calibrate`, once with
   `--tail upper` and once with `--tail lower` (`csa.v2.lower_tail.calibrate_lower_cutoffs`), with the
   registered rule on the reduced pool's v1 balanced post-publication months before 2024. The noise panel is built by
   `load_wide` in `scripts/power_v2.py` for the remaining members, and its sha256 is committed with
   the new max counts. The code requires at least 120 balanced months; removing members can only add
   balanced months, so this is a safeguard. The new max counts and the pool are committed before
   step 5. Calibrating on v1 noise and testing a changed pool is accepted, and the report says when
   it happened.
5. **Open the forward months** with `load_forward_months`. It logs first, and returns exactly the
   first n balanced months. The trigger counts months from dates only, so if a month has a row but
   no valid return, the loader refuses before logging and the look waits; nothing is used up.
6. **Run F1, F1w, N1, N2 and E1 for this look.** Commit the results with the logs.

### 4.5 Descriptive net reports (N1, N2)

At each look, for ShortInterest and VolumeTrend, report:

* the net mean, which is gross minus cost month by month, in bps a month;
* a 95% interval from a Newey-West standard error (same lag rule and kernel), with a Student t
  reference with n - 1 degrees of freedom;
* the break-even cost, which is the gross mean divided by the mean two-sided turnover, in bps per
  unit traded.

No test decision is made.

* **Costs.** They use the v1 rule unchanged. Turnover is rebuilt from the new release's stock-level
  signals with `csa.costs`, and the cost is half the `BidAskSpread` of each traded stock. No script
  does this end to end yet, so the exact commands are committed with the results. The
  turnover validation is rerun. If ShortInterest no longer passes, N1 is labelled unvalidated, as N2
  already is.
* **Second scenario, if available.** Andrew Chen's public low-frequency effective-spread file may be
  used as a second cost scenario only if two conditions hold. First, an inspection of its
  documentation, columns, years and licence is committed before the first look. Second, it covers
  the forward months. It never replaces the primary cost.
* **No rescue by a cost rule.** No other cost rule may be added after any forward month is seen.

## 5. International check (secondary, run once)

| ID | Role | Hypothesis |
|---|---|---|
| I1 | secondary | The 4 mapped signals earn positive ex-US returns after their US publication |
| I2 | descriptive | Ex-US decay compared with US decay |

* **Windows.** Each signal's window runs from max(January after its US publication year, the first
  JKP month) to 2025-12. The publication year is `year` in `results/family.csv`, from SignalDoc
  `Year`.
* **I1 order.** I1 is one family at 5%, in a fixed order:
  1. **Gate.** The equal-weighted pool of the 4 signals, over the months where all 4 are inside
     their windows and observed, is tested with a one-sided Newey-West t-test. It uses the same lag
     rule and kernel and a Student t reference with n - 1 degrees of freedom, at 5%.
  2. **Signals.** Only if the gate rejects, apply Holm at 5% over the 4 per-signal one-sided
     Newey-West tests. All numbers are reported either way. The code is `csa.v2.international.run_i1`.
* **I2.** For each signal, the post-sample mean monthly return minus the post-publication mean, so a
  positive number means decay. The post-sample window runs from January after the original sample end to
  December of the publication year. This is done ex-US (JKP) and for the US (v1
  `results/h1_decay_per_anomaly.csv`). The result is NaN with a reason if the ex-US post-sample
  window has fewer than 24 months. The US post-publication windows end in 2023-12 and the ex-US ones
  in 2025-12, and US and ex-US use different weightings, so I2 is descriptive only.
* **Timing.** I1 runs once, as soon as this document is public. It does not depend on the forward
  data. Ex-US returns are correlated with US returns, so I1 is weaker evidence than its sample size
  suggests. It says nothing about H3, H4 or H5.

## 6. Empirical Bayes predictive check (E1, descriptive)

The prior and posteriors were computed from v1 data only, and they are frozen in
`results/v2_eb_posteriors.csv` (sha256 above, code `scripts/v2_commit_eb_posteriors.py`).

* **Unit.** For each of the 208 v1 gross families, the annualised Sharpe ratio of the
  post-publication return is mean / sd x sqrt(12). Its standard error is the Newey-West standard
  error of the mean / sd x sqrt(12). The sd comes from `results/v1_gross_sd.csv`.
* **Model.** A normal prior N(mu0, tau^2), with mu0 and tau^2 estimated by marginal maximum
  likelihood and tau^2 floored at 0. Signals are treated as independent.
  * The fitted values are mu0 = 0.31 and tau = 0.24, in annual Sharpe units.
  * The posterior mean for each signal is w x SR + (1 - w) x mu0, with
    w = tau^2 / (tau^2 + se^2). The posterior sd is sqrt(w) x se.
  * A t prior was planned as a sensitivity check. The estimator does not support it, so it is
    dropped, not added later.
* **Check at each look.** For each of the 9 narrow-pool signals, the forward Sharpe is computed from
  that signal's own forward months (the same n months as the look). It is checked against the
  interval posterior mean ± 1.96 x sqrt(posterior sd^2 + (12/n) x (1 + 0.5 x (posterior mean /
  sqrt(12))^2)), where the second term is the Lo (2002) sampling variance in annual units.
* **Reports.** The number of signals inside their interval is reported. So is, for each signal,
  whether its forward Sharpe is closer to the posterior mean than to its raw v1 Sharpe. The second
  is a check on the winner's curse, not on the estimator.
* **Not part of the strong-evidence rule.** At 12 months the intervals are about 4 Sharpe units
  wide, so E1 says little before look 2 or 3.

## 7. What counts as strong evidence

Strong evidence is judged once, at the end of the study, from the last look that ran. Anything short
of "strong" is labelled "directional", or "not run".

* **Strong evidence for persistence.** Both of the following hold:
  * F1 rejected at some look;
  * at the last look that ran, its n balanced months are split in order into consecutive blocks of
    12, and the pool's mean is positive in more than half of them: 1 of 1, 2 of 2, or 2 or 3 of 3.
* **Strong evidence against.** All of the following hold:
  * F1 never rejected;
  * at the last look that ran, the pool's mean is below zero;
  * the mirrored test rejects at some look. The mirrored test is the procedure of section 4.2 on
    the negated pool series, run at every look by `csa.v2.forward.run_look`, with its own max
    counts: 17, 73 and 92 for the narrow pool at looks 1, 2 and 3
    (`results/power_v2_cutoffs_lower.csv`). They were set the same way as the upper-tail ones, the
    strictest of the three nulls on negated paths (`scripts/power_v2_lower_tail.py`); the
    block-resample null was binding at every look. If the narrow pool shrinks, they are
    recalibrated as in section 4.4 step 4.

  The positive-block count for the "for" rule is computed by `csa.v2.forward.blocks_positive` and
  written with each look. The labels themselves are assigned from these outputs.

  If F1 rejected at any look, "against" cannot be declared. If both directions ever reject, the
  result is reported as "mixed".
* **F1w** can never give strong evidence. If F1 fails and F1w rejects, the result is reported as
  "secondary only, directional".
* **I1 strong.** All of the following hold:
  * the gate rejects;
  * Holm rejects at least one signal;
  * at least 3 of the 4 signals have a positive ex-US mean.

  With 4 signals, "directional" is the expected label.
* **N1, N2 and E1** are descriptive and cannot be strong.

Under a global null, the chance that at least one of F1, F1w and I1 rejects is above 5%. Only F1
supports a primary claim.

## 8. Power and size (from simulation, before any new data)

Every number here is written to `results/` by `scripts/power_v2.py`.

* **Calibration noise.** Each simulation uses the pool's v1 balanced post-publication months before
  2024, never its means (`results/power_v2_calibration.csv`).
  * Narrow pool: 228 months, lag-1 autocorrelation -0.07.
  * Wide pool: 132 months, lag-1 autocorrelation 0.19.
* **Size on fresh paths.** These use seed 20261226 and 10,000 paths, with the registered max counts
  (`results/power_v2_size_check.csv`). The false-positive rate at any look is:

  | Pool | Block resample | Gaussian AR(1) | t(4) AR(1) |
  |---|---|---|---|
  | narrow | 2.2% | 3.3% | 4.0% |
  | wide | 2.2% | 3.2% | 4.3% |

  Size at or below 5% is shown only for these three noise models. It is not a general guarantee.
  * **Calibrating on resampled months alone** would have given 6.8% (narrow) and 7.2% (wide) under
    t(4) noise (`results/power_v2_size_check_resample.csv`). That is why the strictest of the three
    is registered.
  * **Without calibration**, the same 3-look rule on raw p-values gave 6.5% and 7.9% under the
    Gaussian null (`results/power_v2_cutoffs_ar1.csv`).
* **Size of the mirrored test.** With its own max counts, on fresh paths (seed 20261228, 10,000
  paths), the narrow pool's false-positive rate at any look is 4.2% (block resample), 3.4%
  (Gaussian AR(1)) and 4.0% (t(4) AR(1)) (`results/power_v2_size_check_lower.csv`). With the
  upper-tail max counts it would have been 3.9% to 4.7%, and 6.3% for the wide pool under block
  resampling (`results/power_v2_size_check_lower_upper_cutoffs.csv`).
* **Power: chance of rejecting at any look** (`results/power_v2.csv`). Each cell gives the range
  over the three noise models:

  | True pool Sharpe (annual) | Narrow (F1) | Wide (F1w) |
  |---|---|---|
  | 0.25 | 5% to 10% | 4% to 8% |
  | 0.50 | 12% to 19% | 9% to 14% |
  | 0.75 | 24% to 32% | 17% to 23% |
  | 1.00 | 38% to 46% | 25% to 32% |
  | 1.50 | 67% to 79% | 47% to 60% |

  A pool Sharpe of 1.0 means a per-signal Sharpe of about 0.37 for the narrow pool and 0.38 for the
  wide pool (`results/power_v2_per_signal.csv`).
  The v1 pool Sharpe ratios on the balanced months, 1.60 narrow and 1.74 wide, were selected for being
  high, so the forward values are expected to be lower.
* **How wide the net reports will be.** The approximate 95% half-width of the net mean, in bps a
  month, is scaled from the v1 net series (`results/power_v2_net_descriptive.csv`):

  | Signal | v1 net mean | 12 months | 24 months | 36 months |
  |---|---|---|---|---|
  | ShortInterest | 65.7 | 206 | 137 | 109 |
  | VolumeTrend | 59.5 | 159 | 106 | 85 |

  Even at 36 months the interval is wider than the v1 net mean, which is why N1 and N2 are
  descriptive.
* **v1 unchanged.** After each change to the shared bootstrap code, `scripts/run_registered.py` was
  rerun into a scratch folder. All 15 result files it writes were byte-identical to the committed
  ones. These checks were run locally and are not stored as a file; anyone can repeat them. The scripts `build_costs.py`, `power_analysis.py` and `write_findings.py` changed after
  `v1.0.0` for type annotations only.

## 9. What is reported whatever the outcome

* Every look that ran, with its count, max count, p-value, pool membership and any recalibration.
* Every look that did not run, and why.
* The revision check for each signal.
* N1, N2, I1, I2 and E1 in full.
* The strong, directional, mixed or not-run label for each.
* A null result is a valid result. Nothing is dropped for looking weak. If OSAP or JKP becomes
  unavailable, the affected parts are "not run".

## 10. Decisions (made by the owner)

All of these were decided on 2026-12-26.

* **D1. JKP licence.** Use it as a secondary check, publishing summary tables only, with the
  attribution in section 2.
* **D2. International weight.** Secondary, 4 signals, sign and significance only.
* **D3. Multiplicity.** F1 is primary under the 3-look rule. F1w and I1 are separate secondary
  families. The net tests are now descriptive (D12).
* **D4. Order of operations.** Revision check, then fix the pool, then recalibrate if needed, then
  open the forward months, as section 4.4 describes.
* **D5. Horizon.** Up to 3 looks, on the first 12, 24 and 36 months from 2026-01 (normally data
  for 2026 to 2028), with target rates 0.01, 0.02 and 0.02 and the deadlines in section 4.3.
* **D6. Empirical Bayes.** A family-mean prior on Sharpe ratios (now a descriptive check, D13).
* **D7. Costs.** The v1 proxy plus break-even cost. Chen's file is used only under the conditions of
  section 4.5.
* **D8. Missing release.** "Not run" after the deadline, with one extension for the whole study.
* **D9. Size.** Simulation showed the uncalibrated 3-look rule was too liberal (6.5% in
  `results/power_v2_cutoffs_ar1.csv`). Decision: calibrate the cutoffs by simulation.
* **D10. Pool.** The owner first chose the wide pool as primary. The simulation showed it had less
  power, so the final choice is the narrow pool as primary and the wide pool as secondary.
* **D11. Studentisation.** The iid-studentised bootstrap reached 8.3% false positives at an
  autocorrelation of 0.3 (`results/power_v2_size_check_iid.csv`). Decision: Newey-West
  studentisation.
* **D12. Net tests.** These are reported descriptively, because their power was negligible.
* **D13. Empirical Bayes check.** A per-signal predictive check, removed from the strong-evidence
  rule.
* **D14. Fat tails.** Calibrate on resampled real months, then take the strictest of three noise
  models, because resampling alone reached 6.8% to 7.2% under t(4) noise.
* **D15. Timestamp.** A GitHub push and release of the `v2-prereg` tag.
* **D16. Mirrored test.** Its own lower-tail max counts, set by the same strictest-of-three rule,
  because the upper-tail counts let the wide pool reach 6.3%.
* **D17. Pool exits.** A signal leaves only for the release-based reasons in section 4.4 step 3,
  with a 12-month discontinued rule, never because of the look length. This removes a circular rule
  in the earlier draft.
* **D18. Trigger.** Counted on the narrow pool, looks in increasing order, F1w at the same look or
  "not run".
* **D19. Strong-for timing rule.** Consecutive 12-month blocks instead of calendar years.

## 11. Deviations log

| Date | Section | Change | Reason | Before or after data |
|---|---|---|---|---|
| 2026-12-26 | 5 | Compared with the research memo (docs/v2_feasibility.md section 7.1): I1 moved from primary to secondary (D1, D2); the memo's pre-publication window and pooled sign test were replaced by the gate-then-Holm order | One coherent secondary family, as the review asked | Before any data |
| 2026-12-26 | 2, 5 | The JKP loader's column names were changed to match the real file: one `n_countries` column instead of `n_stocks` and `n_stocks_min` (unused in the analysis). Direction checked: `ret` is already signed, used as given (docs/jkp_direction_check.md) | File-format adapter fix allowed by section 11 | Before any JKP return was read |
| 2026-12-26 | 5 | First I1/I2 run (logged 2026-12-26T23:45:56Z) crashed before printing or writing anything, while reading the v1 US table for I2. Fixed two bugs in `run_i2`: it now reads only the numeric columns it needs, and it computes the US window means as `in_sample_mean` plus the `post_sample` or `post_publication` coefficient (it had used the coefficients as means). I1 code unchanged | Bug fix in a descriptive measure; the JKP file was opened once, no result was seen | After the JKP file was opened, before any result was seen |
| 2026-12-30 | 2, 4, 7 | Section 2: wording on roles changed. "The lead" in sections 2, 4 and 7 replaced with neutral wording. No test, cutoff or rule changed. The original text is at tag v2-prereg. | To state the roles in plain terms | After the I1 results, before any forward data |

**Allowed changes after registration.** Bug fixes in loaders and file-format adapters are allowed,
and so is an extension under D8. Each is logged here with its reason before the data it affects are
opened. Any change to a test, cutoff, pool rule or label after the data it affects have been opened
is reported as a deviation after data. Nothing in that case is relabelled as registered.
