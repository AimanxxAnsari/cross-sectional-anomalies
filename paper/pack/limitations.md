# Limitations

Ranked by how much each could change a conclusion, largest first. After each number the file it comes
from is given in backticks. Items 1 to 3 could reverse the headline net-of-cost reading or the
publication reading. Items 4 to 8 limit how strongly anything can be said. Items 9 to 16 are narrower.

Labels: "registered" means fixed before the data were read. "Post-registration" means run after the
registered results were known, as the evidence round that builds this pack.

## 1. There is no borrow-fee data

Net returns here charge a spread-based trading cost and nothing for borrowing stock. The short leg of
every anomaly pays a fee in practice, and the fee is skewed: a few stocks cost a lot.

* ShortInterest is the only registered net survivor (net mean 65.68 bps a month, BY p 0.0449,
  `results/revision_survivors_net.csv`). Its raw net result is already marginal. Under an assumed fee of
  about 0.08% a year, charged on the short leg at unit weight, the test no longer rejects within the
  22-signal BY family (fee 0.0008 as a fraction, `results/revision_survivors_shortinterest.csv`, block
  `fee_failure`). The mean itself only reaches zero at 7.9% a year (break-even,
  `results/revision_survivors_shortinterest.csv`, block `break_even`). Both statements are true: the
  survival is fragile to a tiny fee, and the effect size is large.
* After a CAPM adjustment the picture is stronger but still fee dependent. The net CAPM alpha is 107.30 bps
  a month (t 4.64) (`results/revision_survivors_shortinterest.csv`). It stops rejecting at an assumed
  fee of 4% a year in the 22-signal BY family and at 8.5% as a single test. Its break-even is 12.9% a year.
  The 4% figure is the family result, and the 8.5% figure is the single-test result.
* The fee is an assumption, not data. The pack does not claim ShortInterest survives or fails in practice.
* Literature (Muravyev, Pearson and Pollet, 2025, `docs/revision/literature.md`, section 1, version read:
  NBER working paper dated 17 May 2023, 59 PDF pages; the published abstract was read from Crossref
  only). Their short leg for the Dechow et al. short interest signal has an average fee of 4.20% a year,
  with 36.6% of stocks above 1% a year, and a decile 1 abnormal return of -0.41% a month that becomes
  -0.10% after the fee adjustment (working paper, Appendix Table 1, printed p. 56). Their sample (July 2006 to
  December 2020, equal-weighted deciles, DGTW abnormal returns) differs from ours, so the 4.20% against our
  7.9% break-even is a comparison of different quantities and is not a replication. Their fee data are
  Markit and not public.

## 2. Costs are validated for only 22 of 208 signals, and 6 of the 11 survivors have no cost

* Only 22 signals pass the registered turnover validation, 38 fail and 121 cannot be rebuilt
  (`results/turnover_validation_summary.csv`). All 22 rebalance monthly. None of the 80 annual-rebalance
  signals passes (`docs/findings.md`, limitations section, generated from `results/`).
* Of the 11 gross survivors, 4 have a validated cost, 1 (VolumeTrend) has an unvalidated cost (rebuilt
  leg sizes within 5% of the published sizes in 0.5864 of months against the 0.90 required), and 6 have
  no cost series at all (`results/revision_costs_status.csv`). The six are AnnouncementReturn, DivYieldST,
  EarningsSurprise, ExchSwitch, STreversal and Tax.
* So "11 gross survivors, 1 net survivor" overstates the loss: for 6 of the 11 the net test was never
  possible. The net result speaks mainly for monthly-rebalanced signals.
* The spread proxy is an upward-biased estimate of the bid-ask spread only. It excludes price impact,
  commissions and borrow fees. It is not an upper bound on total costs, so net results are neither a
  floor nor a ceiling. Registered H3 reports a median break-even cost of 8.28 bps per unit traded in the
  primary family (`results/h3_summary.csv`), which is the more informative number.
* H4 (cost and decay) is weak and is not a finding. The registered slope is -0.331 (one-sided p 0.048,
  60 signals). With the in-sample mean as a control the slope is -0.150 (t -0.94, p 0.177). On the 22
  validated signals it is -0.035 (p 0.472), and with the control it changes sign to +0.342
  (`results/revision_costs_h4.csv`).
* The signal check and the membership check are different tests. All 22 validated signals match the
  published sign and direction at a one-month lag (`results/revision_costs_signal_summary.csv`), and 21 of
  22 agree on leg membership (`results/revision_costs_membership_summary.csv`). AnalystRevision fails on
  one leg: 446 of 574 long-leg and 464 of 574 short-leg published averages are infinite in the source
  file, so only 128 and 100 months can be compared (`results/revision_costs_membership.csv`).

## 3. Publication and calendar era cannot be separated

Anomaly returns fall after publication. They also fall in calendar time after 2004, for anomalies inside their sample and after publication alike.

* The registered decay is -24.33 bps a month (t -4.76, `results/revision_decay_models.csv`, model 1). It
  becomes -23.08 (t -2.95) with anomaly and month fixed effects (model 3c1).
* The break-year curve is not monotone. A calendar break dummy added to the registered model gives -38.73
  for a break after 1995, -35.00 after 1999, -18.53 after 2000, -14.98 after 2001, +1.60 after 2002,
  +0.37 after 2003, -2.18 after 2004, -4.08 after 2005, -15.54 after 2009 and -18.34 after 2010
  (`results/revision_decay_models.csv`, models 4_Y). With anomaly fixed effects the figures are -43.63
  (1995), +5.45 (2002), +3.55 (2003), -2.76 (2005) and -20.75 (2010) (models 4fe_Y). Quote the full curve, not
  a single year. After a break around 2002 to 2005 the publication coefficient shrinks to near zero and
  loses significance, which says the two explanations are not separated by this data.
* In-sample returns also fall with the calendar. Pooled in-sample mean is 55.30 bps before 1995, 87.70 in
  1995 to 2004 and 34.36 in 2005 to 2014. Post-publication means are 63.81, 59.90, 27.70 and 30.85 over
  the same eras plus 2015 to 2023 (`results/revision_decay_era_means.csv`). Split at the end of 2003 the
  in-sample mean falls from 59.76 to 32.59 and the post-publication mean from 64.04 to 29.59
  (`results/revision_decay_split_2003.csv`).
* Same calendar months, published against not-yet-published anomalies past their sample end: 10.71 bps
  (t 1.06) over 1974 to 2016. Against all not-yet-published anomalies: 0.30 bps (t 0.03). In 1995 to 2004 the
  second comparison is -23.28 (t -2.38) and relative to each anomaly's own in-sample mean -28.04 (t -2.84)
  (`results/revision_decay_same_month.csv`, `results/revision_decay_same_month_relative.csv`). The
  comparison covers 516 months only, because the not-yet-published group runs out.
* Stacked design, 60 months either side of publication with cohort-by-month effects: -12.29 (t -1.74,
  one-sided p 0.041) with controls past their sample end, and -6.82 (t -0.93) with any not-yet-published
  control (`results/revision_decay_stacked.csv`).
* Permutations (1,000 draws each). Shuffling the (sample end, publication year) pairs with both fixed
  effects: 0 of 1,000 draws as negative as -23.08. Shuffling publication years alone with the same fixed
  effects: 23.1% as negative. Both must be quoted together. Each anomaly's own dates matter, but
  publication timing is not shown to matter beyond the end of the original sample
  (`results/revision_decay_permutation_pairs.csv`). 996 of the 1,000 pair draws leave at least one
  anomaly without an in-sample window, so the pairs result is stronger in headline than in construction.
  The earlier years-only shuffle without fixed effects gives 52.2% (`results/revision_decay_permutation.csv`).
* Literature. Chen, Lopez-Lira and Zimmermann (arXiv 2212.10317, version read v7, December 2025) find
  that mined ratios that were never published also lose about half their return after the sample
  (`docs/revision/literature.md`, section 4), so decay alone is weak evidence of a publication effect. Meng
  and Chen (arXiv 2605.23905, version read v2, November 2026) separate vintage from calendar time on the
  same OSAP panel and report no robust evidence of a larger recent loss (section 2). They report 0.30
  (SE 0.14, p 0.030) for a first-minus-last vintage contrast, falling to 0.07 (p 0.689) when vintages are
  defined by sample end. This pack's results sit in the same place.

## 4. The holdout has low power

The registered H5 test of ShortInterest over 24 months had a net mean of 85.19 bps a month, one-sided p
0.212 and a 95% interval of -116.67 to 274.33 (`results/h5_holdout.csv`). Simulated power of the
registered bootstrap at 24 months with ShortInterest's v1 net mean (65.68) and volatility (410.64 bps a
month) is 0.2410, with a size under the null of 0.0650 (`results/revision_costs_power.csv`). The review's
"about 19%" matches the normal approximation, 0.1945 in the same file. About 242 months are needed for
80% power (241.7 exactly, same file). That power assumes the true mean equals the in-sample net mean of a signal picked because it
did well, which is probably too high, so the real power is probably lower. The holdout therefore says
nothing for or against ShortInterest. It
is a single signal and a single window.

## 5. Results lean on small stocks

The original OSAP long-short portfolios are mostly equal-weighted and include the smallest stocks.

* Of the 11 registered survivors, in the five post-registration portfolio files, the number that survive
  within each file is: value-weighted deciles 2 of the 9 testable (2 are missing from that file), size above
  the NYSE 20th percentile 4 of 11, price above $5 6 of 11, NYSE only 4 of 11, forced value weighting 1 of
  11 (`results/revision_tiny_counts.csv`).
* The fair comparison for the value-weighted file uses the same 177 signals in the original file, where 9
  of 9 testable registered survivors pass (`results/revision_tiny_counts.csv`, row `restricted_original`).
  The value-weighted file lacks 31 of the 208 signals (`results/revision_tiny_files.csv`), among them
  DivYieldST and ExchSwitch (`results/revision_tiny_missing.csv`).
* ShortInterest's gross return fails BY in all five alternative files (`results/revision_tiny_survivors.csv`).
* "Not detected" in these files is not the same as "gone". Value weighting may also lower power, because the
  portfolios are more concentrated (this pack did not measure that), and the BY correction runs over a
  smaller family in the value-weighted file (177 signals). Two signals that are not among the
  registered 11 do pass: CPVolSpread in the value-weighted file (BY p 0.040, registered 0.051) and Mom6m in
  the price above $5 file (BY p 0.010, registered 0.172) (`results/revision_tiny_new_survivors.csv`).
* Literature. Chen and Welch (arXiv 2607.06502) report, over about 200 OSAP portfolios, a median of 48 bps
  a month through 2005 on all stocks, 19 post-2005, 26 for non-micro stocks and 7 for both
  (`docs/revision/literature.md`, section 6; first pages only). Scheuch and Voigt (arXiv 2612.01559) find
  that trading costs absorb the premium from microcaps (same section; partly read).
* The decay finding holds in the value-weighted and size-screened files: the registered pooled post-publication
  coefficient is -27.25 (t -4.62) in the value-weighted deciles and -21.32 (t -4.18) with size above the
  NYSE 20th percentile; with both fixed effects -23.50 and -18.61 (`results/revision_tiny_decay.csv`).

## 6. The reference numbers were seen before the checks were built

An earlier review of this repository (author not recorded, `disclosure.md`, item 2) supplied reference numbers for R1 to R6. They were seen before
`docs/revision_plan.md` was written. Each was reproduced from code or reported as not reproducing, and
nothing was tuned, but these checks are not blind, and the choice of which checks to run was shaped by
what the review found. R7 (the alternative portfolio files) was not seen before it was fixed, though its
results have been seen since. The full list is in `methods.md`, section 7.5. Two did not reproduce as
stated: the six-factor survivor count (34 here against 33) and the signal check (see item 2).

## 7. The specification curve was designed with prior knowledge

The R8 grid was written down before it ran, but after most of its separate results (return measure,
sample period, date shift, lags and the alternative portfolio files) were known. Its 1,944 combinations
overlap heavily. It describes sensitivity of the survivor count. It is not a joint test, survival shares
are not probabilities, and the grid does not include net returns, because only 22 signals have validated
costs. The correction in each combination runs over the signals tested there, which is fewer than 208 in
the value-weighted deciles because 31 signals are missing (`results/revision_tiny_files.csv`).

The grid result is summarised in `methods.md`, section 4.6. Two limits matter for reading it. First, 142 of
the 1,944 combinations return no survivor and 61.1% return fewer than 11 (`results/revision_spec_curve_summary.csv`),
so the registered count of 11 is not a robust level that other reasonable choices reproduce. Second, the
count mixes returns that differ in power and in the signals tested, so a lower count in a value-weighted
file is not a count of how many anomalies are gone.

## 8. The survivor count is sensitive to the multiple-testing choice and the estimator

* The count is 11 under BY and Holm, 40 under BH and 8 under Romano-Wolf of 208 (`results/h2_summary.csv`).
* It moves with the return measure: 11 on raw returns, 40 on CAPM alphas and 34 on six-factor alphas
  (`results/revision_survivors_specs.csv`). The six-factor count is unstable: the next four signals have an
  adjusted p of 0.050003 (`results/revision_survivors_by_signal.csv`), and the count is 40, 34 and 28 with 0 lags, the registered rule and 12 lags (`results/revision_spec_curve.csv`).
* It shrinks in recent samples. On raw returns, from 2006-01 it is 4, and from 2014-01 it is 1 (of 207
  tested) (`results/revision_survivors_specs.csv`).
* Shifting publication by 1, 2 and 3 years gives 12, 12 and 10 (of 208, 208 and 204)
  (`results/revision_survivors_specs.csv`). The count is not monotone in the shift.
* The per-anomaly tests are underpowered for modest anomalies. At 120 months and correlation 0.3, the
  simulated BY detection rate is 0.3% for an annual Sharpe ratio of 0.25, 2.2% for 0.5 and 39.3% for 1.0
  (`results/power_prereg.csv`). "No survivor" would mean "no strong survivor". The t test is slightly
  liberal in short samples: it rejects a true null 6.5% of the time at 60 months and 5.5% at 120
  (`results/size_prereg.csv`).
* Placebo control: 3 of 113 placebo signals survive BY (`results/placebo_summary.csv`), where about zero is
  expected. 56 of the 113 are variants of published predictors, so a survivor may carry the predictor's own
  return (`results/exploratory_placebo_groups.csv`). Mixed support at best for the placebo as a clean
  negative control.

## 9. The JKP check has approximations

* Only 4 signals could be mapped from documentation names. DivYieldST is an approximate mapping: the OSAP
  signal is a discretised predicted next-month dividend yield (attributed in the OSAP documentation to
  Litzenberger and Ramaswamy, 1979, not to Hartzmark and Solomon, 2013), while JKP's `div12m_me` is a
  trailing 12-month dividend over market equity. So that result is about a dividend yield, not about the
  OSAP signal (`docs/revision/literature.md`, section 5; Hartzmark and Solomon abstract level only).
* The check met its registered "strong" label, but only 2 of 4 signals pass Holm (EarningsSurprise and
  DivYieldST), STreversal (t 1.34) and Tax (t -0.56) do not, and the gate is a pool of 4
  (`results/v2_i1_signals.csv`, `results/v2_i1_pool.csv`).
* US and ex-US windows end at different dates (2023-12 and 2025-12), weightings differ, and ex-US
  returns move with US returns. I2 is descriptive only and has missing values for two signals
  (`results/v2_i2.csv`).
* The JKP file was opened twice, because the first run crashed in I2 before anything was seen
  (`logs/jkp_access.jsonl`). I1 code was unchanged. JKP may overwrite the file, so this exact vintage may not
  be downloadable again. The attribution "Derived from JKP Global Factor Data (https://jkpfactors.com),
  Jensen, Kelly and Pedersen (2023), CC BY-NC 4.0. Changes: monthly returns summarised into means,
  t-statistics and tests." applies wherever these numbers appear.
* Jacobs and Mueller (2020) say, from the authors' workshop slides (not the paper), that only the US shows a
  strong post-publication decline (`docs/revision/literature.md`, section 3). A non-US anomaly persisting
  is therefore the expected pattern, so it is not strong evidence on its own.

## 10. The literature search has limits

* Some sources were read in full, some in part, some at abstract level only
  (`docs/revision/literature.md`, summary table). Hartzmark and Solomon, Goudarzi and Ringgenberg, and
  both Hasler papers were not read at all or only at abstract level, and Coqueret and Perignon only at
  abstract level. Overlap inside them cannot be ruled out.
* The search used web search, Crossref and arXiv. It did not use SSRN, Google Scholar or Web of Science. A
  person with that access should repeat it before anything is printed.
* The question "how much do conclusions about anomalies depend on researcher choices" is already studied.
  This pack does not claim the question is new (see `summary.md`).
* Muravyev et al. figures are from the May 2023 working paper. The published abstract gives 0.14% and -0.01%
  where the working paper gives 0.15% and -0.02%.

## 11. Main tests use US data only

The registered H1 to H5 tests and all post-registration checks use US OSAP portfolios. The international
check covers 4 signals ex-US with value weights. The pack cannot say whether the pattern holds in other
markets in general.

## 12. The forward test has not run

The registered v2 forward test (F1, up to three looks at 12, 24 and 36 months from 2026-01) needs OSAP
releases that cover 2026 and do not exist yet (due by 2028-06-30). So no registered out-of-sample test
beyond the 24-month holdout is available. Its power is modest: 38% to 46% if the nine-signal pool's true
annual Sharpe ratio is 1.0 (`PREREGISTRATION_v2.md`, section 8; `results/power_v2.csv`).

## 13. Some of the data were opened before the v2 design

The v1 holdout loader returned every predictor's 2024 to 2025 returns to the run script, which aggregated
and reported only ShortInterest. No other signal's holdout returns were printed or inspected, but the v2
forward pool and the descriptive net reports were chosen after H5 was seen
(`PREREGISTRATION_v2.md`, section 1).

## 14. Part 1 is a short case study, and its data are not redistributable

* Part 1 (the momentum repository) is a case study on the point-in-time S&P 500, 2003 to 2023. It is not
  a test of momentum in general. Its backtests need Bloomberg price data that cannot be redistributed, so
  they cannot be rebuilt from the repository, and only the unit tests and the factor files are reproducible
  (momentum repository README).
* The 95% interval for the 12-1 momentum quintile spread in the S&P 500 is -10.49% to +6.78% a year, around a
  mean of -1.86% (`momentum-trading-strategy/results/revision_power.csv`). That is wide enough to include
  both a sizeable premium and a sizeable loss.
* Smallest detectable annual outperformance of the strategy over the S&P 500 proxy at 80% power, 2010 to 2023:
  6.74% a year with a one-sided 5% test and 7.59% a year with a two-sided test (same file). The review's
  7.6% matches the two-sided figure. Fourteen years of data cannot detect an edge smaller than that.
  A realised edge of 1.74% a year (t 0.64) is well inside the noise.
* The US momentum factor, 2003 to 2023, gives 0.13% a year (t 0.04) from Part 1's daily file compounded
  to months, and -0.28% a year (t -0.08) from this repository's monthly French file
  (`results/revision_costs_us_momentum.csv`). Both are close to zero and differ by data vintage.
* Part 1 returns are price returns without dividends (`paper/claims.csv`, caveat on P1-01).

## 15. A cluster of small points

* Registered tests are one-sided. Positive means only are tested for survival, so a signal that earns a
  significantly negative return is not reported as a survivor.
* The permutation draws use the registered sample-end and publication-year pairs from SignalDoc, which
  gives years and not months. The month is fixed by convention (December of the year).
* Fourteen anomalies have fewer than 120 post-publication months and are flagged approximate
  (`results/family_summary.csv`).
* The pack states what was run. Specifications not run (for example ShortInterest signal lags, which need
  stock-level returns) are reported as not done.

## 16. How the checking was done

All code and results were checked by AI review agents under the owner's direction. No independent human
reviewer has checked the code, the numbers or the claims. See `disclosure.md`.
