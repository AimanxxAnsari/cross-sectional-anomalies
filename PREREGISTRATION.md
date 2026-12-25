# Pre-registration (DRAFT, not yet approved or timestamped)

**Status: draft for review.** Nothing in this file is final until it is approved and pushed. The
public commit that adds the approved version is the timestamp. Until then, no anomaly's mean
return, Sharpe ratio or t-statistic has been computed on real data, and the data loader refuses to
return the holdout months.

Items marked **[DECISION]** are open choices for the project owner. Each one states the
recommended option first.

## 1. Question and scope

Which published cross-sectional anomalies still earn a positive return after publication, net of
an estimate of trading costs, once the number of anomalies tested is accounted for, and does
that hold in a sealed holdout period?

**What this adds** (see `docs/feasibility.md`, section 3). Chen and Velikov (2023) already find
that the average anomaly earns about 4 bps a month net of costs after publication. Chen and Welch
(2026) find a median of 7 bps after 2005 among non-micro stocks, without modelling costs. A plain
rerun on newer data would be a replication. This study is framed as a replication and extension
with three parts that are not in those papers:

1. A per-anomaly map of **break-even trading cost**, built only from public data, with the
   error in the cost proxy stated, instead of one net figure at one assumed cost.
2. One **cross-anomaly hypothesis**: post-publication decay is larger for anomalies that are
   cheaper to trade.
3. A **pooled test on a sealed 2024-2025 holdout**, with rules fixed and timestamped here first.

**[DECISION] Scope.** Recommended: the three parts above (feasibility memo options B, C and A
combined). Alternative: a straight replication on the 2026.10 data, labelled as such.

## 2. Data

| Item | Choice |
|---|---|
| Source | Open Source Asset Pricing, October 2026 release (code v2.1.0), Hugging Face dataset `OpenSourceAP/CrossSection`, branch `Data-Release-2026.10`, commit `dd1054254c4501776432caa6d7ce5ecd9586f6a9` |
| Licence | Data CC BY 4.0 (cite Chen and Zimmermann 2022). Code GPL-2.0: not copied or translated here |
| Primary returns | `Portfolios/Full Sets OP/PredictorPortsFull.parquet`, port `LS`, the original-paper construction, monthly, converted from percent to decimals |
| Signal metadata | `SignalDoc.csv`: publication year, original sample start and end years, sign, weighting, quantiles, filters |
| Stock-level signals | `Firm Level Characteristics/Predictors.parquet`, only to rebuild portfolio membership (for turnover) and leg-level spread estimates (section 5) |
| Factors and risk-free rate | Kenneth French data library, downloaded by script, never committed |
| Pinning | Every file is listed in `data/manifest.json` with its sha256 and size; the pipeline refuses to run on a mismatch |

The anomaly signs are fixed by the original papers, not fitted here. Later OSAP releases revise
history; this vintage is authoritative for every test in this document.

## 3. Test family, inclusion and exclusion

* **Family.** The 212 signals labelled `Predictor` in `SignalDoc.csv` (165 "clear", 47 "likely").
  The family size used in every multiple-testing correction is the number that pass the
  inclusion rules below, fixed before any return is computed and written to
  `results/family.csv`.
* **Include** a predictor in the post-publication tests if it has at least 60 monthly
  long-short returns in its post-publication window before January 2024.
* **Signals that end early** (for example the OptionMetrics signals ending December 2022, or
  Governance ending 2007) are tested on the months they have, if they pass the 60-month rule.
  They are excluded from the holdout test, since they have no holdout months. Every exclusion is
  listed with its reason.
* **Net-of-cost tests** need a validated turnover rebuild (section 5). Price, Size and STreversal
  cannot be rebuilt without WRDS and are excluded from net tests only.
* **Placebos.** The 114 `Placebo` signals are run through the same pipeline as a negative control,
  reported separately and never mixed into the family.

## 4. Windows, defined per anomaly from its paper

`SignalDoc.csv` gives years, not months, so (following McLean and Pontiff 2016):

* **In-sample:** from the first available month to December of the original sample end year.
* **Post-sample:** January after the sample end year to December of the publication year.
* **Post-publication:** January after the publication year to December 2023.
* **Holdout:** January 2024 to December 2025, sealed (section 9).

Months after December 2025 are never used. In code, `csa.stats.windows_from_years` turns the two
years into a sample-end date of 31 December of the sample end year and a publication date of 31
December of the publication year, which `csa.stats.estimate_decay` reads with the conventions
above. If the publication year equals the sample end year, the anomaly has no post-sample months.
It stays in the family, and its post-sample term is simply absent.

## 5. Trading costs

No cost number is invented. The release has no turnover or spread data (feasibility memo, section 2).

1. **Turnover.** Rebuilt from the stock-level signals and the portfolio rules in `SignalDoc.csv`,
   with code written from scratch, as the month-to-month change in equal-weighted leg membership.
   **Validation:** a signal's rebuild is accepted only if the rebuilt leg sizes are within 5% of
   the published `Nlong` and `Nshort` in at least 90% of months. Signals that fail are excluded
   from the net tests and listed. Value-weighted signals need market caps, which are not
   public. They get turnover only if a public weight proxy is approved later, as a logged
   deviation. Otherwise they are excluded from net tests.
2. **Cost per unit traded.** Half the average `BidAskSpread` (the public Corwin-Schultz estimate in
   the release) of the stocks in the two legs, month by month. Chen and Velikov (2023) report that
   such low-frequency estimates are biased up by 25 to 50 bps after 2003, so this is treated as
   an **upper bound** on costs.
3. **Break-even cost** for each anomaly: c* = mean gross post-publication return divided by mean
   two-sided turnover, in bps per unit traded. This is reported for every anomaly with a valid
   turnover rebuild, whatever the cost proxy says.
4. **Net return** = gross return minus turnover times the cost in point 2.

Rebuilding turnover and spreads uses signals and portfolio membership, not returns, so it may be
built before this document is approved. `Nlong` and `Nshort` sit in the same file as the returns,
so they are read with a column projection (`csa.data.read_ports_meta`) that never loads the return
column.

**[DECISION] Costs.** Recommended: the method above. Alternatives: (a) break-even cost only, with
no net test; (b) ask Andrew Chen whether his public low-frequency spread file is still available
(this means contacting a person, so only the owner can approve it); (c) TAQ spreads, if a WRDS
account is available.

## 6. Hypotheses and the primary specification

Primary specification for every test: OSAP original-paper long-short portfolios, monthly
returns, Newey-West standard errors with lags floor(4 (T/100)^(2/9)), `periods_per_year = 12`.
Every test is one-sided in the direction stated (`alternative="greater"` or `"less"` in the code).
All settings in this document that the code needs (direction, `distribution="t"`, q, the minimum
window, bootstrap replications, block length, seed and holdout months) are pinned in
`csa.registered.REGISTERED`, and every pipeline step reads them from there.
The reference distribution for Newey-West t-statistics is fixed in section 8 from the size
simulation, before any real data is used.

| | Hypothesis | Test | Evidence against |
|---|---|---|---|
| H1 | Returns decay after publication | Pooled regression of monthly returns on post-sample and post-publication dummies, standard errors clustered by month (McLean and Pontiff 2016) | Post-publication coefficient not negative at the 5% level, one-sided |
| H2 | Some anomalies still earn positive gross returns after publication | Per-anomaly Newey-West t-test of the post-publication mean, one-sided, then the multiple-testing corrections in section 7 | No anomaly survives the primary correction |
| H3 | Some anomalies still earn positive returns net of costs | As H2, on net returns (section 5) | No anomaly survives net of costs |
| H4 | Decay is larger for cheaper-to-trade anomalies | Cross-anomaly regression of decay (in-sample mean minus post-publication mean, in bps per month, so no division by a small mean) on the anomaly's average leg half-spread (the mean over its in-sample months of the average half `BidAskSpread` of the stocks in its two legs), with heteroskedasticity-robust standard errors | Slope on spread not negative at the 5% level, one-sided (cheaper anomalies should decay more) |
| H5 | Survivors keep a positive return in the holdout | Mean net return in 2024-2025 of an equal-weighted portfolio of the H3 survivors, one-sided stationary block bootstrap (`csa.stats.pooled_mean_bootstrap`, mean block length 3 months, 10,000 replications) | Pooled holdout mean not above zero at the 5% level |

**Primary metric:** the post-publication mean monthly long-short return, gross (H2) and net (H3),
in bps per month.

**Definition of "survives".** An anomaly survives if its post-publication mean net return is
positive with a Benjamini-Yekutieli adjusted one-sided p-value below 0.05, within the H3 family.
"Survives gross" uses the same rule on gross returns within the H2 family. If H3 has no
survivors, H5 is run on the H2 survivors and labelled as gross. If H2 has none either, H5 is run on
an equal-weighted portfolio of every included predictor (the average anomaly) and labelled as such.

## 7. Multiple testing

* **Primary:** Benjamini-Yekutieli FDR at q = 0.05. It is valid under any dependence between
  anomalies, which matters because many anomalies are strongly correlated.
* **Secondary:** Benjamini-Hochberg at q = 0.05, and a Romano-Wolf stepdown with a stationary
  block bootstrap (mean block length ceil(T^(1/3)), 10,000 replications, seed fixed in config)
  that resamples whole months across all anomalies at once, so it keeps their correlation. It is
  one-sided (signed max-t) and studentised with the same Newey-West standard errors as the
  primary test. Holm
  is reported for reference.
* **Family size:** the count in `results/family.csv` (section 3), separately for H2 and H3.
* **Sharpe-ratio screens:** the deflated Sharpe ratio is reported for the best anomaly by
  post-publication Sharpe, with the number of trials set to the family size.

**[DECISION] Primary correction.** Recommended: Benjamini-Yekutieli, since it holds under any
dependence. Alternative: Benjamini-Hochberg, which has more power but is only guaranteed under
positive dependence.

## 8. Power analysis (from simulation, before any real data)

Power is simulated with `csa.stats.simulate_power` on synthetic returns that match the design:
the real family size, post-publication lengths of 120 and 240 months, a range of annual Sharpe
ratios and cross-anomaly correlations, and the holdout length of 24 months. The table goes in
`results/power_prereg.csv`, written by `scripts/power_analysis.py`, and is summarised here once
it exists. The simulation assumes normal, equally correlated returns, so it overstates power.

**Reference distribution.** Newey-West t-statistics are compared with a Student t on T - 1
degrees of freedom, one-sided. `results/size_prereg.csv` (20,000 pure-noise series per row) shows
how often this test rejects a true null at a nominal 5%:

| Months | Newey-West lags | Normal reference | Student t reference |
|---|---|---|---|
| 24 | 2 | 7.6% | 6.9% |
| 60 | 3 | 6.8% | 6.5% |
| 120 | 4 | 5.7% | 5.5% |
| 240 | 4 | 5.3% | 5.2% |

The t reference is used because it is closer to nominal. The test is still somewhat liberal below
about 120 months, which is stated next to every result for an anomaly with a short window. The
pooled block bootstrap used for H5 (block length 3) rejects a true null 6.9% of the time at 24
months and 6.7% at 60 months (same file, 1,000 simulations each, standard error about 0.8
points), so a holdout p-value just under 0.05 is weak evidence and is reported as such.

**Power and false discoveries** (`results/power_prereg.csv`: family of 212 with 21 real effects,
correlation 0.3, 200 simulations, the registered one-sided t test). Chance of detecting one real
anomaly, and the realised false discovery rate (FDR), at q = 0.05:

| Months | Annual Sharpe 0.25 | 0.5 | 1.0 | Realised FDR (BY) | Realised FDR (BH) |
|---|---|---|---|---|---|
| 24, BY | 0.00 | 0.00 | 0.03 | 0.06 | 0.13 to 0.17 |
| 120, BY | 0.00 | 0.02 | 0.39 | 0.02 | 0.05 to 0.08 |
| 240, BY | 0.01 | 0.09 | 0.88 | 0.01 | 0.04 to 0.05 |
| 240, BH | 0.03 | 0.23 | 0.96 | | |

What this means:

* The per-anomaly tests can only find anomalies with post-publication Sharpe ratios near 1. A null
  result in H2 and H3 means "no strong survivor", not "no survivor".
* Benjamini-Yekutieli keeps the false discovery rate at or below 5% from 120 months up, which
  supports it as the primary correction. Benjamini-Hochberg runs above 5% at short windows.
* At 24 months nothing works per anomaly, so H5 is a single pooled test and makes no claim about
  any single anomaly in the holdout.
* These simulations use normal, equally correlated returns, so real power is lower and real size
  distortion is larger.

**[DECISION] Minimum window.** Recommended: keep the 60-month minimum for H2 and H3, and flag
results for windows under 120 months as approximate. Alternative: raise the minimum to 120 months,
which removes the size problem but drops most anomalies published after about 2013.

## 9. Holdout

* January 2024 to December 2025. The loader in `csa.data.holdout` refuses these months unless it
  is called through a separate function that requires a written reason and writes an
  append-only log entry first. The entry records the time, the reason, the git commit and
  whether the working tree was clean, the sha256 of the file read, and the months returned. It
  refuses if the file has no holdout months.
* **The seal is procedural, not cryptographic.** The data is public, and 2024-2025 is in the
  2026.10 release, so anyone could look. This project's guarantee is the order of commits: this
  document, then the in-sample results, then a separately approved unlock.
* The holdout is used once, for H5, after the H1-H4 results are committed.

**[DECISION] Unlock log.** Recommended: commit `logs/holdout_unlocks.jsonl` in the same commit as
the H5 results, so the unlock is public. Alternative: keep it local and publish only its hash.

**[DECISION] Holdout.** Recommended: keep January 2024 to December 2025 as above. Alternative from
the feasibility memo: also register a truly blind forward test on calendar 2026, to be scored
when the next OSAP release appears (expected around October 2027, not promised).

## 10. What is reported whatever the outcome

Every hypothesis result, including nulls. The full per-anomaly table: gross and net post-publication
means, turnover, break-even cost, and raw and adjusted p-values. The placebo results. Every
exclusion with its reason. All results are written by code to `results/`.

## 11. Deviations log

Any change to this document after the timestamped commit is recorded here, with the date, the
change, the reason, and whether it was made before or after seeing any related result.

| Date | Section | Change | Reason | Before or after results |
|---|---|---|---|---|
