# Methods

This file describes what was done, in the order it was done, and lists every departure from the
registered plan. It is an evidence pack for a white paper that is drafted elsewhere. It is not the
paper.

Labels used throughout:

* **Registered** means fixed in a committed pre-registration before the data it touches were read
  (`PREREGISTRATION.md` for v1, `PREREGISTRATION_v2.md` for v2). The commit and GitHub Actions times support
  the order. They do not prove the repository was public at the minute v1 was committed (see the status
  header of `PREREGISTRATION.md`).
* **Post-registration** means run after the registered results were known. Nothing post-registration
  replaces or edits a registered result. Registered results stay exactly as they were at tag
  `v1.0.0`.
* **Reference numbers were seen beforehand.** Many post-registration checks reproduce numbers from an
  review of this repository whose author is not recorded (`docs/revision_plan.md`). Those numbers were seen before the checks were written, so those
  checks are not blind. Each is reported as reproduced or not reproduced, and nothing was tuned to match.

Numbers are in basis points (bps) a month unless stated. After each number or group of numbers the
file it comes from is given in backticks. Literature numbers come only from `docs/revision/literature.md`
and the version read is named.

## 1. Data

| Item | Value | Source |
|---|---|---|
| Returns | Open Source Asset Pricing (OSAP), release 2026.10, Hugging Face dataset `OpenSourceAP/CrossSection`, commit `dd1054254c4501776432caa6d7ce5ecd9586f6a9` | `data/manifest.json` |
| Primary file | `Portfolios/Full Sets OP/PredictorPortsFull.parquet`, port `LS`, sha256 `76599d94beab94cc8973d8a126e8efbed98ee79f677738c55b2389f17387ba96`, retrieved 2026-12-25 | `data/manifest.json` |
| Signal metadata | `SignalDoc.csv`, sha256 `0ceb11020c2138c2477b732948beaac2e67ccaad8428753e3a79af2bb5ea0178` | `data/manifest.json` |
| Stock-level signals | `Predictors.parquet`, sha256 `8ed1aae86e820bfe0233dcc49d8bee057e087c64afabd3a15dbe016d96171edd`, used only to rebuild portfolio membership and leg spreads | `data/manifest.json` |
| Placebos | `PlaceboPortsFull.parquet`, sha256 `8dc456ba220c4baf41d087a6997a1706fea8426bdfb1a10e035023828a2e1911` | `data/manifest.json` |
| Alternative portfolio files (post-registration) | five files from the same commit, `Portfolios/Full Sets Alt/`, sha256 pinned below, retrieved 2026-12-27 | `data/manifest.json`, `results/revision_tiny_files.csv` |
| Factors | Kenneth French five factors (2x3) and momentum, monthly, downloaded 2026-12-27, never committed | `data/manifest_french.json` |
| International returns (v2 secondary check) | JKP Global Factor Data, `world_ex_us`, `vw_cap`, monthly, sha256 `66e2ab44e33c1998a9a96125bb3d41d7a85d2c38c600b55baaaf1a747f15d7d0` (zip), member sha256 `6e06d0f3a247719b72509e08f39144c316d2bdbf9138148df40189ef6d80e43e` | `data/manifest_jkp.json` |

The five alternative files, all checked against their pinned sha256 on download
(`results/revision_tiny_files.csv`, column `sha256_matches_manifest`):

| File | Role | sha256 |
|---|---|---|
| `PredictorAltPorts_DecilesVW.parquet` | primary, value-weighted deciles | `95409cb1014d6b20d5ddf0468e98baeb8fec68ef514bef0e777565eb884679a8` |
| `PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet` | primary, size above the NYSE 20th percentile | `fcd2ae4053d7262868f5531be051ab6039161f7422091651116cf4a6990f3734` |
| `PredictorAltPorts_LiqScreen_Price_gt_5.parquet` | secondary, price above $5 | `3fc4d8a4a56cc507859b31da76c39ff2e8cf94d42b5ddada88b158e9b4272a05` |
| `PredictorAltPorts_LiqScreen_NYSEonly.parquet` | secondary, NYSE stocks only | `dcacda8ab441054295fcf2145ac99d64f60fe3ec8aa85d998d9b3fc03bf0580a` |
| `PredictorAltPorts_LiqScreen_VWforce.parquet` | secondary, forced value weighting | `e64df0fc189f1a4f4ce3ba39fdbba2ee83dfce871c6bf60f5660cbc9222158db` |

Licences. OSAP data is CC BY 4.0 (Chen and Zimmermann 2022). JKP data is CC BY-NC 4.0, and every table
that uses it carries the registered line: "Derived from JKP Global Factor Data (https://jkpfactors.com),
Jensen, Kelly and Pedersen (2023), CC BY-NC 4.0. Changes: monthly returns summarised into means,
t-statistics and tests." Vendor data, JKP files and the French files are never committed. Part 1
uses Bloomberg price data that is not redistributable (see `limitations.md`).

The vintage matters. OSAP revises history between releases, so this release is authoritative for every
test. The returns are read through one loader that cuts every month from 2024-01 onward, so no
post-registration check reads a month after 2023-12. The 2024 to 2025 holdout was opened once, for H5
only (section 6).

The commit each number comes from is in `numbers.json`, field `commit`.

## 2. Family, windows and tests

**Family.** The 212 signals labelled `Predictor` in `SignalDoc.csv`. A signal is included in the
post-publication tests if it has at least 60 monthly long-short returns after publication and before
2024. That leaves 208 (`results/family_summary.csv`: `predictors_in_signaldoc` 212, `included_h2` 208).
Of the 208, 14 have fewer than 120 post-publication months and are flagged approximate
(`results/family_summary.csv`). The 113 placebo signals that pass the same rule are run separately as a
negative control and are never mixed into the family (`results/placebo_summary.csv`).

**Windows.** Defined per anomaly from the original paper, following McLean and Pontiff (2016). The
inputs are years, so the month is fixed by convention:

* in-sample: first month to December of the original sample end year;
* post-sample: January after the sample end year to December of the publication year;
* post-publication: January after the publication year to December 2023;
* holdout: 2024-01 to 2025-12, sealed.

If the publication year equals the sample end year, the anomaly has no post-sample months.

**Per-anomaly test.** The mean post-publication monthly long-short return $\bar r$ over $T$ months,
tested one-sided against zero (greater), with a Newey-West standard error and a Student t reference
with $T-1$ degrees of freedom:

$$
t = \frac{\bar r}{\sqrt{\hat\omega^2 / T}}, \qquad
\hat\omega^2 = \hat\gamma_0 + 2\sum_{j=1}^{L}\left(1 - \frac{j}{L+1}\right)\hat\gamma_j, \qquad
L = \left\lfloor 4\,(T/100)^{2/9} \right\rfloor
$$

where $\hat\gamma_j$ is the sample autocovariance at lag $j$ (Bartlett kernel, Newey and West 1987).
The registered setting is `distribution="t"`, `alternative="greater"`, `periods_per_year=12`
(`results/run_settings.csv`, all 16 settings equal their registered values).

**Multiple testing.** With $m$ tests and ordered p-values $p_{(1)} \le \dots \le p_{(m)}$, the
Benjamini and Yekutieli (2001) adjusted p-value is

$$
p^{BY}_{(i)} = \min_{k \ge i}\;\min\!\left(1,\; \frac{m\,c(m)}{k}\,p_{(k)}\right), \qquad
c(m) = \sum_{j=1}^{m}\frac{1}{j}
$$

and an anomaly "survives" if $p^{BY} \le 0.05$ (q = 0.05) and its mean is positive. This holds under any
dependence between anomalies. Benjamini-Hochberg is the same with $c(m)=1$. Holm uses
$p^{Holm}_{(i)} = \max_{k \le i}\min(1, (m-k+1)\,p_{(k)})$. A Romano-Wolf stepdown (stationary block
bootstrap, 10,000 replications, seed 20261225) is a registered secondary
(`results/run_settings.csv`). The correction always runs over the signals actually tested in that
specification, and the number tested is reported with the result.

**Registered H1 to H5.**

| Test | Design |
|---|---|
| H1 decay | pooled regression $r_{it} = a + b_1 PostSample_{it} + b_2 PostPub_{it} + e_{it}$, standard errors clustered by month, one-sided on $b_2$ (McLean and Pontiff 2016) |
| H2 gross survivors | per-anomaly test above, BY at 5% within the 208 |
| H3 net survivors | the same on net returns, 22 signals whose turnover rebuild passed the registered check (primary) and 38 that did not (secondary, unvalidated) |
| H4 cost and decay | cross-signal regression of decay (in-sample mean minus post-publication mean, bps a month) on the average leg half-spread (bps), HC3 standard errors, 60 rebuilt signals |
| H5 holdout | mean net return of the H3 survivors in 2024 to 2025, one-sided stationary block bootstrap, block 3, 10,000 replications |

## 3. Costs, borrow fees and net returns

**Net return.** Gross return minus turnover times cost per unit traded:

$$
r^{net}_t = r^{gross}_t - TO_t \cdot c_t
$$

where $TO_t$ is the two-sided turnover rebuilt from stock-level signals and $c_t$ is half the average
Corwin-Schultz `BidAskSpread` of the traded stocks. The spread is a low-frequency estimate that is
biased up (Chen and Velikov, 2023, as cited in the registration). It is an upward-biased estimate of the
bid-ask spread only. It is not a full cost estimate: it contains no price impact, no commissions and no
borrow fee. So the net results are not a lower bound on net returns either.

**Break-even cost.** $c^{*} = \bar r^{gross} / \overline{TO}$, in bps per unit traded
(`results/h3_net_primary.csv`).

**Validation.** A signal's rebuild counts as validated if the rebuilt leg sizes are within 5% of the
published `Nlong` and `Nshort` in at least 90% of months. 22 signals pass, 38 fail and 121 cannot be
rebuilt (`results/turnover_validation_summary.csv`). Every annual-rebalance signal fails or cannot be
rebuilt.

**Borrow-fee assumption (post-registration, not data).** The data contain no borrow fees. The check
charges an assumed annual fee $f$ on the short leg every month, with the short leg at unit weight:

$$
r^{net,f}_t = r^{net}_t - \frac{f}{12}
$$

The break-even fee is the fee at which the post-publication mean reaches zero, $f^{*} = 12\,\bar r^{net}$
(`results/revision_survivors_shortinterest.csv`, block `break_even`). Fees from 0% to 10% a year in
0.5% steps were run (block `fee_grid`), and the fee at which the test stops rejecting is reported
separately for the 22-signal BY family and as a single test (block `fee_failure`).

## 4. Post-registration checks

### 4.1 Decay: publication or calendar era (R1)

Family and dependent variable as H1. Every model reports coefficient, standard error, t, p and n
(`results/revision_decay_models.csv`).

| Model | Design |
|---|---|
| 1 | registered pooled regression, common intercept |
| 2 | clustering by month, and by month and anomaly |
| 3a, 3b, 3c | anomaly, month, and both fixed effects, each with the two clusterings |
| 4 | model 1 plus a dummy $D_t = 1[t > \text{December of } Y]$, one model for each $Y$ from 1995 to 2010 (16 models) |
| 4fe | the same 16 break dummies with anomaly fixed effects |
| 5 | model 1 plus a linear calendar trend |
| 6 | pooled means by window crossed with era (`results/revision_decay_era_means.csv`) and split at the end of 2003 (`results/revision_decay_split_2003.csv`) |
| 7 | same-month comparison: each month, mean return of published anomalies minus not-yet-published ones, Newey-West t on the monthly difference series (`results/revision_decay_same_month.csv`), and with each return net of its own in-sample mean (`results/revision_decay_same_month_relative.csv`) |
| 8 | permutation of publication years (see below) |
| 8b | permutation of (sample end, publication year) pairs (see below) |
| 9 | stacked design: 60 months either side of publication, matched to controls in the same calendar months, cohort-by-month fixed effects (`results/revision_decay_stacked.csv`) |

**The two permutation tests test different things and must be quoted together.** Both use 1,000 draws
and seed 20261227.

* **Pairs** (`results/revision_decay_permutation_pairs.csv`). The (sample end, publication year) pairs are
  shuffled together across anomalies, and each draw refits the model with anomaly and month fixed
  effects. The share of draws at or below the actual coefficient of -23.08 is 0.0, which is 0 of 1,000
  (+1 corrected p 0.000999).
* **Years only** (same file, the row `diag_years_only_fe_share_at_or_below`). Only the publication years
  are shuffled, with the same two fixed effects. The share at or below the actual coefficient is 0.231.
  So 23.1% of draws are as negative as the actual estimate.
* The earlier years-only shuffle in the pooled model without fixed effects (plan item 8) gives a share
  of 0.522 (`results/revision_decay_permutation.csv`). That is a third, different number. It should not
  be mixed with the 23.1%.

Reading. Each anomaly's own dates matter: no shuffle of the date pairs gives a coefficient as negative as
the actual one. Shuffling the publication year alone, with the sample end held in place, often does. So
publication timing is not shown to matter beyond the end of the original sample. That is a failure to
separate the two, not proof that publication has no effect, and the power of this shuffle was not measured. Caveat for the pairs test:
996 of 1,000 draws leave at least one anomaly without an in-sample window (up to 13 anomalies in a
draw), so the "excluding missing draws" share of 0.0 rests on 4 draws
(`results/revision_decay_permutation_pairs.csv`).

### 4.2 Risk adjustment, recent samples, shifted dates (R2, R4)

Gross test on raw returns, CAPM alpha (Mkt-RF) and six-factor alpha (Mkt-RF, SMB, HML, RMW, CMA and
momentum). Long-short returns are zero-cost, so the risk-free rate is not subtracted. Alphas come from

$$
r_{it} = \alpha_i + \boldsymbol\beta_i^{\prime}\,\mathbf f_t + \varepsilon_{it}
$$

with Newey-West standard errors, tested one-sided on $\alpha_i$. BY at 5% within each measure. The same
measures are run on months from 2006-01 and from 2014-01, and on raw returns with the publication date
shifted by 1, 2 and 3 years (`results/revision_survivors_specs.csv`). Net runs use the 22 primary
signals and the v1 cost rule on raw, CAPM and six-factor returns.

### 4.3 ShortInterest (R3)

Sub-periods (each half of the post-publication window), the borrow-fee grid, Newey-West lags of 0, 2, 4,
8, 12 and 18 (with the registered rule shown beside them), removal of the six highest and the six lowest
net months, and the break-even fee (`results/revision_survivors_shortinterest.csv`,
`results/revision_survivors_nw_lags.csv`). Removing the best months is biased against the signal by
design, so a failure there is expected.

### 4.4 Costs and power (R5, R6)

* H4 with the in-sample mean as a control, and on validated signals only (`results/revision_costs_h4.csv`).
* Cost status of the 11 gross survivors: validated, unvalidated or no cost (`results/revision_costs_status.csv`).
* Signal check, rebuilt leg average signal against the published `signallag`, sign and direction, for the
  22 validated signals (`results/revision_costs_signal_summary.csv`).
* Membership agreement: for each leg, the share of months in which the rebuilt leg's average signal is
  within 5% of the published value, with a one-month lag. A signal agrees if both legs reach 96%
  (`results/revision_costs_membership_summary.csv`).
* Holdout power by simulation: the registered H5 bootstrap, 24 months, block 3, seed 20261227, 2,000
  paths, at ShortInterest's v1 net volatility and a range of true means
  (`results/revision_costs_power.csv`). The months needed for 80% power by normal approximation, and
  simulated power at that length, are in the same file.
* Part 1 (the momentum repository): the 95% interval for the quintile spread and the smallest
  detectable annual outperformance at 80% power, one-sided and two-sided, from
  `momentum-trading-strategy/results/revision_power.csv`; the US momentum factor, 2003 to 2023, from
  `results/revision_costs_us_momentum.csv` and `momentum-trading-strategy/results/revision_momentum_factor.csv`.
  These read only the existing Part 1 results and the French files, never the Bloomberg data in bulk.

### 4.5 Value-weighted and liquidity-screened portfolios (R7)

The five alternative files were fixed in the plan before download, with their sha256 values. The family
is the 208 v1 families. A signal missing from a file is listed as missing and left out of that file's
family, and BY is applied within each file over the signals it has. A registered survivor "survives" in a
file if its own one-sided test rejects under BY at 5% within that file's family. The long-short series
is read with the locked loader, so 2024 onward is cut. Models 1, 3, 4 (the 2001, 2003 and 2005 breaks
and, later, all 16) and 3a are repeated on the primary files
(`results/revision_tiny_decay.csv`). "Not detected" in a value-weighted file is not the same as "gone":
see `limitations.md`.

### 4.6 Specification curve (R8)

Gross post-publication returns of the 208-anomaly family, one-sided tests, 5% level, on the full
product of: return measure (raw, CAPM, six-factor), weighting and universe (original, value-weighted
deciles, size above the NYSE 20th percentile, price above $5, NYSE only, forced value weighting), window
start (publication year +0, +1, +2, +3), sample period (all months, from 2006-01, from 2014-01),
Newey-West lags (0, registered rule, 12) and correction (BY, BH, Holm). That is
$3 \times 6 \times 4 \times 3 \times 3 \times 3 = 1{,}944$ combinations. The combinations overlap
heavily, so the curve describes sensitivity. It is not a joint test, and survival shares are not
probabilities. Net returns are outside the grid because only 22 signals have validated costs.

Results (post-registration, grid fixed before the run and designed with prior knowledge), from
`results/revision_spec_curve_summary.csv`, `results/revision_spec_curve_by_choice.csv`,
`results/revision_spec_curve_by_signal.csv` and the full table `results/revision_spec_curve.csv`:

* The grid has 1,944 combinations. The registered combination (raw returns, original portfolios, no date
  shift, all months, registered lag rule, BY) returns exactly the registered 11 survivors, with the same 11
  names (`results/revision_spec_curve.csv`, the row with `is_registered` true).
* Across the 1,944 combinations the survivor count has a median of 7, quartiles 3 and 18, and a range of 0 to
  85. In 61.1% of combinations the count is below 11, in 2.1% it is exactly 11 and in 36.8% it is above
  11 (`results/revision_spec_curve_summary.csv`). 142 combinations have no survivor at all.
* Restricted to the 648 combinations that use BY, the median is 5 (quartiles 1 and 12.25, range 0 to 44).
  70.8% of those are below 11, 2.0% equal 11 and 27.2% are above (same file).
* The number of signals tested is not always 208. It is 173 to 177 for the value-weighted deciles, 202 to
  207 for size above the NYSE 20th percentile and 203 to 208 for the other files, depending on the
  window start and sample (`results/revision_spec_curve.csv`, column `n_tested`). The correction runs over
  the signals tested in each combination. The number of registered survivors that can be tested is 9 in the
  value-weighted deciles and 11 elsewhere.
* Median survivor count with one choice held at each value, over the combinations that use it
  (`results/revision_spec_curve_by_choice.csv`, block `marginal`):

| Choice | Value (number of combinations) | Median | Quartiles | Range |
|---|---|---|---|---|
| Return measure | raw (648) | 2 | 1 to 5 | 0 to 47 |
| | CAPM alpha (648) | 13 | 6 to 25 | 0 to 84 |
| | six-factor alpha (648) | 10 | 5 to 21 | 0 to 85 |
| Weighting | original (324) | 18.5 | 7 to 32 | 0 to 85 |
| | value-weighted deciles (324) | 6 | 3 to 8 | 0 to 34 |
| | size above NYSE 20th percentile (324) | 6 | 2 to 13 | 0 to 43 |
| | price above $5 (324) | 16 | 7 to 30 | 0 to 73 |
| | NYSE only (324) | 8 | 2 to 17 | 0 to 45 |
| | forced value weighting (324) | 3.5 | 2 to 6 | 0 to 33 |
| Window start | publication year +0, +1, +2, +3 (486 each) | 7, 7, 7, 7.5 | 3 to 18 (2 to 18 for +3) | 0 to 85, 77, 74, 74 |
| Sample | all months (648) | 12.5 | 6 to 25 | 0 to 85 |
| | from 2006-01 (648) | 8 | 3 to 18 | 0 to 69 |
| | from 2014-01 (648) | 4 | 1 to 8 | 0 to 44 |
| Newey-West lags | 0 (648) | 5 | 2 to 16.25 | 0 to 85 |
| | registered rule (648) | 7 | 3 to 17 | 0 to 81 |
| | 12 (648) | 8 | 4 to 19 | 0 to 81 |
| Correction | BY (648) | 5 | 1 to 12.25 | 0 to 44 |
| | BH (648) | 18 | 6 to 33 | 0 to 85 |
| | Holm (648) | 5 | 2 to 10 | 0 to 25 |

* Changing one choice at a time from the registered combination gives (same file, block `one_at_a_time`):
  CAPM 40, six-factor 34, value-weighted deciles 3, size above the NYSE 20th percentile 4, price above $5 7,
  NYSE only 4, forced value weighting 1, date shift of 1, 2 and 3 years 12, 12 and 10, from 2006-01 4, from
  2014-01 1, 0 lags 13, 12 lags 17, BH 40 and Holm 11. The one-at-a-time counts for the five alternative files (3, 4, 7, 4, 1) match
  the BY survivor counts in R7 (`results/revision_tiny_counts.csv`, column `n_by_survivors`), of which 2, 4,
  6, 4 and 1 are among the registered 11.
* Survival by signal (`results/revision_spec_curve_by_signal.csv`). Shares are over the combinations in which
  the signal was tested. Only 3 of 208 signals survive in at least half of their combinations: SmileSlope
  (share 0.728), Mom12mOffSeason (0.525) and AnnouncementReturn (0.513). Mom12mOffSeason is not one of
  the registered 11. No signal survives in 75% or more of its combinations. 65 signals never survive in any
  combination. Registered survivors, share of combinations: SmileSlope 0.728, AnnouncementReturn 0.513,
  DivYieldST 0.449 (tested in 1,620 of 1,944 because the value-weighted deciles lack it), ShortInterest 0.332,
  ExchSwitch 0.308 (1,620 tested), AnalystRevision 0.272, VolumeTrend 0.206, Tax 0.176, dCPVolSpread 0.104,
  EarningsSurprise 0.081 and STreversal 0.042.
* In the combinations, the number of the registered 11 that survive has a median of 2. In 259 combinations
  none survive, and in 42 all 11 do (`results/revision_spec_curve.csv`, column `n_registered_survive`).

Reading. The registered 11 sits near the middle of the distribution of counts but is itself reached by
only 2.1% of combinations. Return measure, correction, weighting and sample period move the count a lot.
The window start and the lag rule move it little. The shares are not probabilities.

## 5. International check (registered secondary, v2)

Four signals mapped to JKP factors by documentation names: STreversal to `ret_1_0`, EarningsSurprise to
`niq_su`, Tax to `pi_nix`, DivYieldST to `div12m_me`. The returns are already signed by JKP, so they are
used as given (`docs/jkp_direction_check.md`). DivYieldST is an approximate match: OSAP's DivYieldST is a
discretised predicted next-month dividend yield (Litzenberger and Ramaswamy 1979 in the OSAP
documentation, per `docs/revision/literature.md`), while `div12m_me` is a trailing 12-month dividend over
market equity.

Order. A gate first: the equal-weighted pool of the 4 signals, over the months where all 4 are inside
their windows, tested one-sided with Newey-West at 5%. Only if it rejects, Holm at 5% over the 4
per-signal tests. I2 is descriptive. Registered label rule: "strong" needs the gate to reject, Holm to
reject at least one signal, and at least 3 of 4 signals with a positive ex-US mean. Results: gate 13.3 bps
a month over 252 months, t 3.21, p 0.00074 (`results/v2_i1_pool.csv`); Holm rejects 2 of 4, EarningsSurprise
(36.4, t 3.58) and DivYieldST (44.3, t 3.69); STreversal (14.4, t 1.34) and Tax (-2.6, t -0.56) do not
(`results/v2_i1_signals.csv`). The label under the registered rule is "strong". Only 2 of 4 signals
pass. Ex-US returns move with US returns, so this is weaker
evidence than 252 months suggest. It says nothing about costs, H4 or the holdout.

Derived from JKP Global Factor Data (https://jkpfactors.com), Jensen, Kelly and Pedersen (2023),
CC BY-NC 4.0. Changes: monthly returns summarised into means, t-statistics and tests.

## 6. The registered design, in order

1. `PREREGISTRATION.md` (v1) was committed on 2026-12-25, before any return was read. Its family was
   fixed from dates and metadata only (git log: `46cdb0f`, 2026-12-25 20:26 UTC).
2. H1 to H4 were run on the in-sample data (through 2023-12) and committed on 2026-12-26 (`95f066d`).
3. The holdout was unlocked once, on 2026-12-26 at 03:01:44 UTC, with code at commit `000dc1d`, for H5 only
   (`logs/holdout_unlocks.jsonl`).
4. v1 was tagged `v1.0.0` on 2026-12-26 at 19:23 UTC. v2 (forward test, international check, empirical Bayes
   check) was tagged `v2-prereg` on 2026-12-26 at 23:39 UTC. The forward test (F1) has not run: it needs an
   OSAP release covering 2026, due by 2028-06-30 under the registration. Nothing in this pack depends on it.
5. The international check ran after `v2-prereg`, at 23:45 and 23:48 UTC the same day
   (`logs/jkp_access.jsonl`).
6. Revision round 1 (this pack) ran from 2026-12-27 on branch `revision-1`. Its plan is `docs/revision_plan.md`.

Registered results used in this pack: H1 coefficient -24.33 bps a month, t -4.76, against an in-sample
mean of 58.94 (`results/h1_decay_pooled.csv`), a decay of 41% of the in-sample mean (decay fraction
0.41277 in the same file). H2: 11 survivors under BY, 40 under BH, 11 under Holm, 8 under Romano-Wolf, of
208 (`results/h2_summary.csv`). H3 primary: 1 survivor of 22, ShortInterest, net mean 65.68 bps a month,
BY p 0.0449 (`results/revision_survivors_net.csv`, which reproduces `results/h3_net_primary.csv`). H4: slope
-0.331, t -1.69, one-sided p 0.048 (`results/h4.csv`). H5: net mean 85.19, one-sided p 0.212, 95% interval
-116.67 to 274.33, from 24 months (`results/h5_holdout.csv`). Placebo control: 3 BY survivors of 113
(`results/placebo_summary.csv`).

## 7. Deviations and departures, all of them

### 7.1 Registered logs

`PREREGISTRATION.md` section 11 (v1), five rows:

1. H3's primary family became the 22 signals whose turnover rebuild passes the 5% and 90% check, with
   the 38 that failed run as a pre-declared secondary. Before any return was read.
2. H4 uses all 60 rebuilt signals, with validation status as a control, and the half-spread is half the
   `BidAskSpread`. Before any return was read.
3. The heteroskedasticity-robust standard errors are HC3. Before any results.
4. OSAP dates are last trading days, and the loader snaps each date to its calendar month end. Before any
   results.
5. The pooled decay regression requires at least 12 in-sample and 12 post-publication months per anomaly
   (`decay_min_obs`). Before any results.

`PREREGISTRATION_v2.md` section 11, three rows:

1. I1 moved from primary to secondary, and the memo's pre-publication window and pooled sign test were
   replaced by the gate-then-Holm order. Before any data.
2. The JKP loader's column names were changed to match the real file (one `n_countries` column). Direction
   checked and `ret` used as given. Before any JKP return was read.
3. **The JKP file was opened twice.** The first I1 and I2 run (2026-12-26 23:45:56 UTC) crashed while reading
   the v1 US table for I2, before anything was printed or written. Two bugs in `run_i2` were fixed (it read
   non-numeric columns, and it treated the US decay coefficients as means). I1 code was unchanged. The
   rerun is logged at 23:48:21 UTC (`logs/jkp_access.jsonl`). This deviation is after the JKP file was
   opened and before any result was seen. `docs/v2_international_findings.md` says so.

### 7.2 What the owner and the reviewer had seen before the v2 design

v1 H5 was seen before v2 was designed. The v1 holdout loader returned the 2024 to 2025 returns of every
predictor to the run script, which aggregated and reported only ShortInterest. No other signal's holdout
returns were printed or inspected. The forward pool and the descriptive net reports were chosen after H5
was seen (`PREREGISTRATION_v2.md`, section 1).

### 7.3 Round 1 departures from the revision plan

All are logged in `docs/revision_plan.md`.

* **Model 1 intercept.** The plan wrote anomaly intercepts. The registered regression has a common
  intercept. The check followed the registered code so that model 1 reproduces
  `results/h1_decay_pooled.csv`. Anomaly fixed effects are model 3a.
* **Stacked controls.** The plan did not say which anomalies are controls. Both choices were run and both
  are reported: not yet published and past sample end, and any not yet published.
* **The misread "lags" item.** The plan's "signal lags of 0 to 18 months" for ShortInterest was a
  misreading. That review meant Newey-West lags. The signal-lag version was not run, because a
  lagged long-short return needs stock-level returns that this repository does not have. Amendment 1 added
  the Newey-West lag table.
* **Module name.** The survivor checks live in `survivor_specs.py`, not `survivors.py`, to avoid hiding an
  exported function. No effect on results.

### 7.4 Timing of the plan

* The plan was written from a shortened version of the owner's brief. Amendment 1 added extra items to R1, R3,
  R5, R6 and R7, and the specification curve. It was committed and pushed before those additions were run, but
  after wave 1 results were already known.
* R1 to R6 and parts of the power work were seen in that review before any run here.
* R7 (the alternative portfolio files) was not seen in the review. Its files, family and decision rule were
  fixed before download. Its main results have been seen since.
* **The R8 grid was fixed after most of the separate results were known.** It was written down before it
  ran, but it was designed with that knowledge. Treat it as a sensitivity map, not a blind test.

### 7.5 Reference numbers: reproduced or not

From `docs/revision_plan.md`, section "How the reference numbers came out".

| Reference (seen) | Here | Status |
|---|---|---|
| Registered decay -24.3 (t -4.76), both fixed effects -23.1 (t -2.95), break after 2003 +0.4, after 2001 -15.0, after 2005 -4.1 | -24.33, -23.08 (t -2.95), +0.37, -14.98, -4.08 (`results/revision_decay_models.csv`) | reproduced |
| BY survivors 11 raw, 40 CAPM | 11 and 40 (`results/revision_survivors_specs.csv`) | reproduced |
| Six-factor BY survivors 33 | 34 (`results/revision_survivors_specs.csv`) | not reproduced, cause not found. The next four signals have an adjusted p of 0.050003 (`results/revision_survivors_by_signal.csv`), and the count is 40, 34 and 28 with 0 lags, the registered rule and 12 lags (`results/revision_spec_curve.csv`) |
| 4 from 2006, 1 from 2014 (raw) | 4 and 1 (same file) | reproduced |
| ShortInterest: BY p 0.396, 0.117, 0.045, 0.026, 0.025, 0.012 by lag; break-even 7.9% and 12.9% | same (`results/revision_survivors_nw_lags.csv`, `results/revision_survivors_shortinterest.csv`) | reproduced |
| ShortInterest CAPM net fails at 4% a year | 4% for the 22-signal BY family, 8.5% as a single test (`results/revision_survivors_shortinterest.csv`) | reproduced for the family, and the single-test figure differs |
| H4 slope from -0.331 to -0.150 (t -0.94) | -0.1503, t -0.936 (`results/revision_costs_h4.csv`) | reproduced |
| Signal check 20 of 22 match | 22 of 22 under the signed convention at lag 1 (`results/revision_costs_signal_summary.csv`), and membership agreement 21 of 22 (`results/revision_costs_membership_summary.csv`) | not reproduced as stated. These are two different checks. AnalystRevision fails the membership check on one leg. ForecastDispersion agrees wherever it can be compared, but 518 of its 575 published short-leg averages are infinite in the source file |
| Cost status 4 validated, 1 unvalidated, 6 no cost | same (`results/revision_costs_status.csv`) | reproduced |
| Holdout power about 19% | 0.1945 by normal approximation and 0.2410 by the registered bootstrap (`results/revision_costs_power.csv`) | the review's figure matches the normal approximation. The simulation gives 24% |
| 80% power needs about 241 months | 241.7, rounded to 242 (`results/revision_costs_power.csv`) | reproduced |
| Part 1: interval about -10% to +7%, detectable 7.6% | -10.49% to 6.78% for the quintile spread. Detectable outperformance over the index 6.74% one-sided and 7.59% two-sided (`momentum-trading-strategy/results/revision_power.csv`) | reproduced. The review's 7.6% matches a two-sided 5% test. The one-sided test used elsewhere in this repository gives 6.7%. Both are reported |
| US momentum 0.13% a year (t 0.04) | 0.1337% from Part 1's daily file compounded to months (t 0.038), but -0.2814% from this repository's monthly French file (t -0.077) (`results/revision_costs_us_momentum.csv`) | reproduced, and the data vintage matters. Both are close to zero |
| 0 of 300 permutations as negative | 0 of 1,000 | reproduced with more draws |

## 8. Software and reproducibility

Code is in `src/csa/` and `scripts/` on branch `revision-1`. Revision code is in `src/csa/revision/` and
`scripts/revision_*.py`. Seeds are fixed (20261225 for registered runs, 20261227 for revision runs).
Registered results can be rebuilt from the pinned OSAP release. Everything depends on the release at the
pinned commit, so a rebuild needs the same files. The JKP file may be overwritten by its owner, and then
that exact vintage cannot be downloaded again (`data/manifest_jkp.json`). Part 1 cannot be rebuilt
without Bloomberg price data.
