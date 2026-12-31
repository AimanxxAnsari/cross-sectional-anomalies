# Text defects: facts and suggested sentences (post-registration)

Written 2026-12-31 by the r2-literature worker. It gives facts and replacement sentences for the old
draft. It drafts no paper section and states no round 2 result. The LaTeX source is not in this repo
and was not looked for, so where each sentence goes is for the writer to find. Times are UTC. Numbers
are bps a month unless stated.

## D5 When the rules were fixed

**Facts** (`git log`; status header of `PREREGISTRATION.md`).

| Event | Commit | Time |
|---|---|---|
| Draft of the registration first added | `3e96021` | 2026-12-25 18:04:37 |
| Registration tied to the code | `a3bfa44` | 2026-12-25 18:18:49 |
| Version with the design decisions recorded | `bca9e50` | 2026-12-25 20:04:30 |
| GitHub Actions run on its push (`part2-foundation`; on `main` 20:16:51) | run 51840826416 | 2026-12-25 20:05:11 |
| Last decisions logged (H3 family, H4 sample; the commit message says before any return was read) | `8bfc298` | 2026-12-26 02:24:35 |
| First registered result commit | `95f066d` | 2026-12-26 02:33:01 |

The header calls `bca9e50` "the first version". Git shows earlier drafts, so do not repeat "first
version" without saying "first decided version". The header is frozen, so this is only noted.

**Use "before any results were committed", not "before any return was read".** The Actions logs do not
prove the repository was public at those minutes.

**Sentence.** "The rules were committed before any results were committed: the registration on
25 December 2026 at 20:04 UTC (commit bca9e50) and the first registered results on 26 December at
02:33 UTC (commit 95f066d). Two choices, the main net-of-cost family and the sample for the cost-decay
test, were logged at 02:24 UTC (commit 8bfc298), before those results. The repository is public now, but the public timestamp of the
registration is not independently shown."

## D6 External review

**Facts.** `docs/revision_plan.md` (lines 22 to 24, and "What was already seen"): reference numbers
came from an external review of the repository and were seen before the plan was written. It covered
decay (R1), risk adjustment (R2), ShortInterest (R3), recent samples (R4), costs (R5) and parts of
power (R6). It did not cover the value-weighted and screened portfolios (R7). Most reproduced; the
six-factor survivor count (34 against 33) and the signal check (two different checks) did not, as
stated (`paper/pack/methods.md`, section 7.5). The split at the end of 2003 also came from it
(`docs/findings.md`, H1 checks). Who or what did the review: **[MISSING]**.

**Sentence.** "Many of the later checks reproduce numbers from an external review of the repository
that we had seen beforehand, so they are not blind; who or what carried out that review is not
recorded."

## D15 International test

**Facts.** Sources: `docs/v2_international_findings.md`, `results/v2_i1_pool.csv`,
`results/v2_i1_signals.csv`. The JKP file was not opened. Region: world excluding the US
(`world_ex_us`). Weighting: capped value weights (`vw_cap`). Months to December 2025. Returns are
gross: the test says nothing about net returns. The signals are mapped by name and documentation, and
DivYieldST (`div12m_me`) is only an approximate match. These are ex-US months, separate from the US
holdout.

| Signal | Window | Months | Mean | Newey-West t | Holm p | Rejects |
|---|---|---|---|---|---|---|
| EarningsSurprise | 2000-05 to 2025-12 | 306 | 36.4 | 3.58 | 0.0006 | yes |
| DivYieldST (approximate) | 1986-12 to 2025-12 | 469 | 44.3 | 3.69 | 0.0005 | yes |
| STreversal | 1991-01 to 2025-12 | 420 | 14.4 | 1.34 | 0.181 | no |
| Tax | 2005-01 to 2025-12 | 252 | -2.6 | -0.56 | 0.712 | no |

Equal-weighted pool of the four over 252 common months: 13.3, t 3.21, one-sided p 0.0007.

**Sentence.** "Outside the US (JKP world ex US, capped value weights, gross returns, months to
December 2025), the pool of the four mapped signals earned 13.3 bps a month (t = 3.21), but only two
passed the Holm correction: EarningsSurprise (36.4, t = 3.58) and DivYieldST (44.3, t = 3.69, an
approximate match); STreversal (14.4, t = 1.34) and Tax (-2.6, t = -0.56) did not."

The table and text need the line required by the data licence: "Derived from JKP Global Factor Data
(https://jkpfactors.com), Jensen, Kelly and Pedersen (2023), CC BY-NC 4.0. Changes: monthly returns
summarised into means, t-statistics and tests."

## D21 "In-sample estimate" in the holdout section

**Facts.** 65.68 is ShortInterest's **post-publication net mean**, January 2002 to December 2023,
264 months (`results/h3_net_primary.csv`, row ShortInterest). "In-sample" there means "before the
holdout", which clashes with the paper's use of in-sample for the original study's window. The
holdout mean is 85.19, p 0.212, 95% interval -116.67 to 274.33, 24 months
(`results/h5_holdout.csv`). The same wording is in the generated `docs/findings.md` (H5, lines 393
and 397), which comes from `scripts/write_findings.py`; neither file is mine to edit.

**Sentence.** "The holdout mean of 85.19 bps is above ShortInterest's 2002 to 2023 post-publication
net mean of 65.68 bps, but its 95% interval, -116.67 to 274.33, is very wide."

## D22 Figure 3 panel C

**Facts.** Which figure the old draft numbers 3 is **[MISSING]** here. In `paper/pack/figures`,
`fig3_spec_curve` has two panels and no letters. The only figure with a panel C is
`fig6_permutations`: publication years only shuffled, pooled model without fixed effects. Its actual
coefficient is -24.33 and 52.2% of 1,000 draws are at or below it (`docs/findings.md`;
`results/revision_decay_permutation.csv`; panel order in `scripts/build_pack_figures.py`).

**Sentence, if the draft's Figure 3 is the permutation figure.** "Panel C shuffles publication years
in the pooled model without fixed effects: 52.2% of 1,000 draws give a coefficient at least as
negative as the actual -24.33, so in this model the true publication years do no better than
shuffled ones." Otherwise drop the panel.

## C2 Do not write "removes the effect" where the interval is wide

**Facts.** The phrase is not in the repo's markdown that I searched; it must be in the draft. The case
it is most likely to describe is the calendar break (`results/revision_decay_models.csv`):

| Model | Post-publication coefficient | Standard error | 95% interval (1.96 SE, my arithmetic) |
|---|---|---|---|
| Break after 2002, common intercept | 1.60 | 9.06 | about -16 to 19 |
| Break after 2002, anomaly fixed effects | 5.45 | 11.42 | about -17 to 28 |

An interval reaching -16 or -17 still allows a fall that is large next to the registered -24.33.

**Sentence.** "With a break after 2002 the post-publication coefficient is 1.6 bps (standard error
9.1); the estimate is near zero, but the interval, about -16 to 19 bps, does not rule out a sizeable
fall."

## C8 Chen and Velikov's 4 bps

**Facts** (`docs/literature.md`, section 5, JFQA 58(3), abstract and Table 2, p. 978). 4 bps is
Panel B: net, post-publication and post-2005, with each anomaly's trading rule chosen from
cost-mitigated versions **on in-sample net returns**. The original implementations give -5 in the
same window.

**Sentence.** "Chen and Velikov (2023) put the average anomaly's net return at about 4 bps a month
after publication and after 2005, assuming trading designed to reduce costs; with the original
portfolio rules their figure is -5 bps."

## Missing details to add

### The four excluded predictors

**Facts** (`results/family_exclusions.csv`; rule in `PREREGISTRATION.md` section 3: at least 60
post-publication months before 2024). Authors and years from `data/raw/SignalDoc.csv`.

| Signal | Original paper (as SignalDoc records it) | Post-publication months |
|---|---|---|
| Activism1 | Cremers and Nair (2005), JF | 14 |
| Activism2 | Cremers and Nair (2005), JF | 14 |
| Governance | Gompers, Ishii and Metrick (2003), QJE | 38 |
| PatentsRD | Hirshleifer, Hsu and Li (2013), JFE (the file spells it "Hirschleifer") | 0 |

**Sentence.** "Of 212 predictors, four (Activism1, Activism2, Governance and PatentsRD) are excluded
because they have fewer than 60 post-publication months before 2024 (14, 14, 38 and 0), leaving 208."

### One-sided tests and the t reference

**Facts** (`PREREGISTRATION.md` sections 6 and 8; `src/csa/registered.py`; `src/csa/pipeline.py`).

* H2 and H3: per-anomaly Newey-West t, lags floor(4 (T/100)^(2/9)), one-sided (mean above zero),
  Student t with T - 1 degrees of freedom. BY at q = 0.05.
* H1: pooled regression clustered by month, one-sided (below zero), t with 1,175 degrees of freedom
  (1,176 month clusters minus one; `results/h1_decay_pooled.csv`).
* H4: HC3 errors, one-sided (slope below zero), t on the residual degrees of freedom.
* H5: one-sided block bootstrap, not a t reference.
* Size under a true null at a nominal 5% with the t reference: 6.9% at 24 months, 6.5% at 60, 5.5% at
  120, 5.2% at 240 (`results/size_prereg.csv`).

**Sentence.** "All registered tests are one-sided; Newey-West t-statistics are compared with a Student
t distribution with T - 1 degrees of freedom, which in simulation still rejects a true null somewhat
more than 5% of the time in short samples (6.9% at 24 months, 5.5% at 120)."

### Bootstrap settings and seeds

| Use | Settings | Seed | Source |
|---|---|---|---|
| Romano-Wolf, H2 and H3 | stationary block bootstrap of whole months, mean block ceil(T^(1/3)), 10,000 replications, one-sided, Newey-West studentised | 20261225 | `src/csa/registered.py`, `src/csa/pipeline.py`, `src/csa/stats/bootstrap.py` |
| Romano-Wolf seed check (exploratory) | same, 10 other seeds | offsets 1 to 10 in the script | `scripts/run_rw_seed_stability.py` |
| H5 holdout | stationary bootstrap, mean block 3, 10,000 replications, one-sided | 20261225 | `results/h5_holdout.csv` |
| H5 size check | block 3, 999 replications, 1,000 simulations | 20261225 | `scripts/power_analysis.py` |
| Holdout power (post-registration) | block 3, 10,000 replications, 2,000 paths | 20261227 | `results/revision_costs_power.csv` |
| Date permutations (post-registration) | 1,000 draws (a shuffle, not a bootstrap) | 20261227 | `results/revision_decay_permutation*.csv` |
| v2 forward test | stationary, mean block 3, 10,000 replications, Newey-West studentised | 20261225 | `PREREGISTRATION_v2.md` section 4 |

EarningsSurprise rejects under Romano-Wolf in 6 of the 10 other seeds
(`results/exploratory_rw_seeds_summary.csv`).

**Sentence.** "Romano-Wolf p-values use a stationary block bootstrap of whole months (mean block length
the cube root of T, rounded up; 10,000 replications; seed 20261225), and the holdout test uses mean
block length 3 with 10,000 replications and the same seed."

### Assumptions behind the 2% power figure

**Facts** (`results/power_prereg.csv`, `scripts/power_analysis.py`, `src/csa/stats/power.py`). The
figure I can match is **2.2%**: the average chance that Benjamini-Yekutieli detects one real anomaly
with an annual Sharpe ratio of 0.5 over 120 months. I am assuming that is the draft's "2%"; check
it. Assumptions: 212 anomalies, 21 with a real effect; returns normal, independent over time, equal
pairwise correlation 0.3; monthly volatility 5%; one-sided Newey-West t with the Student t reference;
q = 0.05; 200 simulations; seed 20261225. The same file shows realised FDR of 2.2% in that row, which
is a different quantity.

**Sentence.** "In a simulation with 212 anomalies of which 21 are real, normally distributed returns
independent over time, a common correlation of 0.3 and 120 months, Benjamini-Yekutieli detects a real
anomaly with an annual Sharpe ratio of 0.5 only about 2% of the time; real returns have fatter tails
and uneven correlation, so this probably overstates power."

The registration (section 8) says these assumptions overstate power.

The other possible source of the draft's figure is `docs/findings.md` (H5): at 24 months a true
annual Sharpe ratio of 1.00 is detected at most 2.5% of the time (same CSV, same assumptions).

### Original papers for the eleven gross survivors

**Facts.** Signals from `results/h2_gross.csv` (BY rejects). Authors, year and journal as recorded in
`data/raw/SignalDoc.csv`. They were **not** checked against the publishers, so check each before adding
it to the bibliography.

| Signal | What it is | Original paper | Original sample | Note |
|---|---|---|---|---|
| AnalystRevision | EPS forecast revision | Hawkins, Chamberlin and Daniel (1984), Financial Analysts Journal | 1975-1980 | |
| AnnouncementReturn | earnings announcement return | Chan, Jegadeesh and Lakonishok (1996), Journal of Finance | 1977-1992 | |
| dCPVolSpread | change in put minus change in call volatility | An, Ang, Bali and Cakici (2014), Journal of Finance | 1996-2011 | 97 post-publication months |
| DivYieldST | predicted dividend yield next month | Litzenberger and Ramaswamy (1979), JFE | 1936-1977 | |
| EarningsSurprise | earnings surprise | Foster, Olsen and Shevlin (1984), Accounting Review | 1974-1981 | |
| ExchSwitch | exchange switch | Dharan and Ikenberry (1995), Journal of Finance | 1962-1990 | |
| ShortInterest | short interest | Dechow et al. (2001), JFE | 1976-1993 | |
| SmileSlope | put minus call volatility | Yan (2011), JFE | 1996-2005 | |
| STreversal | short-term reversal | Jegadeesh (1990), Journal of Finance | 1934-1987 | |
| Tax | taxable income to income | Lev and Nissim (2004), Accounting Review | 1973-2000 | |
| VolumeTrend | volume trend | Haugen and Baker (1996), JFE | 1979-1993 | |

**Sentence.** "Table N lists the eleven gross survivors with the paper that first reported each."

### Why the forward test has nine survivors

**Facts** (`PREREGISTRATION_v2.md` section 3; `results/v2_pool_narrow.csv`). The narrow pool is the
eleven v1 BY gross survivors whose data in the 2026.10 release run to December 2025. SmileSlope and
dCPVolSpread end in January 2023, so they are excluded; if a later release restores them they are
reported separately and not added.

**Sentence.** "The forward test uses nine of the eleven survivors: SmileSlope and dCPVolSpread are left
out because their data end in January 2023."
