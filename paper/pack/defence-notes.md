# Defence notes: the 15 hardest questions

For study. Each answer has the same shape: a short answer first, then the reasoning, then the number
with its source file, then what to concede. Numbers are in bps a month unless stated. "Registered"
means fixed before the data were read. "Post-registration" means run after the registered results were
known. After each number the source file is given in backticks.

The one rule for all of them: say what the data show, say what they do not show, and do not defend a
claim the numbers do not support.

---

## 1. "Isn't this question already answered? How much do anomaly conclusions depend on researcher choices?"

**Short answer.** Yes, as a general question. This work does not claim it is new.

**Reasoning.** Scheuch and Voigt (arXiv 2612.01559) run 23,040 specifications of each of 170
characteristics (version read in part, first six PDF pages). Chen and Welch (arXiv 2607.06502) compare
sample period and universe on about 200 OSAP portfolios (first pages only). Others cover narrower
versions: Coqueret and Perignon, Walter, Weber and Weiss, Soebhag, van Vliet and Verwijmeren, Meng and
Chen (`docs/revision/literature.md`, section 6). What may be left is narrower: a pre-registered test of
post-publication survival, and how its verdict moves when the pre-listed choices change (1,944
combinations), when the era changes, when portfolios are value-weighted, and when costs and borrow fees
are added.

**Number.** The registered rule gives 11 survivors of 208 under BY (`results/h2_summary.csv`).

**Concede.** The search for prior work used web search, Crossref and arXiv, not SSRN, Google Scholar or
Web of Science. Several of these papers were not read in full. Someone with that access should repeat the
search. The grid is a robustness report, not a new method.

---

## 2. "Is the decay caused by publication, or is it just that returns fell for everyone?"

**Short answer.** This data cannot tell the two apart cleanly. Both look present.

**Reasoning.** The registered post-publication coefficient is large and survives fixed effects. But a
calendar break dummy removes it: for breaks after 2002, 2003 and 2004 the post-publication coefficient is
near zero. In-sample returns also fall with the calendar. Comparisons in the same calendar months are mixed: over all
months published and not-yet-published anomalies earn about the same, but in 1995 to 2004 the published ones
earn less. Publication timing is not shown to matter beyond the sample end (see question 3).

**Numbers.**

* Registered coefficient -24.33 (t -4.76), anomaly and month fixed effects -23.08 (t -2.95)
  (`results/revision_decay_models.csv`, models 1 and 3c1).
* With a break dummy: -38.73 (break after 1995), -14.98 (2001), +1.60 (2002), +0.37 (2003), -4.08 (2005),
  -18.34 (2010) (models 4_Y). The curve is not monotone, so never quote 2003 alone.
* Pooled in-sample mean: 55.30 (before 1995), 87.70 (1995 to 2004), 34.36 (2005 to 2014)
  (`results/revision_decay_era_means.csv`).
* Same calendar months, published minus all not-yet-published: 0.30 (t 0.03) over 516 months, but -23.28
  (t -2.38) in 1995 to 2004 (`results/revision_decay_same_month.csv`).
* Stacked design: -12.29 (t -1.74) with one control group and -6.82 (t -0.93) with the other
  (`results/revision_decay_stacked.csv`).

**Concede.** Publication effects are not ruled out. A date break is not a cause either, and the break
year is chosen by looking. Meng and Chen (2026, arXiv v2) reach a similar place with another design.

---

## 3. "You report two permutation tests with opposite answers. Which one is right?"

**Short answer.** Both. They test different things, and they must be quoted together.

**Reasoning.** In the first, each anomaly's pair of dates (sample end and publication year) is moved to
another anomaly together. In the second, only the publication years are moved, and the sample end stays.
Both refit the model with anomaly and month fixed effects. If shuffling the pair destroys the result, the
anomaly's own dates matter. If shuffling only the year does not, then the data do not
show that the year matters beyond the end of the original sample. That is not proof that it does not matter.

**Numbers.** Pairs shuffled: 0 of 1,000 draws as negative as -23.08, +1 corrected p 0.000999
(`results/revision_decay_permutation_pairs.csv`). Years only, same fixed effects: 23.1% of draws as
negative (same file, row `diag_years_only_fe_share_at_or_below`). Years only, pooled model without fixed
effects: 52.2% (`results/revision_decay_permutation.csv`). That last one is a third, different test.

**Concede.** 996 of the 1,000 pair draws leave at least one anomaly without an in-sample window, up to 13,
so the "excluding missing draws" share of 0.0 rests on 4 draws. The 0 of 1,000 is a weaker proof than it
looks. The dates are also years only, with the month set to December by rule, so every window edge can be off
by months, and both shuffles inherit that.

---

## 4. "11 survivors depends on a choice of correction. Why should I believe it?"

**Short answer.** It is the registered rule, chosen before the data. The count does move with the
correction, and that is part of the finding.

**Reasoning.** BY is valid under any dependence between anomalies, which matters because many are
correlated. BH is less strict. A placebo control gives a rough idea of false discoveries.

**Numbers.** 11 under BY and Holm, 40 under BH, 8 under Romano-Wolf, of 208 (`results/h2_summary.csv`);
72 have an uncorrected one-sided p below 0.05 (same file). 3 of 113 placebo signals survive BY
(`results/placebo_summary.csv`), and 56 of the 113 are variants of published predictors, so some of that
may be real predictor return (`results/exploratory_placebo_groups.csv`).

**Concede.** Nothing in the data proves any single survivor is real. The 11 are the signals that pass the
registered rule, and nothing more.

---

## 5. "ShortInterest is your net survivor. Does it survive borrow costs?"

**Short answer.** Not on the raw net test, once even a small fee (about 0.08% a year) is charged. The effect size is large, though, and
the CAPM result is stronger.

**Reasoning.** The registered net test is 22 signals, BY. ShortInterest passes only narrowly. The data
contain no borrow fees, so the fee is an assumption.

**Numbers.** Net mean 65.68 (t 3.30), BY p 0.0449 (`results/revision_survivors_net.csv`). The raw net
test stops rejecting in the 22-signal BY family at an assumed fee of about 0.08% a year, because the
adjusted p is already 0.0449; the mean only reaches zero at 7.9% a year (break-even)
(`results/revision_survivors_shortinterest.csv`). Net CAPM alpha 107.30 (t 4.64); the test stops rejecting at
4% a year in the 22-signal BY family and at 8.5% as a single test; break-even 12.9%. With 4 Newey-West lags
(the registered rule) the BY p is 0.045; with 0 lags 0.396, with 2 lags 0.117 and with 18 lags 0.012
(`results/revision_survivors_nw_lags.csv`). Dropping its six best months leaves net raw 44.28 (BY p 0.752,
fails) and net CAPM 91.95 (passes), and dropping the six worst leaves 92.87 (`results/revision_survivors_shortinterest.csv`).
Muravyev, Pearson and Pollet (working paper, May 2023) put the short leg's typical fee for this signal at
4.20% a year (Appendix Table 1, printed p. 56).

**Concede.** The raw net survival is fragile. Its gross return also fails BY in all five value-weighted and liquidity-screened files (`results/revision_tiny_survivors.csv`). Do not claim it survives or fails in practice. Do not
present 7.9% against 4.20% as a replication, because they measure different things.

---

## 6. "Your costs cover 22 signals of 208. What do the others tell us?"

**Short answer.** Nothing about net returns. The net test was not possible for most of the family.

**Reasoning.** The turnover rebuild needs stock-level signals and portfolio rules. 22 pass the registered
check, 38 fail, 121 cannot be rebuilt. Of the 11 gross survivors, 4 have a validated cost, 1 an
unvalidated cost and 6 none.

**Numbers.** 22, 38 and 121 (`results/turnover_validation_summary.csv`). 4, 1 and 6
(`results/revision_costs_status.csv`; the unvalidated one, VolumeTrend, matched 0.5864 of months against
0.90 needed). Primary net family: 3 of 22 have a positive net mean, and the median break-even cost is
8.28 bps per unit traded (`results/h3_summary.csv`). The cost is half the low-frequency spread, which is an
upward-biased estimate of the bid-ask spread only. It contains no price impact or borrowing.

**Concede.** The net result speaks for monthly-rebalanced signals only. "1 net survivor of 22" does not mean
"1 of 208". The proxy is not an upper bound on total cost, so net results are neither a floor nor a ceiling.
The average net mean here is -74.35, far below the -1 to -7 that Chen and Velikov (2023) report for original
implementations (`docs/literature.md`, section on their Table 2). Two reasons are likely: these 22 signals all
rebalance monthly, and low-frequency spreads are biased up. With spreads halved the average is still -22.67, and
ShortInterest is still the only survivor (`results/exploratory_cost_sensitivity.csv`, exploratory).
H3 was labelled "weak" in the registered write-up.

---

## 7. "Anomalies are small-stock effects. Do they survive with value weights?"

**Short answer.** Fewer do. "Not detected" is not "gone", and the result depends on which file.

**Reasoning.** Five alternative OSAP files were fixed before download. A registered survivor "survives" in
a file if it passes BY inside that file's own family. The value-weighted file lacks 31 signals, so the fair
comparison restricts the original file to the same 177.

**Numbers.** Registered survivors passing in each file: value-weighted deciles 2 of the 9 testable, size
above the NYSE 20th percentile 4 of 11, price above $5 6 of 11, NYSE only 4 of 11, forced value weighting
1 of 11. In the original file restricted to the 177 signals, 9 of 9 testable pass
(`results/revision_tiny_counts.csv`). Two signals outside the registered 11 pass: CPVolSpread (BY p 0.040)
and Mom6m (BY p 0.010) (`results/revision_tiny_new_survivors.csv`). Decay in the value-weighted file is
-27.25 (t -4.62) (`results/revision_tiny_decay.csv`).

**Concede.** The reliance on small stocks is real for most survivors. These tests may have less power in a
file with smaller means (this pack did not measure that), so a lower count is not an estimate of how many
are gone. Literature: Chen and Welch report 48 bps a month through 2005 on all
stocks and 7 bps post-2005 among non-micro stocks (first pages only).

---

## 8. "The holdout failed. Doesn't that kill ShortInterest?"

**Short answer.** No. The test could not have said either way.

**Reasoning.** H5 is one signal over 24 months. Its power at the v1 net mean is low.

**Numbers.** Holdout net mean 85.19, one-sided p 0.212, 95% interval -116.67 to 274.33
(`results/h5_holdout.csv`). Simulated power of the registered bootstrap is 0.2410 at the v1 net mean (65.68)
and volatility (410.64), against a size of 0.0650 under the null; 0.1945 by normal approximation. The
review's "about 19%" matches the second. About 242 months are needed for 80% power
(`results/revision_costs_power.csv`).

**Concede.** The 24% assumes the true mean equals the in-sample net mean of a selected winner, so real power
is probably lower. The point estimate was higher than the in-sample mean, and noisy. "Not supported" in the
registered write-up means "not shown", not "shown false". A registered forward test exists but has not run
(`PREREGISTRATION_v2.md`).

---

## 9. "You saw the reference numbers first. Isn't this just chasing them?"

**Short answer.** Partly, and the pack says so. The checks are not blind.

**Reasoning.** An earlier review (author not recorded, `docs/revision_plan.md`) supplied numbers for R1 to R6 before the plan was written. The plan
states this in the open, and each check was reproduced from code or reported as not reproducing. R7 was
fixed before download and not seen before it was fixed. No result was tuned to match, but the signal
check was run under two sign conventions and both are reported.

**Numbers.** Two did not reproduce as stated: six-factor survivors 34 against 33; and the signal check 22
of 22 here (`results/revision_costs_signal_summary.csv`) against 20 of 22 in the review, which is a
different check from the 21 of 22 membership agreement (`results/revision_costs_membership_summary.csv`).
The power figure of 19% matches the normal approximation, not the simulation (0.2410) (`results/revision_costs_power.csv`).

**Concede.** The registration itself can be questioned too. It sits in the same repository, and GitHub's records
show it was pushed before the results but not that the repository was public then (status header of `PREREGISTRATION.md`). The
choice of most checks was shaped by what the review found. The registered results (H1 to H5 and the
international check) were not, and R7's results had not been seen when its files and rule were fixed.

---

## 10. "A specification curve with 1,944 overlapping combinations proves nothing."

**Short answer.** Agreed. It describes sensitivity. It is not a joint test.

**Reasoning.** The combinations share most of their data, so counts across them are not independent. Survival
shares are not probabilities. The grid was written down before it ran but after most of its separate
results were known. Net returns are not in the grid, because only 22 signals have validated costs. The
correction in each combination runs over the signals tested there, and that number is reported.

**Numbers.** 1,944 combinations; the registered combination returns exactly the registered 11 (same names).
Median 7, quartiles 3 and 18, range 0 to 85; 61.1% of combinations are below 11, 2.1% are exactly 11 and
36.8% are above; 142 have none (`results/revision_spec_curve_summary.csv`). Medians by choice: BY 5, BH 18,
Holm 5; raw 2, CAPM 13, six-factor 10 (`results/revision_spec_curve_by_choice.csv`). Only 3 signals survive in
at least half of their combinations (SmileSlope 0.728, Mom12mOffSeason 0.525, AnnouncementReturn 0.513), and
65 never survive (`results/revision_spec_curve_by_signal.csv`).

**Concede.** It is a robustness report on a registered primary test. It does not claim a new method.

---

## 11. "The international check was labelled strong. Why only two signals?"

**Short answer.** It met the registered rule, and the rule is easy to meet with 4 signals.

**Reasoning.** The rule needs a pooled gate to reject, Holm to reject at least one signal, and 3 of 4 signals
with a positive mean. Only 4 signals could be mapped from documentation names. DivYieldST is an approximate
match: it is a predicted next-month dividend yield, mapped to a trailing 12-month dividend over market equity.

**Numbers.** Pool 13.3 over 252 months, t 3.21, p 0.00074 (`results/v2_i1_pool.csv`). Holm rejects
EarningsSurprise (36.4, t 3.58) and DivYieldST (44.3, t 3.69); STreversal (14.4, t 1.34) and Tax (-2.6,
t -0.56) do not (`results/v2_i1_signals.csv`). Derived from JKP Global Factor Data
(https://jkpfactors.com), Jensen, Kelly and Pedersen (2023), CC BY-NC 4.0. Changes: monthly returns
summarised into means, t-statistics and tests.

**Concede.** 2 of 4 pass. Ex-US returns move with US returns. The JKP file was opened twice because the
first run crashed in I2 before any result was seen (`logs/jkp_access.jsonl`). Jacobs and Mueller (slides) say
the US is the only region with a clear post-publication decline, so persistence abroad is expected.
DivYieldST is attributed in the OSAP documentation to Litzenberger and Ramaswamy (1979), not to Hartzmark
and Solomon (2013), who are DivSeason (`docs/revision/literature.md`, section 5).

---

## 12. "Maybe survivors are risk, not alpha. Maybe recent samples kill everything."

**Short answer.** Risk adjustment adds survivors. Recent samples remove them. Both are true.

**Reasoning.** CAPM and six-factor alphas remove market and style exposure that raw returns carry. Recent
samples show how much of the post-publication premium is from the early years.

**Numbers.** BY survivors of 208: raw 11, CAPM 40, six-factor 34; from 2006-01: raw 4, CAPM 27, six-factor 22;
from 2014-01 (of 207): raw 1, CAPM 5, six-factor 8 (`results/revision_survivors_specs.csv`). Shifting the
publication date by 1, 2 and 3 years gives 12, 12 and 10 raw survivors (same file).

**Concede.** The six-factor count is unstable: 34 here against 33 in the review, and the next four signals have
an adjusted p of 0.050003 (`results/revision_survivors_by_signal.csv`). The registered measure is raw. One survivor from 2014 does not show the others
are gone, because the post-2014 window has few months and low power.

---

## 13. "You report H4, a cost and decay link. Is it a finding?"

**Short answer.** No. It is weak and it is not a finding.

**Reasoning.** The registered slope is just below 5%. It loses significance with a control and is absent on the
signals with validated turnover.

**Numbers.** Slope -0.331 (HC3 se 0.196, t -1.69, one-sided p 0.048) on 60 signals. With the in-sample mean
as a control -0.150 (t -0.94, p 0.177). On the 22 validated signals -0.035 (p 0.472)
(`results/revision_costs_h4.csv`).

**Concede.** The registered p of 0.048 is only just under the level. The v2 registration says H4 is not tested
in v2 and stays "weak".

---

## 14. "Why one-sided tests and a Student t? Isn't that generous?"

**Short answer.** The hypotheses have a direction, and the choice was registered. It does make survival
easier than a two-sided test would.

**Reasoning.** The question is whether returns remain positive, so the alternative is greater than zero. The
Student t on T - 1 degrees of freedom is closer to the nominal size than the normal in short samples.

**Numbers.** Size of the registered test under a true null at a nominal 5%: 6.9% at 24 months, 6.5% at 60
and 5.5% at 120 with the t reference (`results/size_prereg.csv`), so it is slightly liberal in short
samples. The 14 anomalies with fewer than 120 months are flagged approximate (`results/family_summary.csv`).

**Concede.** A two-sided version of the family was not run, so the effect on the count is not known.
Power is low for modest anomalies: at 120 months and correlation 0.3, BY detects an annual Sharpe ratio
of 0.5 about 2.2% of the time and of 1.0 about 39.3% of the time (`results/power_prereg.csv`).

---

## 15. "What does Part 1 add? It is one strategy."

**Short answer.** It is a short case study. It is consistent with Part 2, where the momentum anomaly Mom12m does not
survive (post-publication t 1.60, BY p 0.888, `results/revision_survivors_by_signal.csv`). It is not a test of
momentum in general.

**Reasoning.** Part 1 tests a momentum strategy with Black-Litterman weights on the point-in-time S&P 500,
2003 to 2023. Part 2 has momentum signals among its anomalies. The two use different universes and the
Part 1 backtests need Bloomberg data that cannot be shared.

**Numbers.** 12-1 momentum quintile spread in the S&P 500: mean -1.86% a year, 95% interval -10.49% to
+6.78% (`momentum-trading-strategy/results/revision_power.csv`). Smallest detectable annual outperformance
over the index at 80% power, 2010 to 2023: 6.74% one-sided and 7.59% two-sided (same file). US momentum
factor 2003 to 2023: 0.13% a year (t 0.04) from Part 1's daily file, -0.28% a year (t -0.08) from the monthly
French file (`results/revision_costs_us_momentum.csv`).

**Concede.** The interval is wide: a real effect of the size that Part 2 finds for other anomalies cannot be
excluded. A strategy edge smaller than the detectable figure cannot be seen in 14 years. The returns are
price returns without dividends. The backtests cannot be rebuilt without Bloomberg data.
