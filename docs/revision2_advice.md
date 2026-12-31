# Revision round 2: advice log

Each request to the advisor, its answer in short, and what was done about it.

## 1. Plan review before Gate 1 (2026-12-30)

**Asked.** Whether the primary model can carry the decision rule; which benchmark; which stack window;
how to settle a conflict between the primary model and the stack; whether the shuffle is sound; what is
missing. Files: `docs/revision2_plan.md`, `decay_models.py`, `decay.py`, the decay and stacked results,
dates in `results/family.csv`, `docs/literature.md`.

**How it was run.** `r2-advisor` was not yet available, because agent files load when a session starts.
An Opus planning agent without edit tools followed `r2-advisor.md` instead.

**Verdict.** Ready with changes.

| Advice | Action |
|---|---|
| The primary model relies on decay not varying by signal or age, since every signal is published from 2017. State it and add a run ending 2016-12 | Done, 3.1 |
| Outcome A should have to exclude the smaller benchmark (23.7%) as well | Approved by the owner at Gate 1, 3.1 |
| Keep 24 months as the headline stack | Kept, 3.4 |
| Let the stack overrule the primary model only if it is precise enough, or if one says A and the other B | Approved by the owner at Gate 1, 3.1 |
| Shuffle publication lags as the main test of b2 - b1; count rejected swaps as steps; the fixed-panel shortcut does not fit when starts move | Done, A6 in 3.5 |
| Show the two-way t of the old stack (-1.50) beside -1.74 | Done, section 0 |
| Add variation between signals to the power simulation | Done, A9 in 3.5 |
| Say which checks cannot change the outcome, and how repeated bootstrap months are treated | Done, 3.1 and 3.3 |
| Give a rise after publication its own label | Approved by the owner at Gate 1, 3.1 |
| Limit outcome A to timing, not cause | Done, 3.1 |

**Risk it named in its own advice.** Under the new conflict rule the stack will probably be too imprecise to count, which
leaves the primary model to decide almost alone. It inferred this from the old 60-month stack.

## 2. A1 and A2 before the owner sees them (2026-12-31)

**Asked.** Whether to accept the results; how to read an interval that excludes the benchmark when the
design has under 80% power; how to disclose that the benchmark moved with the window; whether to go on
to wave 2 and with which claim; which wave 2 task matters most. Run with `r2-advisor`.

**Verdict.** Accept the numbers, and fix the account of them. Continue as a pre-specified test of a known
pattern with its precision stated.

| Advice | Action |
|---|---|
| "Excluded" describes this interval; 2.80 x SE describes what the design finds 80% of the time. Say the interval narrowly excludes the benchmark and power was below 80% | Adopted in the report to the owner |
| Disclose that the benchmark rose from 14.0 to 16.0 bps with the corrected window, that the rule was fixed first, and that the bootstrap, 2016-12 and equal-weight intervals would not exclude 14.0 | Reported to the owner; for the paper |
| On the old window the benchmark was not excluded; on the corrected window it is | Reported to the owner |
| b1 is not significant in the pooled break models for 2001 to 2005; explain it | Reported; A5 covers it |
| H4 one-sided p moves from 0.048 to 0.051 | Reported to the owner |
| The owner should rule on the plan's stop clause, given earlier work, before wave 2 | The owner ruled on 2026-12-31 that wave 2 goes ahead. Recorded in `STATUS.md` |
| A4's 24-month publication stack matters most. It needs a standard error below about 5.7 bps to count | Noted for wave 2 |

**Risk it named.** Wave 2 may be spent on a result that is unsurprising and fragile.

The `reviewer` agent also checked wave 1 and reproduced the primary numbers. It found no blocker. It found
that 16 earlier break-year models with anomaly fixed effects were missing. They have been added, and no earlier number changed.

## 3. The A4 estimator and the A6 shuffle (2026-12-31)

**Asked.** Which staggered-timing estimators to simulate and how to choose; swap settings and what counts as
chains agreeing; traps in the stacks. Asked before any of these ran on returns. Run with `r2-advisor`.

| Advice | Action |
|---|---|
| Simulate the imputation estimator and the one for several treatments; Callaway and Sant'Anna for comparison; drop Sun and Abraham | Amendment 1 |
| Fix the selection criteria, the estimand and the drift sizes before simulating | Amendment 1. The lead set the drift, noise and correlation values |
| 10,000 swaps between kept draws, 100,000 at the start; split R-hat 1.01; effective sample size 1,000; no extension on failure | Amendment 1 |
| Two-sided p from the smaller tail, without recentring | Amendment 1 |
| Do not reuse `build_stack`; cluster on the original signal and month; fix a fallback for a negative variance | Amendment 1 and the worker's request |
| Validate the lag chain against exact draws; rebuild fixed effects for every date-set draw | In the worker's request |
| The stack counts as informative below a standard error of about 5.0 bps | Corrected. The plan uses the re-estimated in-sample mean, so the figure is 15.96 / 2.80 = 5.70 |

**Risk it named.** If returns drift down slowly after sample end, treated signals may still be falling when
their controls have finished. The stack and the imputation estimator would then lean the same way.

## 4. The outcome at Gate 2 (2026-12-31)

**Asked.** Which outcome the rule gives, how strongly it can be stated, how to report the date-set swap, and
whether anything is missing. Run with `r2-advisor` after all wave 2 results were in.

| Advice | Action |
|---|---|
| Outcome A, as a narrow bound on timing and not as evidence of no publication effect | Agreed. The lead reached the same outcome from the rule |
| The 24-month stacks alone give C. They are not informative, and A against C is not a contradiction, so A stands | Agreed. The abstract has to state this |
| Report the date-set swap for b1 as failed, because Amendment 1 needs both agreement statistics | Label changed. The p-value is kept in a separate column, as descriptive |
| State beside the outcome that models without month effects do not exclude the benchmark, and that the plan was not blind | For the paper |
| McLean and Pontiff's gap with month effects is 13.1 bps, which is inside the interval. As a share of the mean it is about 15.2 bps here, which is just excluded | For the paper. State both |
| Run no further analysis. Anything new would be chosen after seeing the results | Agreed |
| Best alternative framing: what these data can and cannot separate | Put to the owner |

**Risk it named.** The outcome rests on one model with a thin margin. Readers may remember "ruled out" and
miss the bound.

**Review of wave 2.** The `reviewer` agent found no blocker and nothing that changes a number in the decision
rule. What was done:

* **Fixed, labels only.** The date-set swap status; the row marked as primary in the paper-cluster table; the
  selection note, which suggested support for selection when every slope runs the other way; and the 36- and
  60-month stacks, now marked thin. No estimate changed.
* **Fixed, tests.** Deliberate errors in seven places had passed the tests. New tests now catch them.
* **Kept and disclosed.** The power figures are probably optimistic (18.9 to 20.2 bps, against 23.6 to 24.8
  when whole months are resampled). The weighted selection slope depends on the spread of the simulated
  t-statistics. The stack on supported predictors has 147 of the estimator's 151. The matched samples in A5
  and the shrunk versions in A10 were added to the plan without an "added" label in their files.
* **Not checked by the reviewer.** The event-path figures, full reruns of the chains and simulations, and the
  value-weighted and shifted-date estimates. The lead recomputed the last two separately.

**Why break-year and month-effects models differ (A5).** A single break date moves returns once, while month
effects follow every month. The gap is significant for a 2002 break (17.5 bps for b1 with anomaly effects,
t 2.42) and for 2003 (14.0, t 2.07), but not for 2001 (6.0, t 0.91). The explanation is only partly
settled.
