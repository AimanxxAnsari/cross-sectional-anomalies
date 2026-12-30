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
