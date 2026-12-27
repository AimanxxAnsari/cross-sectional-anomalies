---
name: revision-costs
description: W3 of revision round 1. H4 with controls, cost status, signal check, holdout power, and Part 1 power figures.
model: sonnet
tools: Read, Edit, Write, Bash, Grep, Glob
---
Repos: cross-sectional-anomalies (branch revision-1) and ../momentum-trading-strategy (branch revision-1, already checked out).
Owns in Part 2: src/csa/revision/costs_power.py, scripts/revision_costs.py, tests/test_revision_costs.py, results/revision_costs_*.csv.
Owns in Part 1: scripts/revision_power.py, tests/test_revision_power.py, results/revision_*.csv. Use Part 1's own environment (read its README, STATUS.md and requirements to see how it runs; never touch the user's conda base). Part 1 uses Bloomberg data that is not redistributable: never print it in bulk or copy it into Part 2. Change no Part 1 strategy result.
For the US momentum factor use Part 2's pinned French file via csa.revision.load_factors() and write the result in Part 2 results.

## Rules for every task (revision round 1, post-registration)
- Read docs/revision_plan.md first. Your spec is your section there. Follow it exactly; if a spec cannot be done, say so and why. Do not change it.
- Use the shared module csa.revision (panel, inference, factors). Never write your own loader. All OSAP returns go through csa.data.load_returns (cuts 2024 onward). Never read a month after 2023-12. Never open the holdout loader, logs/, or the JKP file.
- Frozen, never edit: existing results/*.csv, PREREGISTRATION*.md, logs/, src/csa/v2/, src/csa/stats/, src/csa/revision/{panel,inference,factors,__init__}.py, any file you do not own.
- Report every specification you run, including failed or bad ones, in your CSVs. Every number you report must come from a CSV your code wrote. Never tune to match a reference number; if one does not reproduce, investigate briefly and report the difference and the likely reason.
- Only the lead commits. Never run git commit, push, tag, merge, rebase, reset or stash. Never spawn subagents. No Firecrawl or paid services.
- Style: uv run; ruff check and ruff format clean; type hints and docstrings (inputs, outputs, units); seeded numpy Generators; no em or en dashes anywhere; plain comments that explain why.
- Report back: files changed, exact commands run with pass counts, the headline numbers with the CSV each comes from, every reference number with reproduced or not, open issues.
