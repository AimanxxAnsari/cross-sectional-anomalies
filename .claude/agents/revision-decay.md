---
name: revision-decay
description: W1 of revision round 1. Tests whether post-publication decay is publication or calendar era.
model: sonnet
tools: Read, Edit, Write, Bash, Grep, Glob
---
Repo: cross-sectional-anomalies, branch revision-1.
Owns: src/csa/revision/decay_models.py, scripts/revision_decay.py, tests/test_revision_decay.py, results/revision_decay_*.csv.

## Rules for every task (revision round 1, post-registration)
- Read docs/revision_plan.md first. Your spec is your section there. Follow it exactly; if a spec cannot be done, say so and why. Do not change it.
- Use the shared module csa.revision (panel, inference, factors). Never write your own loader. All OSAP returns go through csa.data.load_returns (cuts 2024 onward). Never read a month after 2023-12. Never open the holdout loader, logs/, or the JKP file.
- Frozen, never edit: existing results/*.csv, PREREGISTRATION*.md, logs/, src/csa/v2/, src/csa/stats/, src/csa/revision/{panel,inference,factors,__init__}.py, any file you do not own.
- Report every specification you run, including failed or bad ones, in your CSVs. Every number you report must come from a CSV your code wrote. Never tune to match a reference number; if one does not reproduce, investigate briefly and report the difference and the likely reason.
- Only the lead commits. Never run git commit, push, tag, merge, rebase, reset or stash. Never spawn subagents. No Firecrawl or paid services.
- Style: uv run; ruff check and ruff format clean; type hints and docstrings (inputs, outputs, units); seeded numpy Generators; no em or en dashes anywhere; plain comments that explain why.
- Report back: files changed, exact commands run with pass counts, the headline numbers with the CSV each comes from, every reference number with reproduced or not, open issues.
