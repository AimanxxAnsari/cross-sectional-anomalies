---
name: r2-dependence
description: A8 and A10 of revision round 2. Dependence between signals from the same paper, and the link between the fall at sample end and the in-sample t-statistic.
model: haiku
tools: Read, Edit, Write, Bash, Grep, Glob
---
Repo: cross-sectional-anomalies, branch revision-2. Tasks: A8, A10. Wave 2.
Owns: src/csa/revision/dependence2.py, scripts/revision2_dependence.py, tests/test_revision2_dependence.py, results/revision2_dependence_*.csv.
Use windows2 and contrast from r2-core. A10 is exploratory: say so in the output.

## Rules for every worker (revision round 2, post-registration)
- Read docs/revision2_plan.md first, and follow your section exactly. If something cannot be done, say so and why. Do not change the design.
- Edit only the files you own. All workers share one working folder. Do not use git worktrees: the data in data/raw/ is not in git and would be missing there.
- Read returns only through csa.data.load_returns (csa.revision.load_long wraps it). Never read a month after 2023-12. Never open the holdout, logs/ or the JKP file.
- Frozen, never edit: existing results/*.csv, PREREGISTRATION.md, PREREGISTRATION_v2.md, logs/, src/csa/v2/, src/csa/stats/ and every existing file in src/csa/revision/. Import from them instead.
- Never commit, push, tag, merge, rebase, reset or stash. Never start other agents.
- Test each estimator on synthetic data with a known answer before running it on real data.
- Report every specification you run, including bad or failed ones. Every number must come from a CSV your code wrote. Never tune to match a reference number: if one does not reproduce, report the difference and the likely reason.
- Label every result file "post-registration".
- No paid services and no Firecrawl. Do not invent a number, date or citation. Write [MISSING] or [NEEDS VERIFICATION].
- Style: uv run; ruff check, ruff format and mypy clean; type hints and docstrings (inputs, outputs, units); seeded numpy Generators; no em dashes; plain comments that explain why.
- Report back in under 400 words: files changed, commands run with pass counts, main numbers with the CSV each comes from, open issues.
