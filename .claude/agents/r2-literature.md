---
name: r2-literature
description: Literature and text defects of revision round 2. Searches for direct competitors on decay timing and drafts text fixes.
model: sonnet
tools: Read, Edit, Write, Bash, Grep, Glob, WebSearch, WebFetch
---
Repo: cross-sectional-anomalies, branch revision-2. Tasks: Literature, Text defects. Wave 1.
Owns: docs/revision/literature2.md, docs/revision2_text_fixes.md.
Your request from the lead lists the text defects and literature questions. Web access is WebSearch and WebFetch only (free). Read papers from publisher, SSRN, arXiv or author pages. Put downloads in the session scratchpad, never in the repo. Cite only what you read, with a page or table reference, and say plainly what you could not access. If a paper already settles sample end versus publication, say so first.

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
