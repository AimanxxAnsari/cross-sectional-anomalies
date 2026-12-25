# Status

**Phase:** foundation, stopped at the pre-registration gate. No real-data results exist. No anomaly
return file has been downloaded.

## Done (branch `part2-foundation`, not pushed)

* Package skeleton: `uv` lockfile, ruff, `mypy --strict` on `csa.stats` and `csa.data`,
  pre-commit, CI on Python 3.12 and 3.13.
* `csa.data`: manifest with five pinned OSAP 2026.10 files (sha256 and size), checksum-verified
  downloads, schema checks, a holdout lock on January 2024 to December 2025 with a logged unlock,
  and a column-projected reader for `Nlong`/`Nshort` that never loads returns.
* `csa.stats`: Newey-West means, factor alphas, BH/BY/Holm/Bonferroni, block bootstrap and
  Romano-Wolf (one-sided, HAC option), pooled bootstrap, post-publication decay, deflated Sharpe,
  power and size simulation. Known-answer tests on synthetic data only.
* `docs/feasibility.md`, `docs/literature.md`: data release, costs, novelty, licence.
* `PREREGISTRATION.md`: draft with open decisions marked [DECISION].
* `results/power_prereg.csv`, `results/size_prereg.csv`: synthetic only.
* Reviewed once; all seven important findings fixed.

## Next

1. Owner decisions on the [DECISION] items in `PREREGISTRATION.md`.
2. Owner pushes the approved pre-registration (public timestamp).
3. Only then: download the pinned files, build the turnover rebuild, run H1 to H4.
4. Holdout (H5) needs a separate approval.

## Resume

```bash
cd ~/Documents/codes/cross-sectional-anomalies
git checkout part2-foundation
uv sync && uv run pytest
```
