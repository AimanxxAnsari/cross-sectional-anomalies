# ADR 0001: Layout, tooling and exceptions

**Decision.** Core code lives in `src/csa/` with two subpackages: `data` (download, checksums, schema,
holdout lock) and `stats` (estimators). Python 3.12 and 3.13, managed with `uv` and a lockfile. `ruff`
for lint and format, `mypy --strict` on `csa.stats`, `pytest`, `pre-commit`, GitHub Actions.

**Exceptions.** One family in `csa.errors`, rooted at `CSAError(ValueError)`.

**Why.** Separating data from statistics lets the estimators be tested on synthetic data with known
answers, with no real data in the loop before the pre-registration is public.

**Rejected.** Reusing the Open Source Asset Pricing code: it is GPL-2.0 and this repository is MIT.
