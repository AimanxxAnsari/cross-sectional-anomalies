# Cross-Sectional Anomalies

[![tests](https://github.com/AimanxxAnsari/cross-sectional-anomalies/actions/workflows/ci.yml/badge.svg)](https://github.com/AimanxxAnsari/cross-sectional-anomalies/actions/workflows/ci.yml)

**Which published stock-return anomalies survive decay after publication, multiple-testing
corrections and transaction costs, out of sample?**

## Question and method

Academic finance has published hundreds of variables that appear to predict the cross-section of
stock returns. This project takes the 212 published predictors documented by Open Source
Asset Pricing and tests the 208 with enough post-publication data under one common,
pre-registered set of tests, using
only public data. The rules were committed before any return was read (see
[PREREGISTRATION.md](PREREGISTRATION.md)) and the last two years were sealed as a holdout.

* **Data.** Long-short anomaly portfolios from the
  [Open Source Asset Pricing](https://www.openassetpricing.com/) dataset, release 2026.10 (Chen and
  Zimmermann, *Critical Finance Review*, 2022), licensed CC BY 4.0.
  In-sample data run through 2023-12 and the holdout is 2024-01 to 2025-12.
  The data are a public download with pinned checksums and are never committed to this repository.
* **Tests.** One-sided, Newey-West standard errors, Benjamini-Yekutieli (BY) at 0.05 as the primary
  multiple-testing correction, with Benjamini-Hochberg, Holm and Romano-Wolf alongside.

The decay test (H1) is a pooled regression of monthly returns on two dummies, with standard errors
clustered by month:

$$r_{it} = a + b_1 \,\mathrm{PostSample}_{it} + b_2 \,\mathrm{PostPub}_{it} + \varepsilon_{it}$$

where $b_2$ is the post-publication change in the mean return. Cost is summarised by the
break-even cost, the cost per unit traded that drives the mean net return to zero:

$$c^{*} = \frac{\overline{r}_{\mathrm{gross}}}{\overline{\mathrm{turnover}}}$$

## Results

Each row gives what the registered rule says, then the reading from
[docs/findings.md](docs/findings.md), where the code chooses the wording from the p-values.

| Hypothesis | Registered outcome | Reading |
|---|---|---|
| H1: returns decay after publication | Rejects the null. Pooled post-publication coefficient -24.33 bps a month against a 58.94 bps in-sample mean, p = 1.1e-06 | Supported |
| H2: some anomalies still earn positive gross returns | Rejects the null. 11 of 208 survive BY (8 survive Romano-Wolf) | Supported |
| H3: some anomalies still earn positive net returns | Rejects the null. 1 of 22 survives BY (ShortInterest, 65.68 bps a month net, BY p = 0.045, break-even cost 233.24 bps) | Weak. It fails Romano-Wolf (p = 0.098), and the average net mean of the 22 signals is -74.35 bps a month |
| H4: decay is larger for cheaper-to-trade anomalies | Rejects the null. Slope -0.331, p = 0.048 | Weak. It is only just below 0.05 and loses significance with a validation dummy (p = 0.248) |
| H5: the survivor keeps a positive return in the holdout | Does not reject the null. 85.19 bps a month net, p = 0.212, 95% CI -116.67 to 274.33 bps | Not significant and inconclusive. One signal over 24 months has little power |

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/decay-dark.png"><img src="docs/img/decay.png" alt="Pooled mean return by period and each anomaly post-publication change" width="100%"></picture>

Pooled means by period, and each anomaly's own post-publication change, sorted.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/survivors-dark.png"><img src="docs/img/survivors.png" alt="Gross survivors with confidence bars and the net ShortInterest holdout" width="100%"></picture>

The BY gross survivors with 95% bars, and the net holdout point for ShortInterest, which is net of costs unlike the rest.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/breakeven-dark.png"><img src="docs/img/breakeven.png" alt="Break-even cost for 60 rebuilt signals against the median cost charged" width="100%"></picture>

Break-even cost for the 60 rebuilt signals, validated and unvalidated, against the median cost charged.

Placebo control: 3 of 113 placebo signals survive BY, where the expectation is close to zero. Many
placebos are variants of published predictors, so this does not isolate noise. The holdout was
opened once, on 2026-12-26, and its log is in `logs/holdout_unlocks.jsonl`.

Full results, limitations and exploratory analyses (labelled as such) are in
[docs/findings.md](docs/findings.md).

## Quickstart

```bash
uv sync
uv run python scripts/download_data.py       # all pinned public files, checksums verified (about 2 GB)
uv run python scripts/build_family.py        # test family
uv run python scripts/build_costs.py --all   # turnover rebuild and validation
uv run python scripts/build_costs.py --costs # monthly cost series
uv run python scripts/run_registered.py      # H1 to H4 and the placebo control
uv run python scripts/run_exploratory.py     # exploratory analyses
uv run python scripts/write_findings.py      # regenerate docs/findings.md
uv run pytest
```

The holdout script `scripts/run_holdout.py` refuses to run a second time, so it is not part of the
quickstart.

## Licence

Code: [MIT](LICENSE). Data remain under their providers' terms.
