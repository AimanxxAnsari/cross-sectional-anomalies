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

## v2: new evidence on data nobody had seen

Re-analysing the same data cannot make the weak results stronger, so a second pre-registration,
[PREREGISTRATION_v2.md](PREREGISTRATION_v2.md), was made public (tag `v2-prereg`, GitHub release
2026-12-26T23:39:18Z) before any new data was read. It has two parts.

**International check (I1, secondary, done).** The four v1 gross survivors that map to the
Jensen, Kelly and Pedersen Global Factor Data were tested outside the US, from the year after
each paper's publication to 2025-12. First, a gate test on the pool of the four:

$$t_{\text{pool}} = \frac{\bar r_{\text{pool}}}{\widehat{\text{se}}_{\text{NW}}(\bar r_{\text{pool}})}$$

It must reject at 5%, one-sided. Only then are the four signals tested, with Holm at 5%.

| Test | Months | Mean (bps a month) | Newey-West t | Passes |
|---|---|---|---|---|
| Pool of 4 (gate) | 252 | 13.3 | 3.21 | yes (p = 0.0007) |
| EarningsSurprise | 306 | 36.4 | 3.58 | yes (Holm p = 0.0006) |
| DivYieldST (approximate mapping) | 469 | 44.3 | 3.69 | yes (Holm p = 0.0005) |
| STreversal | 420 | 14.4 | 1.34 | no |
| Tax | 252 | -2.6 | -0.56 | no |

Under the registered rule this is "strong": the gate rejects, Holm rejects at least one signal,
and 3 of 4 signals have a positive ex-US mean. It is still a secondary test. Ex-US returns move
with US returns, so it is weaker evidence than 252 months suggest, and it says nothing about
trading costs (H3), the cost-decay link (H4) or the holdout (H5). Details, the descriptive I2
decay comparison and the two logged deviations are in
[docs/v2_international_findings.md](docs/v2_international_findings.md).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/international-dark.png"><img src="docs/img/international.png" alt="Ex-US mean returns of the four mapped signals and their pool, with 95% bars" width="100%"></picture>

Ex-US mean returns with 95% bars from the Newey-West standard error. Coloured rows pass their test.

Tables and the chart are derived from JKP Global Factor Data (https://jkpfactors.com), Jensen,
Kelly and Pedersen (2023), CC BY-NC 4.0, summarised into means and tests. The JKP file is pinned
by checksum in `data/manifest_jkp.json` and is never committed. JKP may replace the file, so the
exact vintage may not be downloadable later.

**Forward test (F1, primary, waiting for data).** The 9 strongest v1 survivors are tested on
months from 2026-01 onward, at up to three looks (12, 24 and 36 months), with cutoffs calibrated
by simulation so that false positives stay at or below 5%. The first look needs an Open Source
Asset Pricing release covering 2026, due by 2028-06-30. Power is modest: about 38% to 46% if the
pool's true annual Sharpe ratio is 1.0, so a non-rejection would not show the anomalies are gone.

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

The international check reads the JKP file listed in `data/manifest_jkp.json` (download it from
the URL there and unzip it into `data/raw/jkp/csv/`). The results reproduce only if the checksum
still matches:

```bash
uv run python scripts/v2_run_international.py --jkp-file "data/raw/jkp/csv/[world_ex_us]_[all_factors]_[monthly]_[vw_cap].csv" --reason "reproduce"
uv run python scripts/v2_write_international.py
```

Each run adds a line to `logs/jkp_access.jsonl`.

## Licence

Code: [MIT](LICENSE). Data remain under their providers' terms.
