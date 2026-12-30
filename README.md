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

The cost charged is half of the Corwin-Schultz `BidAskSpread`. That is an upward-biased estimate
of the bid-ask spread only. It leaves out borrow fees, price impact and drift rebalancing, so it
does not bound total costs from above.

**When the registration became public.** The first pre-registration was committed as `bca9e50` at
2026-12-25T20:04:30Z. GitHub Actions ran on its push to the branch `part2-foundation` at
2026-12-25T20:05:11Z
([run 51840826416](https://github.com/AimanxxAnsari/cross-sectional-anomalies/actions/runs/51840826416))
and on `main` at 2026-12-25T20:16:51Z (run 51842230174). The first registered result commit is
`95f066d` at 2026-12-26T02:33:01Z. The repository is public now, but Actions logs do not prove it
was public at those minutes, so the public timestamp of the registration is not independently
shown.

## Results

Each row gives what the registered rule says, then where the claim stands after checks that were
run once the registered results were known. Those checks are labelled post-registration. They sit
beside the registered results and do not replace them. The text of [docs/findings.md](docs/findings.md)
is generated from the result files by code.

| Hypothesis | Registered outcome | After the post-registration checks |
|---|---|---|
| H1: returns decay after publication | Rejects the null. Pooled post-publication coefficient -24.33 bps a month (t -4.76) against a 58.94 bps in-sample mean, p = 1.1e-06 | Pooled returns are lower after publication, but how much is due to publication rather than the calendar era depends on the model |
| H2: some anomalies still earn positive gross returns | Rejects the null. 11 of 208 survive BY under the raw-return test (8 survive Romano-Wolf) | 11 is the count for one specification. Across the 1,944 combinations of the specification curve the median is 7 and the range is 0 to 85, and few pass in recent data |
| H3: some anomalies still earn positive net returns | Rejects the null. 1 of 22 survives BY (ShortInterest, 65.68 bps a month net, BY p = 0.045, break-even cost 233.24 bps) | Passes the registered rule only narrowly. It depends on the lag choice, the market adjustment and borrow fees that are not observed, and its gross return fails BY in all five alternative portfolio files |
| H4: decay is larger for cheaper-to-trade anomalies | Rejects the null. Slope -0.331, p = 0.048 | Not a finding |
| H5: the survivor keeps a positive return in the holdout | Does not reject the null. 85.19 bps a month net, p = 0.212, 95% CI -116.67 to 274.33 bps | Inconclusive. The test had 24% power if the true mean equals the in-sample net mean, which is probably optimistic for a selected winner |

### H1: publication or calendar era (post-registration)

The registered test rejects. The size of the effect depends on the model. Each model is in
`results/revision_decay_models.csv`.

* **Models.** Registered -24.33 bps a month (t -4.76). With anomaly and month fixed effects
  -23.08 (t -2.95).
* **Break years.** Adding a dummy for months after December of year Y, for each Y from 1995 to
  2010, the post-publication coefficient runs from -38.73 (Y = 1995) to 1.60 (Y = 2002).
* **Split at 2003.** Post-publication mean minus in-sample mean is 4.28 bps a month up to 2003
  (t 0.36) and -3.00 after 2003 (t -0.42). The year 2003 comes from
  an earlier review of this repo (its author is not recorded here), not from these results.
* **Two permutation tests, read together.** Shuffling the (sample end, publication year) pairs
  across anomalies with both fixed effects gives 0 of 1,000 draws at or below the actual
  coefficient, though almost every draw leaves some anomaly without in-sample months. Shuffling only
  the publication years with the same fixed effects gives 23.1%. So each anomaly's own dates matter,
  but a shuffle of the publication years alone cannot tell the real years from random ones,
  so publication timing is not shown to matter beyond the end of the original sample.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/break-years-dark.png"><img src="docs/img/break-years.png" alt="Post-publication coefficient for each calendar break year, 1995 to 2010" width="100%"></picture>

The post-publication coefficient when a calendar break at the end of each year Y is added, in the
pooled model and with anomaly fixed effects, with 95% intervals. The dotted line is the registered
coefficient.

### H2 to H5 after the registered results (post-registration)

* **H2.** 11 anomalies survive BY under the registered raw-return test. Across the 1,944
  combinations of the specification curve (`results/revision_spec_curve.csv`) the count has a
  median of 7 and ranges from 0 to 85. With BY only, the median is 5 and the range is 0 to 44.
  The combinations overlap heavily, so this describes sensitivity and is not a joint test. Across
  the 12 gross specifications in `results/revision_survivors_specs.csv` the count ranges from 1 to
  40, and on raw returns 4 survive from 2006 and 1 from 2014. In the value-weighted and liquidity-screened
  portfolio files (`results/revision_tiny_counts.csv`), 2 of the 9 testable registered survivors
  survive in the value-weighted deciles (2 are missing from that file), and 4, 6, 4 and 1 of the 11
  survive in the four liquidity screens. A signal missing from a file is not a failure, and not detected does not mean gone.
* **H3.** ShortInterest passes only narrowly. Its adjusted p is 0.396 with 0 Newey-West lags,
  0.117 with 2 and 0.045 with the registered 4. The CAPM alpha is 107.30 bps a month (t 4.64).
  With an assumed borrow fee on the short leg, the registered raw result stops rejecting at 0.08%
  a year, and the CAPM alpha at 4.0% a year within the 22-signal family
  (`results/revision_survivors_shortinterest.csv`). Borrow fees are not observed in this repo.
* **H4.** Not a finding. The sample was widened to 60 signals before returns were read. The 22
  validated signals alone give p = 0.472, and controlling for the in-sample mean gives a t of
  -0.94 (`results/revision_costs_h4.csv`).
* **H5.** Inconclusive. If the true mean were the in-sample net mean, the registered 24-month test
  would reject 24% of the time by simulation and 19.5% by normal approximation. It would need
  about 242 months for 80% power (`results/revision_costs_power.csv`).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/spec-curve-dark.png"><img src="docs/img/spec-curve.png" alt="Number of survivors across the 1,944 specification combinations" width="100%"></picture>

The number of survivors in each of the 1,944 combinations of return measure, weighting and
universe, window start, sample period, Newey-West lags and correction, sorted by count, with the
registered combination marked. The shading below shows which choices produce each count.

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

## v2: new evidence on data this project had not analysed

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
| DivYieldST (approximate match) | 469 | 44.3 | 3.69 | yes (Holm p = 0.0005) |
| STreversal | 420 | 14.4 | 1.34 | no |
| Tax | 252 | -2.6 | -0.56 | no |

The result met the registered label "strong" (the gate rejects, Holm rejects at least one signal,
and 3 of 4 signals have a positive ex-US mean), but only 2 of 4 signals passed Holm and DivYieldST
is only an approximate match ([docs/v2_feasibility.md](docs/v2_feasibility.md)). The JKP signal
is a trailing 12-month dividend over market equity, where the OSAP signal is a predicted dividend
yield for the next month. This is a secondary test. Ex-US returns move with US returns, so it is
weaker evidence than 252 months suggest, and it says nothing about trading costs (H3), the
cost-decay link (H4) or the holdout (H5). Details, the descriptive I2 decay comparison and the three
logged deviations are in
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

## Author

Aiman Ansari: research question, study design, direction of the analysis and approval of results.

## Licence

Code: [MIT](LICENSE). Data remain under their providers' terms.
