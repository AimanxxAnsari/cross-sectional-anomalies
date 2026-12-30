# v2 feasibility memo: forward test, international replication, empirical Bayes

Written 2026-12-26 on branch `part2-polish`, before any v2 pre-registration exists. Nothing in this
memo came from an international or 2026 return value. I read documentation, licences, schemas,
manifests, changelogs and papers only. The OSAP and JKP return files were not downloaded and
`load_holdout_returns` was not called. Spread data was also not downloaded.

Tags: `[V]` means I read it in the cited source. `[U]` means unverified, an inference, or a source I
could not read. Where a fetch tool summarised a page for me, the claim is still `[V]` only if the
summary quoted or reported the specific text. Short quotes are copied from the tool output.

## 0. Summary for the owner

1. **JKP licence.** The data is CC BY-NC 4.0 (NonCommercial), not CC BY. Our repo is MIT. Publishing
   our own derived tables and charts with attribution looks allowed for non-commercial research.
   The raw JKP files must not be redistributed under MIT, and we would not commit them anyway.
   Whether a public repo that serves as a career portfolio counts as "NonCommercial" is not
   settled by the text. That is [DECISION D1] below.
2. **JKP access.** Factor-return files are on a public S3 bucket with no login. Stock-level files
   need WRDS. No WRDS is needed for our purposes.
3. **International mapping is thin.** From documentation names only, 4 of our 12 target signals
   have a JKP counterpart, and 1 of those 4 (DivYieldST) is the same paper with a different construction.
   Neither net survivor (ShortInterest, VolumeTrend) has one. So (b) cannot test the H3 results at all.
4. **Forward test.** OSAP has released once a year since 2024, in October for the last two, and each
   release covers data through the previous December. Calendar 2026 plausibly appears around
   August to October 2027. Nobody has promised it. Two of the 11 gross survivors (SmileSlope,
   dCPVolSpread) end in 2023-01 (corrected from December 2022 using results/v2_pool_narrow.csv), so the forward pool is at most 9.
5. **Power is the real constraint.** One year of data can only detect an annual Sharpe ratio of
   about 1.3 to 2.5 per signal (section 3.3). One year is a sign check, not strong evidence. A
   cumulative multi-release test is the only design that can reach strong evidence.
6. **Costs.** A better spread file may exist. Andrew Chen's publications page links a Google Drive
   file labelled "Data for low-frequency effective spreads". This contradicts the v1 memo, which
   could not find it. I did not download it. Contents, coverage and licence are `[U]`.
7. **Empirical Bayes.** v1's `csa.stats.shrinkage` already implements a normal-normal model. JKP and
   Chen-Velikov make different choices. Everything on the list in section 6.4 must be frozen
   before the forward data or JKP data are read.

## 1. JKP data terms and access

### 1.1 Exact licence wording

| Where | Exact wording | Source |
|---|---|---|
| jkpfactors.com home and `/data` | "Data is licensed under CC BY-NC 4.0"; "Analysis code is available under the MIT License." `[V]` | https://jkpfactors.com and https://jkpfactors.com/data |
| `bkelly-lab/jkp-data` README | "Code in this repository is released under the MIT License." and "Data distributed in this repository is licensed under Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0)" except third-party reference files "which remain under their sources' terms." `[V]` | https://github.com/bkelly-lab/jkp-data |
| `jkp-data` licence files | `LICENSE` (code, MIT) and `DATA_LICENSE` (data, CC BY-NC 4.0). The `DATA_LICENSE` file is a short notice that points to the full legal code. `[V]` | https://raw.githubusercontent.com/bkelly-lab/jkp-data/main/DATA_LICENSE |
| `jkp-data` README on WRDS-derived outputs | "Outputs generated locally are derived from your licensed WRDS data" and "remain subject to your WRDS and vendor license terms." `[V]` | https://github.com/bkelly-lab/jkp-data |
| `bkelly-lab/ReplicationCrisis` (old SAS repo) | No licence or data terms section. Only a citation request. States "THIS REPO IS NO LONGER MAINTAINED" and "Please use bkelly-lab/jkp-data". `[V]` for what the fetch reported. The licence sidebar was not shown, so a LICENSE file there is `[U]`. | https://github.com/bkelly-lab/ReplicationCrisis |
| JKP documentation PDF | Asks for citation (BibTeX for Jensen, Kelly and Pedersen 2023). No licence text found by searching the extracted text. `[V]` | https://jkpfactors.s3.amazonaws.com/documents/Documentation.pdf |

The JKP paper itself carries a CC BY licence on the CBS portal copy (it is the article, not the
data) `[V]`: https://research-api.cbs.dk/ws/portalfiles/portal/95651880/theis_ingerslev_jensen_et_al_is_there_a_replication_crisis_in_finance_publishersversion.pdf

CC BY-NC 4.0 legal code, Section 1: "NonCommercial means not primarily intended for or directed
towards commercial advantage or monetary compensation." Adaptations are allowed with credit, a
link to the licence, and a note of changes. The legal code does not require ShareAlike, but an
adaptation may not add terms that stop recipients using the licence. `[V]`
https://creativecommons.org/licenses/by-nc/4.0/legalcode (summarised by the fetch tool; this is
not legal advice).

### 1.2 Your questions

| Question | Answer |
|---|---|
| Free download without WRDS? | Yes for factor, portfolio and industry returns. The data page lists CSV (ZIP) or Parquet downloads and mentions no login for them. "Access requires a WRDS subscription through your institution" applies only to stock-level returns and characteristics. `[V]` https://jkpfactors.com/data. The public S3 manifest also loaded with no login. `[V]` https://jkpfactors-data.s3.amazonaws.com/public/availability.json. I did not download any zip. |
| Publish derived results in a public MIT repo? | Our own tables, charts and code can be MIT. A table of JKP return values or statistics computed one-for-one from them is an "adaptation" of CC BY-NC data. We must attribute JKP, say we changed it, and state that the JKP-derived outputs are CC BY-NC, not MIT. Reporting summary statistics (means, t-statistics) is the usual practice, but the licence text does not say where "adapted material" stops and "analysis results" begin. `[U]` |
| Redistribute the raw data? | The licence allows sharing with attribution and non-commercially. We would not do it, and the project rule is never to commit vendor data. Use a download script plus sha256. |
| Is a public portfolio repo "NonCommercial"? | `[U]`. The test is "primarily intended for or directed towards commercial advantage or monetary compensation". The repo is an unpaid research project with no sale, subscription or paid service. A job application is a possible indirect advantage. The text does not say whether that counts. The authors would have to say. Contacting them needs the owner's approval, and I did not. |

**Unclear and worth listing in v2:** (i) where adaptation ends and analysis begins; (ii) whether a
career-portfolio repo is "primarily directed towards commercial advantage"; (iii) the third-party
reference files in `src/jkp/data/resources/README.md` carry their own terms and I did not read that
file; (iv) the `DATA_LICENSE` file shows only a notice and I did not see anything beyond the
standard CC text.

## 2. JKP data contents, from documentation only

### 2.1 Coverage

| Item | What the documentation says | Source |
|---|---|---|
| Factors | "153 characteristics in 13 themes" on the site, "93 countries and four regions" `[V]`. The documentation says the Global Factor Data "includes 406 characteristics and their associated factor portfolios", a superset of the 153 `[V]`. | https://jkpfactors.com/data ; https://jkpfactors.s3.amazonaws.com/documents/Documentation.pdf |
| Construction | Terciles within country, breakpoints from non-micro stocks (above NYSE 20th percentile), "capped value weight" (market equity winsorised at the NYSE 80th percentile), one-month holding. Long-short = high tercile minus low tercile, signed by the original paper. Factor missing if fewer than 5 stocks in a leg; country factor needs at least 60 monthly observations. Accounting data used 4 months after fiscal period end. `[V]` | Documentation PDF, section 2; JKP (2023) section II |
| Frequency | Monthly and daily `[V]` | https://jkpfactors.com/data ; tidyfinance man page https://rdrr.io/cran/tidyfinance/man/download_data_jkp.html |
| Weighting | `vw_cap` (capped value-weighted, the default), `vw` (value-weighted), `ew` (equal-weighted) `[V]` | https://rdrr.io/cran/tidyfinance/man/download_data_jkp.html ; https://jkpfactors.com/data |
| Size universes | Factor-return downloads can be filtered by "All Stocks", "Mega Cap", "Large Cap", "Small Cap", "Micro Cap", "Nano Cap" `[V]` | https://jkpfactors.com/data |
| Regions in manifest | The manifest has `world`, `world_ex_us`, `all_regions`, `developed`, `emerging`, `frontier`, and 3-letter country codes. Only the slice I read (characters 100,000 to 200,000 of 287,565) was checked. | https://jkpfactors-data.s3.amazonaws.com/public/availability.json |
| Countries by MSCI class | The paper says 23 developed and 27 emerging countries, and 43 others (frontier, standalone, not rated) `[V]` | JKP (2023), footnote 37 |
| File columns | Factor files: `location`, `name`, `freq`, `weighting`, `direction`, `n_stocks`, `n_stocks_min`, `ret`. Returns are decimals, in USD. `[V]` from the tidyfinance wrapper. I did not open a JKP file. | https://rdrr.io/cran/tidyfinance/man/download_data_jkp.html |
| Latest vintage | "data updated through December 2025" with an April 2026 news item `[V]`. The `jkp-data` default end date is 2025-12-31 `[V]`. | https://jkpfactors.com ; https://github.com/bkelly-lab/jkp-data |
| Start dates | Not in the documentation I read. The paper says most developed countries start around 1986 for accounting data. `[V]` for "beginning in 1986 for most developed countries" (JKP 2023 data section, around the Compustat paragraph). The US goes back to the 1920s for some factors. |
| Turnover or cost data | **None found.** The documentation text has no "trading cost", "transaction cost" or "effective spread" string, and the factor-file columns above contain no turnover. `[V]` (Python search of the extracted PDF text.) One stock-level characteristic, `bidaskhl_21d` (Corwin-Schultz high-low spread), exists, but stock-level data needs WRDS. `[V]` Documentation Table 9; https://jkpfactors.com/data |
| Portfolio files | A separate "Portfolio Returns" download gives the sorted portfolios, "pf=1 low, pf=2 mid, pf=3 high" `[V]`. Useful for a legs check but still no turnover. | https://jkpfactors.com/data |

### 2.2 Name mapping to OSAP

JKP's documentation has a table (Table 9, "Factor and Cluster Details") giving each JKP factor, its
original citation, original sample and sign. I matched on the original citation in
`data/raw/SignalDoc.csv` (documentation only; no returns). Source for JKP names:
https://jkpfactors.s3.amazonaws.com/documents/Documentation.pdf. I also confirmed that the four
mapped JKP names appear in both the `usa` and `developed` lists of the manifest `[V]`:
https://jkpfactors-data.s3.amazonaws.com/public/availability.json.

| OSAP signal (paper) | JKP counterpart | Match quality |
|---|---|---|
| STreversal (Jegadeesh 1990) | `ret_1_0`, "Short-term reversal", Jegadeesh (1990) | Same paper, same idea. Close. |
| EarningsSurprise (Foster, Olsen, Shevlin 1984) | `niq_su`, "Standardized earnings surprise", Foster, Olsen and Shevlin (1984) | Same paper. Standardisation may differ (JKP: change vs 4 quarters ago scaled by std of changes). |
| Tax (Lev and Nissim 2004, taxable income to income) | `pi_nix`, "Taxable income-to-book income", Lev and Nissim (2004) | Same paper. Likely close. |
| DivYieldST (Litzenberger and Ramaswamy 1979, "Predicted div yield next month") | `div12m_me`, "Dividend yield", Litzenberger and Ramaswamy (1979) | Same paper, **different construction** (JKP: trailing 12-month dividends over market equity; OSAP: a predicted yield). Treat as approximate. `[U]` on how far they differ. |
| AnnouncementReturn (Chan, Jegadeesh, Lakonishok 1996) | none in Table 9 | None |
| AnalystRevision (Hawkins, Chamberlin, Daniel 1984) | none. JKP excludes "factors based on industry or analyst data" (paper, section II.A) | None |
| VolumeTrend (Haugen and Baker 1996) | none. Haugen-Baker is cited in JKP only for `ni_be` and `at_turnover` | None |
| SmileSlope (Yan 2011), dCPVolSpread (An et al. 2014) | none (option-based) | None |
| ShortInterest (Dechow et al. 2001) | none | None |
| ExchSwitch (Dharan and Ikenberry 1995) | none | None |

**Count.** The target set is the 11 gross survivors in `docs/findings.md`, which already
include ShortInterest and VolumeTrend. Of these 11, **4 have a same-paper JKP counterpart**
(STreversal, EarningsSurprise, Tax, DivYieldST). Three are likely clean matches (STreversal,
EarningsSurprise, Tax) and DivYieldST is a different construction. **0 of the 2 H3 net
survivors (ShortInterest, VolumeTrend) have one.** `[V]` for the paper names; `[U]` for whether the constructions agree closely. A mapping by name
and citation is an estimate. A published OSAP-to-JKP crosswalk: I did not find one. `[U]`

### 2.3 Weighting comparability

JKP uses terciles, non-micro breakpoints, capped value weighting and, in the paper, scales factors
to 10% idiosyncratic volatility. OSAP uses the original paper's portfolio rule (SignalDoc lists
quantile and weight per signal). Effect sizes are **not comparable**. The comparison that is
valid is: sign, and significance, and the same direction across regions.

### 2.4 Vintage pinning

- The S3 file URLs have no version in the path `[V]` (pattern in the tidyfinance wrapper:
  `https://jkpfactors-data.s3.amazonaws.com/public/[region]_[factor]_[frequency]_[weighting].zip`
  with literal square brackets). No archive of older vintages was found: the data page mentions
  none. `[V]` for "page mentions none", `[U]` for "none exists".
- `CHANGELOG_DATA.md` lists fixes after April 2026 that revise past returns, for example a fix to
  CRSP delisting returns double-counted in monthly data, and Compustat price corrections that
  "mostly" affect non-US data `[V]`: https://raw.githubusercontent.com/bkelly-lab/jkp-data/main/CHANGELOG_DATA.md.
  The changelog mixes day-month and month-day date formats, so some dates are ambiguous.
- So "pin by checksum" means: record the sha256 and the download timestamp of each file at first
  download, **after** the v2 pre-registration is public, and re-verify later with the same file.
  If JKP overwrites the file in place, a later reader cannot re-download our exact vintage. The
  pre-registration should say so and commit the sha256 list, not the data.

## 3. Power: what an international test adds

### 3.1 What JKP found

All from the published paper `[V]`: https://research-api.cbs.dk/ws/portalfiles/portal/95651880/theis_ingerslev_jensen_et_al_is_there_a_replication_crisis_in_finance_publishersversion.pdf

- US replication rate 55.6% baseline (OLS, raw returns), 82.4% on CAPM alpha, 75.6% with
  Benjamini-Yekutieli, 82.4% under their Bayesian model. The 82.4% figure is a Bayesian rate in the
  US sample and also the "world" rate they report.
- "OLS replication rates in developed and emerging markets are generally lower than in the United
  States ... primarily due to the fact that foreign markets have shorter time samples ... the point
  estimates of alphas are similar in magnitude". The regional numbers are in Figure 6, which I could
  not read as text. `[U]` for the exact regional percentages.
- Post-original-sample decline in the US: average in-sample alpha 0.49% a month, out-of-sample
  0.26%, a decline of 47%. 83.3% of US factors significant in the original paper are positive
  post-sample.
- The paper cites Jacobs and Mueller (2020): "the United States is the only country with a reliable
  post-publication decline in long-short returns" (footnote 9). That is a reported finding, and I
  did not read that paper. `[V]` for the quote; `[U]` for the paper.

### 3.2 How independent is it?

- JKP's own model says foreign evidence adds independent information only to the extent the
  markets are not correlated. With high correlation the "global evidence provides less new
  information" (JKP 2023, section I, around Proposition 3). `[V]`
- The ex-US data uses the same Compustat-style accounting and the same factor definitions, and
  starts mostly around 1986. For anomalies published before about 1990, the ex-US data **mostly
  lies after the US sample ended**. That means the ex-US sample is out-of-sample in time and in
  place, but it is also **inside the post-publication period**. So it mixes two things: a
  different country, and the post-publication era. The US decay test and the ex-US test overlap in
  calendar time. `[V]` for the 1986 start, `[U]` for the exact overlap per signal.
- For the newer anomalies (published in the 1990s and later), the ex-US sample contains many
  years from before publication. Those give a clean pre-publication ex-US test for the sign.
- Net: the international arm answers "does the effect exist outside the US?", not "does the US
  net-of-cost effect survive in 2026". It does not test H3, H4 or H5 as written.
- Only 4 of 11 survivors map. A test on 4 signals has little power per signal and cannot support
  a family-level claim about all 11.

### 3.3 Minimum detectable effect, forward test (analytic, not yet from code)

One-sided test at 5%, power 80%. The t-statistic of a mean return over T months is about
`SR_annual * sqrt(T/12)`, so the smallest annual Sharpe ratio detected is
`SR_min = (1.645 + 0.842) * sqrt(12 / T) = 2.487 * sqrt(12 / T)`.
For an equal-weighted pool of N=9 signals with average pairwise correlation rho, the pooled
Sharpe of the pool is `SR * sqrt(N / (1 + (N - 1) * rho))` when every signal has the same Sharpe.

| Months of forward data | Per signal, alone | Pool of 9, rho 0 | rho 0.2 | rho 0.4 |
|---|---|---|---|---|
| 12 | 2.49 | 0.83 | 1.34 | 1.70 |
| 24 | 1.76 | 0.59 | 0.95 | 1.20 |
| 36 | 1.44 | 0.48 | 0.77 | 0.98 |
| 60 | 1.11 | 0.37 | 0.60 | 0.76 |
| 120 | 0.79 | 0.26 | 0.42 | 0.54 |

Labels: the values are **analytic and illustrative**. rho = 0.2 is an assumption, not a measured
number (I read no returns). The calculation assumes normal, serially uncorrelated returns and a
known volatility. Newey-West standard errors and the winner's-curse effect make real power lower.
The lead should add a script that writes a version of this table to `results/` (using the
registered test and simulated returns, as `scripts/power_analysis.py` does) before v2 is fixed.

How this compares with the data: v1's own power table (`results/power_prereg.csv`, quoted in
`PREREGISTRATION.md` section 8) shows power of 0.03 at 24 months even at annual Sharpe 1.0, for a
single anomaly under multiple-testing correction. v1 post-publication Sharpe ratios of the
top survivors are about 1.0 to 1.55 (`docs/findings.md`), but they were **selected** for being
high, so their true Sharpe ratios are lower. v1's empirical Bayes keeps a mean of 43% of the raw
mean (`results/exploratory_shrinkage_summary.csv`, `mean_weight` 0.43). If the true Sharpe is
about half the observed, the pool of 9 needs at least 3 to 5 years at rho 0.2 to be detected.

**Consequence.** One calendar year of 2026 data can only confirm direction (pool mean positive) or
reject a very strong claim. It cannot give strong evidence. Strong evidence needs a cumulative
test across several releases (2026, 2027, 2028 ...), a fixed final horizon and an alpha-spending
rule.

## 4. Forward test logistics

### 4.1 OSAP release history

From https://www.openassetpricing.com/data/ `[V]` (the page lists exact dates only for the six
most recent; older ones are month and year):

| Release | Code | Date |
|---|---|---|
| October 2026 | 2.1.0 | 2026-10-28 |
| October 2025 | 2.0.0 | 2025-10-22 |
| October 2024 | 1.4.1 | 2024-10-14 |
| August 2024 | 1.4.0 | 2024-08-22 |
| August 2023 | 1.3.0 | 2023-08-16 |
| March 2022 | 1.2.0 | 2022-03-30 |
| April 2021 | 1.1.0 | April 2021 |
| March 2021 | 1.0.0 | March 2021 |
| July 2020 | 0.1.2 | July 2020 |
| May 2020 | 0.1.1 | May 2020 |

The Hugging Face README gives data-through dates: 2026.10 through 2025-12, 2025.10 through
2024-12, 2024.08 through 2023-12, 2023.08 through 2022-12, 2022.03 through 2021-12 `[V]`:
https://huggingface.co/datasets/OpenSourceAP/CrossSection/raw/main/README.md. The page says
nothing about a regular schedule `[V]`.

### 4.2 When would calendar 2026 appear?

The pattern since 2023 is one release a year covering the previous calendar year, published
between August and October of the next year. That points to roughly **August to October 2027**
for data through December 2026. Confidence: moderate for "within 2027", low for the month. There
is no commitment from the maintainers, the project is a volunteer effort `[U]`, and a dependency
change (CRSP, Compustat or WRDS) could delay it. The 2026.10 release already moved to CRSP v2 and
parquet only `[V]` (HF README), which is evidence that format changes happen.

**Recommendation.** Pre-register a cutoff, for example 2028-06-30. If no release with data
through at least 2026-12 exists by then, the forward test is reported as "not run" and is not
replaced by another dataset.

JKP is faster: its data is "updated through December 2025" as of an April 2026 news item `[V]`
(https://jkpfactors.com). That suggests JKP's 2026 data could come in about spring 2027 `[U]`.
But JKP has only 4 of 11 mapped signals, so it cannot replace the OSAP forward test.

### 4.3 Are definitions stable across releases?

No, and it has already touched the survivors.

- 2026.10 release notes: 26 of 212 predictors had R-squared below 95% against the previous
  vintage, 75% have R-squared above 98%. **ExchSwitch, one of our 11 survivors, is listed at
  81.7** (CRSP v2 SIC and exchange code migration). `[V]` (the fetch tool also flagged that
  the notes list 27 named signals while saying 26): https://huggingface.co/datasets/OpenSourceAP/CrossSection/raw/main/Release%20Notes%202026.10.md
- 2024.10 was a patch "fixing look-ahead bias in AnnouncementReturn" `[V]` (HF README). So
  **AnnouncementReturn, another survivor, was revised in the past.** Because v1 uses the 2026.10
  vintage, it is not affected now, but a later release can do the same.
- JKP changelog also revises past returns (section 2.4).

### 4.4 Handling revisions to pre-2026 data

Recommended rules (to be fixed in v2):

1. v1's history stays on 2026.10 (commit `dd1054254c4501776432caa6d7ce5ecd9586f6a9`). Nothing about
   v1 is recomputed.
2. The forward test scores **only months from 2026-01 onward** in the new release. Never mix new
   revised history into the v1 means.
3. For each of the 9 forward signals, compute the R-squared of its pre-2026 monthly long-short
   series in the new release against the same series in 2026.10 (this reads return values from
   the new release, but only for months already used in v1, and it should be done as a first
   step before looking at 2026 months. This is a **lead decision** about order and the sealed
   2026 months, see [DECISION D4]).
4. Declare in advance: if R-squared < 0.95 for a signal (the same threshold OSAP uses to flag
   "non-trivial revisions"), the signal is labelled "definition changed" and is scored separately,
   not in the primary pool.
5. Any signal whose end date moves earlier (as the OptionMetrics signals did) leaves the pool and
   is listed.

### 4.5 Which signals can be in the forward pool

Of the 11 gross survivors, **SmileSlope and dCPVolSpread end in 2023-01** (first written as December 2022; the data say 2023-01) (OptionMetrics
method change in March 2024) `[V]` (`docs/feasibility.md` section 1.2, from the 2026.10 release
notes). They cannot be in a 2026 test unless a later release restores them. The pool is therefore
**9 signals** (DivYieldST, AnnouncementReturn, AnalystRevision, VolumeTrend, ShortInterest,
STreversal, EarningsSurprise, ExchSwitch, Tax), plus the two net tests (ShortInterest,
VolumeTrend). These need a net cost, which needs the leg spreads for 2026 (section 5).
Whether the 2026 spread inputs exist in the new release is `[U]`.

## 5. Costs

| Source | What is public | Verdict |
|---|---|---|
| OSAP release | `BidAskSpread` (Corwin-Schultz), `Illiquidity` as signals in firm-level files. No turnover or effective spread in portfolio files. | Same proxy v1 used. Known to be biased up by 25 to 50 bps after 2003 versus TAQ (Chen-Velikov). `[V]` in `docs/feasibility.md` section 2. |
| Chen and Velikov (2023) | The paper says "LF spread data are available at http://sites.google.com/site/chenandrewy/code-and-data/". That page now only says code and data "are now found near the respective working paper or publication". Andrew Chen's publications page links, under "Zeroing in", "Data for low-frequency effective spreads" (a Google Drive file) and "Data for long-short returns" (a Google Drive file) `[V]`. | **New.** A stock-level LF spread file may exist and may beat the Corwin-Schultz proxy alone. In the paper, the average of four proxies (LF_ave) has the highest correlation with TAQ spreads. `[V]` Not downloaded. Contents, years (the paper's Table 1 correlations cover 1926 to 2017), format and licence are `[U]`. |
| Chen-Velikov high-frequency spreads | Code only (SAS, `chenandrewy/hf-spreads-all`). Needs WRDS (TAQ, ISSM, CRSP). | Not usable without WRDS. `[V]` (`docs/feasibility.md`). |
| JKP | No spread or turnover in factor files `[V]`. `bidaskhl_21d` is a stock-level characteristic needing WRDS. A cap-size universe split (Mega to Nano) is public and could serve as a **cost ranking** (small stocks cost more), not a cost estimate. | Not a cost source. Possible cost gradient for a decay-cost test. |

URLs: https://sites.google.com/site/chenandrewy/publications ,
https://sites.google.com/site/chenandrewy/code-and-data/ ,
https://www.federalreserve.gov/econres/feds/files/2020039pap.pdf (Table 1 note and Table 4).

The "Data for long-short returns" file on that page is a return file. Under the no-peek rule I did
not open it. Whether it contains 2024 to 2025 months is `[U]`. If the lead downloads the spread
file, it should be only the spread file, and the file list and columns should be checked first.
The Chen-Velikov authors are academics, not a vendor, but contacting them is outreach and needs
the owner's approval. I did not contact anyone.

## 6. Empirical Bayes in the literature

### 6.1 Jensen, Kelly and Pedersen (2023), hierarchical model

All `[V]` from the JKP paper (URL in section 3.1), Appendix B and section I.C.

- Model: factor return `f_i = alpha_i + beta_i * r_m + eps`. Alpha has a three-level structure
  `alpha_i = alpha_0 + c_j + s_n + w_i`, with `alpha_0 = 0`, cluster effect `c_j ~ N(0, tau_c^2)`,
  signal effect `s_n ~ N(0, tau_s^2)`, idiosyncratic `w_i ~ N(0, tau_w^2)`. Clusters are the 13
  themes. The "zero mean" prior is chosen "to enforce conservatism".
- Estimation: empirical Bayes by maximum likelihood on the marginal `alpha_hat ~ N(0, Omega +
  Sigma_hat / T)`, with betas treated as known. Not a full hyperprior. They note EB "relies on
  closed-form Bayesian updating".
- Scaling: each factor scaled to 10% annualised idiosyncratic volatility (so Sharpe-like units).
- Covariance `Sigma`: block equicorrelation by cluster (region-by-cluster in the global model);
  unbalanced panel handled with 10,000 bootstrap resamples of rows.
- Discovery rule: posterior `Pr(alpha_i <= 0 | data) <= 2.5%`, i.e. `z >= 1.96` on the posterior.
  Bayesian FDR reported.
- Estimated hyperparameters (Table I, monthly alpha): USA `tau_c` 0.35%, `tau_w` 0.21%; Developed
  0.24% and 0.18%; Emerging 0.32% and 0.24%; World ex-US 0.29% and 0.20%.
- Publication bias: they build priors from out-of-sample data only, or from Harvey-Liu-Zhu
  (2016) estimates. The US replication rate falls from 82.4% to 81.5% and, with extra
  conservatism, to 79.8%.
- Sensitivity: "robust to a wide range of hyperparameters (see Figure IA.6)" (Internet Appendix,
  which I did not read). `[U]` for the details.

### 6.2 Chen and Velikov (2023), empirical Bayes on Sharpe ratios

`[V]` from the Federal Reserve working paper (an earlier version of the JFQA article; numbers
differ from the JFQA abstract): https://www.federalreserve.gov/econres/feds/files/2020039pap.pdf ,
section 4.2.

- Unit: Sharpe ratio, not mean return. Observed `r_bar_i / sigma_i ~ N(mu_i / sigma_i, 1/sqrt(T_i))`
  with `sigma_i` treated as known.
- Prior: true Sharpe ratios are location-scale t, `t(mu_SR, sigma_SR, nu_SR)`. Three parameters.
  `nu_SR` is **fixed**, by hand, at several values (100 and 4 are reported). The other two are
  estimated by method of moments (grand mean = average Sharpe; scale = dispersion not explained by
  noise, floored at zero).
- Independence: they assume Sharpe ratios are uncorrelated across predictors.
- Result: with `nu_SR = 100` the dispersion of true Sharpe is 0.20 (annualised) against a
  mean standard error of 0.35, so shrinkage is large. The 80th and 90th percentile adjusted net
  post-publication-after-2005 returns are about 20 bps a month. For value-weighted
  implementations the estimated dispersion hits zero ("all value-weighted anomalies have the same
  true Sharpe ratios").
- When `nu_SR -> infinity` the posterior mean is the James-Stein-type `s_i * mu_SR + (1 - s_i) * r_i`
  with `s_i = (1/T_i) / (sigma_SR^2 + 1/T_i)`.

### 6.3 What v1 already does

`src/csa/stats/shrinkage.py` implements a normal-normal model on **mean returns in the input unit**:
`m_i ~ N(mu_i, se_i^2)`, `mu_i ~ N(mu0, tau^2)`, with `mu0` and `tau` by maximum likelihood on the
marginal and `tau^2 >= 0`. The module states that it treats the `m_i` as independent, so the
posterior standard deviations are too small. `results/exploratory_shrinkage_summary.csv` (labelled
EXPLORATORY, not pre-registered) gives, for the 208-anomaly gross family, `mu0` of 25.7 bps,
`tau` of 19.6 bps, a mean shrinkage weight of 0.43, and 105 signals with posterior probability
above 0.95 that the mean is positive (the BY survivors, 11, all pass). For the 22-signal net
primary family, `tau` is 68.9 bps and the mean weight is 0.86. `[V]` (files in this repo).

### 6.4 What must be fixed in advance

Because EB has been run once on the in-sample data, any EB used as evidence in v2 can only be
**confirmatory on data nobody has seen**: the forward months, or JKP. List to freeze:

1. Unit: mean return in bps or Sharpe ratio (JKP and Chen-Velikov both use a standardised unit;
   v1 uses means).
2. Prior family and `nu`: normal (v1, JKP) or t with fixed degrees of freedom (Chen-Velikov).
3. Grand mean: fixed at 0 (JKP, conservative) or estimated (v1, Chen-Velikov).
4. Hierarchy: flat (v1, Chen-Velikov) or clusters/themes (JKP). If themes, the cluster map must be
   a named file (JKP's Table IA.III, or OSAP's `Cat.Economic`).
5. Dependence: independent (v1, Chen-Velikov) or block equicorrelation (JKP).
6. Estimator: marginal MLE (v1, JKP) or method of moments (Chen-Velikov).
7. Which sample feeds the prior: full sample, or only data not used for the hypothesis (JKP
   publication-bias-robust version).
8. The discovery rule: posterior `Pr(mu_i > 0)` threshold (JKP uses 97.5%), or a shrunk-mean
   threshold.
9. The floor on `tau`, and what is reported if it hits zero (as Chen-Velikov report for
   value-weighted).
10. Which family: 208 gross, 22 net, or the 9-signal forward pool, and what happens when a signal
    drops out.

## 7. Recommendations

### 7.1 A concrete v2 design

**Principle.** v2 is a new pre-registered document with its own hash and tag, committed publicly
before any 2026 or international return is read. v1 stays frozen.

**Hypotheses and family.**

| ID | Hypothesis | Data | Test |
|---|---|---|---|
| F1 (primary) | The pooled gross return of the forward signals is positive in 2026 and later | OSAP next release, months 2026-01 on | Equal-weighted pool of the 9 gross survivors with 2026 data, one-sided stationary block bootstrap as in H5 (mean block 3 months, 10,000 reps), cumulative across releases |
| F2 (secondary) | ShortInterest is positive net of cost | same | One-sided Newey-West, net with the pre-registered cost rule |
| F3 (secondary) | VolumeTrend is positive net of cost | same | same |
| I1 (primary international) | The 4 mapped signals have positive long-short returns in `world_ex_us` (vw_cap), in the post-publication window and also in the pre-US-publication window | JKP | One-sided Newey-West per signal, plus the pooled sign test of the 4 |
| I2 (descriptive) | US decay is larger than ex-US decay (the Jacobs-Mueller pattern) | JKP, OSAP | Difference in post-publication change, US minus ex-US, on the 4 signals |
| E1 (estimator) | A pre-registered EB posterior for each of the 9 forward signals, fitted on v1 data only and scored on forward data | v1 plus forward | Predictive check: do forward means fall inside the posterior intervals, and is the pooled forward mean closer to the EB prediction than to the raw v1 mean |

H4 (cheaper anomalies decay more) is **not addressed by any of (a), (b), (c)** as specified. Say so
plainly in v2. One option is a JKP size-universe (Mega to Nano) version of the cost-decay link,
using universe as a public cost ranking. That is a different test and would need its own
pre-registration.

**Minimum detectable effect and "strong evidence".**

- MDE as in section 3.3: with 9 signals and rho 0.2, one year can detect only a per-signal
  annual Sharpe of 1.34 (analytic). Two years 0.95, three years 0.77.
- **Strong evidence** (pre-declared): F1 rejects at one-sided 5% on the cumulative sample **and**
  the pool mean is positive in at least two of the first three calendar years **and** the EB
  posterior for the pool has `Pr(mean > 0) >= 0.975`. Anything less is "directional" and labelled so.
- **Strong evidence against**: pooled mean below zero with a one-sided p below 0.05 for the
  opposite direction, cumulative.
- F2 and F3: strong only if significant after the Holm correction across F1, F2, F3 **and** the
  break-even cost exceeds the best available cost estimate. A single year cannot meet this.
- I1: strong if at least 3 of 4 mapped signals are positive in the ex-US post-publication window
  and the pooled sign test and pooled mean both reject at 5%. Four signals, so "directional"
  should be the expected label.

### 7.2 Decision points

**[DECISION D1] JKP licence (CC BY-NC) and the MIT repo.**
- Option A (recommended): use JKP, publish summary statistics only, state "JKP-derived tables are
  CC BY-NC 4.0, attribution Jensen, Kelly and Pedersen (2023)", never commit JKP data, keep the
  code MIT. Record in the pre-registration that the owner considers the repo non-commercial
  research and portfolio work, with the text of the NonCommercial definition quoted.
- Option B: ask the JKP authors in writing (needs the owner's approval, I did not contact them).
- Option C: skip the international arm.
Recommendation: A, and do B only if the owner wants certainty before publishing.

**[DECISION D2] How much weight to put on the international arm.**
- Option A (recommended): keep it, but label it a secondary, 4-signal, directional test, and say
  it cannot speak to H3, H4 or H5 (no mapping for ShortInterest or VolumeTrend).
- Option B: promote it to primary. Not recommended, power is too low and the mapping is
  approximate.
- Option C: drop it.

**[DECISION D3] Multiplicity across v2 primaries.**
- Option A (recommended): a fixed order (gatekeeping): F1 at 5%, then if F1 rejects, I1 and
  F2/F3 with Holm at 5% over those three.
- Option B: Holm across all of F1, F2, F3, I1 from the start.
- Option C: no correction (not recommended).

**[DECISION D4] Order of operations for the forward test.**
- Option A (recommended): in the new release, first read only the **pre-2026** months of the 9
  signals and compute R-squared against 2026.10; then freeze the pool; only then open 2026
  months. Log it as v1 did in `logs/holdout_unlocks.jsonl`. This opens pre-2026 data again but
  not new months.
- Option B: pre-declare the pool as all 9, with no revision filter.
- Option C: score only signals whose definition did not change, determined by the changelog,
  not by returns.
Recommendation: A, with C as the fallback if the lead prefers not to read returns at all.

**[DECISION D5] Forward horizon and spending rule.**
- Option A (recommended): cumulative test, looks at each release up to 3 calendar years (2026,
  2027, 2028), O'Brien-Fleming-style or fixed alpha spending (for example 0.01, 0.02, 0.02),
  with a hard stop date. State the rule and cutoff date in v2.
- Option B: single look at the first release containing 2026 (weak, directional only).
- Option C: open-ended (not recommended, invites optional stopping).

**[DECISION D6] Empirical Bayes status.**
The owner chose "exploratory now, registered in v2". Recommendation for the frozen estimator
(section 6.4): normal prior on Sharpe ratios (not means), grand mean estimated by MLE, flat
hierarchy (no themes), independence assumed, with a block-bootstrap check of the posterior
interval, `nu` fixed at 100 with `nu = 4` as a sensitivity, `tau` floored at 0 and reported
whenever it hits the floor, fitted on the full v1 family only. Alternative: JKP-style hierarchy
with `alpha_0 = 0` (more conservative). The more conservative variant should be the registered
primary only if the owner wants EB to act as a skeptic.

**[DECISION D7] Cost source for F2 and F3.**
- Option A (recommended): keep the Corwin-Schultz `BidAskSpread` (an upward-biased estimate of the bid-ask spread only, leaving out borrow fees, price impact and drift rebalancing) plus break-even cost, as in v1,
  so the forward test is comparable.
- Option B: add the Chen-Velikov LF spread file as a second cost scenario, **if** the lead checks it
  first (documentation, columns, years, licence) and it covers 2026. Likely not covering 2026
  `[U]`.
- Option C: ask the authors (needs the owner's approval).

**[DECISION D8] Missing release.** Cutoff date (recommended 2028-06-30) after which F1 to F3 are
reported as "not run". Option: extend once, with a logged deviation.

### 7.3 Honest risks

1. **The forward data may not arrive** by the cutoff. Probability moderate, not quantifiable
   from the record. The pre-registered "not run" outcome is acceptable, but then v2 delivers only
   the international arm and the EB estimator.
2. **The JKP terms may not cover a public repo.** The licence is NonCommercial and the boundary is
   `[U]`. Worst case the owner removes JKP-derived tables. The design should keep the JKP arm
   separable so nothing else breaks.
3. **Low power.** Even the cumulative forward test may end "directional". A null is "no strong
   evidence", not "no effect".
4. **Revisions.** AnnouncementReturn and ExchSwitch have already been revised. A later release
   can again move the pool. The revision rule (4.4) limits but does not remove this.
5. **Selection bias in the pool.** The 9 signals were chosen because they passed in 2000 to 2023.
   Winner's curse implies their forward mean should be lower than the v1 mean. A forward positive
   mean smaller than v1 is the expected result and should not be called a failure. Define it as
   such in v2.
6. **International independence.** Ex-US results are correlated with the US and cover the same
   post-publication years, so they add little independent evidence. They do not touch the net
   results.
7. **Cost data.** F2 and F3 depend on a spread proxy biased upward. A pass is informative, a fail
   is not conclusive.
8. **The 2026 months are not fully "blind".** Anyone can see 2026 market conditions. The test is
   blind to the anomaly returns only. v1 said the seal is procedural, and v2 inherits this.
9. **Vendor-file drift.** JKP files can be overwritten in place. Our checksums prove what we used,
   not that others can fetch it.

## 8. What I could not verify

- The exact text of JKP `DATA_LICENSE` beyond the CC notice, and `src/jkp/data/resources/README.md`.
- Whether `bkelly-lab/ReplicationCrisis` has a LICENSE file (the fetched page showed none).
- Regional replication percentages (JKP Figure 6) and the Internet Appendix.
- Whether JKP vintages are archived anywhere. None found.
- Per-signal ex-US start dates and the true construction match for DivYieldST, EarningsSurprise
  and Tax.
- The JKP release-notes HTML and the Factor Details XLSX (I used the PDF documentation).
- The manifest beyond characters 200,000 of 287,565.
- The Chen-Velikov LF spread file and the long-short return file (not downloaded, per the no-peek
  rule): contents, years, licence.
- Jacobs and Mueller (2020), and Chen and Welch (2026), beyond what `docs/literature.md` records.
- When OSAP will publish the next release, and whether the maintainers will keep the OptionMetrics
  signals ended.
- Whether the Federal Reserve working-paper numbers match the final JFQA numbers (they differ, per
  the JFQA abstract of 4 bps versus 8 bps).
