# Feasibility: data, costs, novelty and licence

Question: which published anomalies survive transaction costs, post-publication decay and
multiple-testing corrections, out of sample?

Written 2026-12-25 by the `prereg-researcher` worker. Every claim is marked
`[V]` (verified: I read it in the cited source) or `[U]` (unverified, or derived by me from
verified pieces, with the gap stated). No anomaly return file was downloaded. I loaded no
data. The only data-like file I opened was `SignalDoc.csv` (documentation, 183,100 bytes) so I
could count its rows and fields. Sources that were blocked or unreadable are listed at the end.

## 0. Summary of what turned out different from the brief

1. `[V]` The data is no longer on Google Drive. Since the October 2026 release it is parquet
   files on Hugging Face. Google Drive is only used for a few legacy items. Source:
   https://github.com/OpenSourceAP/CrossSection/releases/tag/v2.1.0 and
   https://huggingface.co/datasets/OpenSourceAP/CrossSection
2. `[V]` Stock-level signals (firm characteristics) ARE public without WRDS, for 209 of the 212
   predictors (all except Price, Size, STreversal). Stock-level RETURNS are not public.
3. `[V]` The "212 predictors, mostly through December 2025" part of the brief is right, with
   exceptions listed in section 1.2.
4. `[V]` The October 2026 OSAP portfolio files have no turnover and no spread columns, so
   costs cannot be read off the release. An old July 2020 release had two "PortCosts" files,
   whose contents I could not verify.
5. `[V]` A July 2026 paper by Chen and Welch ("What Useful Alphas?") already runs a close
   cousin of this project on the same OSAP data. This changes the novelty verdict (section 3).
6. `[V]` Only 6 of the 212 predictors were published in 2015 or later, and none in 2020 or
   later. There are no recent anomalies to test "truly out of sample" in the McLean-Pontiff
   sense. The out-of-sample window is time, not new signals.

## 1. DATA

### 1.1 Release identity

| Item | What I found | Source |
|---|---|---|
| Release name | "October 2026 Release" (also written 2026.10) `[V]` | https://www.openassetpricing.com/data/ |
| Code version | 2.1.0, GitHub release "CRSP v2 (CIZ) Migration + Annual Improvements", published 2026-10-27T22:04:59Z `[V]` | https://api.github.com/repos/OpenSourceAP/CrossSection/releases/tags/v2.1.0 |
| Tag commit | `9f053398c4995651d822e90d81526d0644c6f3e5` (tag `v2.1.0`) `[V]` | https://api.github.com/repos/OpenSourceAP/CrossSection/git/ref/tags/v2.1.0 |
| Website news entry | "2026-10-28: Data update (October 2026)" `[V]` | https://www.openassetpricing.com/data/ |
| Data branch | Hugging Face branch `Data-Release-2026.10`, commit `dd1054254c4501776432caa6d7ce5ecd9586f6a9`, last modified 2026-10-26 `[V]` | https://huggingface.co/api/datasets/OpenSourceAP/CrossSection/revision/Data-Release-2026.10 |
| `main` branch | Mirrors the latest release plus README; its commit moved to `ad1dfba5...` on 2026-10-28, so it can move again. Pin the release branch commit, not `main`. `[V]` | https://huggingface.co/api/datasets/OpenSourceAP/CrossSection |
| Predictor count | 212 predictors and 114 placebos. The HF release table says "212 predictors, 114 placebos; data through 2025-12". `[V]` | https://huggingface.co/datasets/OpenSourceAP/CrossSection/raw/main/README.md |
| My own count from `SignalDoc.csv` | 331 rows = 212 `Predictor` + 114 `Placebo` + 5 `Drop`. Of the 212: 165 labelled `1_clear`, 47 labelled `2_likely` in "Predictability in OP". `[V]` | `SignalDoc.csv` at the 2026.10 branch (sha256 below) |
| Firm-level files | `Predictors.parquet` has 209 predictors (omits Price, Size, STreversal) `[V]`. A code comment in the same README says "3 of the 211 in the 1.9 GB file", which is consistent with 209 signals plus the two id columns (`permno`, `yyyymm`), but that reading is mine `[U]`. | HF README, "File Directory" section |

Release cadence (useful for a forward test, section 3): 2023.08, 2024.08, 2024.10, 2025.10,
2026.10 `[V]` (HF README release table). Next release timing is `[U]`; it has been roughly
annual in October lately, but nobody has promised it.

### 1.2 End dates

`[V]` openassetpricing.com/data: "Most of the current data run through December 2025."
Exceptions (release notes, https://huggingface.co/datasets/OpenSourceAP/CrossSection/raw/main/Release%20Notes%202026.10.md):

- OptionMetrics signals CPVolSpread, dCPVolSpread, dVolCall, dVolPut, RIVolSpread, skew1,
  SmileSlope end December 2022 (taken from the August 2023 release; OptionMetrics changed methods
  in March 2024).
- Activism1, Activism2, Governance end 2007.
- PatentsRD ends 2006.
- ProbInformedTrading ends 2012.

Previous release 2025.10: "data through 2024-12" `[V]` (HF README table). So 2026.10 minus
2025.10 gives one clean extra year (2025), but see the revision warning in 1.6.

### 1.3 What is available WITHOUT WRDS

All of the following are on Hugging Face, no account needed `[V]` (openassetpricing.com/data/
"No account is needed" is stated on the HF side; the site says the same via the HF page).

| File (branch `Data-Release-2026.10`) | Size | Needs WRDS? | What it holds |
|---|---|---|---|
| `SignalDoc.csv` / `.parquet` | 183,100 bytes / 64 KB | No | One row per signal, 29 fields (see `literature.md`, section 8) |
| `Portfolios/Full Sets OP/PredictorLSretWide.parquet` | 1,439,671 bytes | No | Monthly long-short returns, one column per predictor, original-paper construction. Returns in percent. |
| `Portfolios/Full Sets OP/PredictorPortsFull.parquet` | 18.7 MB | No | Long format: signalname, port ("01".."10" and "LS"), date, ret, signallag, Nlong, Nshort |
| `Portfolios/Full Sets Alt/*.parquet` (deciles, quintiles, EW, VW, FF93 2x3, HoldPer 1/3/6/12, LiqScreen variants) | 13 to 26 MB each | No | Alternative implementations. Useful as cost and liquidity sensitivities. |
| `DailyPortfolios/*.parquet` | 182 to 324 MB each | No | Daily portfolio returns (signalname, port, date, ret) |
| `Firm Level Characteristics/Predictors.parquet` | 1,934,347,395 bytes | No for 209 signals | Stock-month panel: `permno`, `yyyymm`, one column per signal, unsigned |
| `.../signed_predictors_dl_wide.parquet` | 1.9 GB | No for 209 signals | Same, multiplied by `Sign` |
| `.../Placebos.parquet` | 1.0 GB | No for 113 placebos | Same layout (omits BidAskTAQ) |
| `PredictorSummary.xlsx` | 1.07 MB | No | Summary stats by predictor |

Needs WRDS `[V]`: Price, Size and STreversal firm-level signals (README: "You cannot access the
Predictors Price, Size, STreversal this way ... you need a WRDS account"), the BidAskTAQ
placebo, and anything that rebuilds signals or portfolios from raw CRSP/Compustat (the code
pipeline needs WRDS credentials). Source: HF README and
https://github.com/OpenSourceAP/CrossSection/blob/master/README.md.

What is NOT public in any file I could find `[V]` (by reading the file directory and column
documentation, not by opening the files): individual stock returns, market cap (Size is
omitted), prices, volume, bid and ask quotes, per-portfolio turnover, per-portfolio spreads.

Answer to "are stock-level or only portfolio returns public": portfolio returns (monthly and
daily) are public. Stock-level SIGNALS are public. Stock-level RETURNS are not.

### 1.4 Download details and pinning

- Host: Hugging Face dataset `OpenSourceAP/CrossSection`, https://huggingface.co/datasets/OpenSourceAP/CrossSection
  `[V]`. Not Google Drive any more. (The release notes still link a Google Drive folder for the
  August 2023 OptionMetrics signals, which the code uses.)
- Direct link pattern `[V]`: `https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/Data-Release-2026.10/<path with %20 for spaces>`
- Python: `huggingface_hub.hf_hub_download(repo_id="OpenSourceAP/CrossSection", repo_type="dataset", filename=..., revision="Data-Release-2026.10")`
  `[V]` (HF README). Pass the commit sha instead of the branch name to pin exactly. That is my
  recommendation, `[U]` that it behaves identically (standard HF behaviour, not tested here).
- Packages: `pip install openassetpricing` and the CRAN package `OpenSourceAP.DownloadR` `[V]`
  (OSAP README). The HF README says the package returns signed signals by default and that
  `dl_all_signals` needs WRDS (for Price, Size, STreversal).

Checksums I recorded (sha256, from the Hugging Face tree API for the 2026.10 branch,
https://huggingface.co/api/datasets/OpenSourceAP/CrossSection/tree/Data-Release-2026.10/...; the
LFS `oid` is the sha256 of the file) `[V]`:

| File | Bytes | sha256 |
|---|---|---|
| `Portfolios/Full Sets OP/PredictorLSretWide.parquet` | 1,439,671 | `fc01df25d4383153cb3ae9e0dd730cc34b6d15a5207abeff09f34beda45bca58` |
| `Portfolios/Full Sets OP/PredictorPortsFull.parquet` | 18,651,119 | `76599d94beab94cc8973d8a126e8efbed98ee79f677738c55b2389f17387ba96` |
| `Portfolios/Full Sets OP/PlaceboPortsFull.parquet` | 7,936,539 | `8dc456ba220c4baf41d087a6997a1706fea8426bdfb1a10e035023828a2e1911` |
| `Portfolios/Full Sets OP/PredictorSummary.xlsx` | 1,070,303 | `69bb3bcbbeadaec6c2052602b085a45c9a1c4629d9e93dc07270b59353616ad6` |
| `Portfolios/Full Sets Alt/PredictorAltPorts_DecilesVW.parquet` | 25,651,817 | `95409cb1014d6b20d5ddf0468e98baeb8fec68ef514bef0e777565eb884679a8` |
| `Portfolios/Full Sets Alt/PredictorAltPorts_HoldPer_12.parquet` | 18,785,280 | `c03f52909ada77c157a233d3315698d7132cbbed6789d94aae470d18d42d6fa2` |
| `DailyPortfolios/PredictorVW.parquet` | 252,316,520 | `edf0edfd61547286067e15df774bf80fac392d3a5bd304889436ea697777dc09` |
| `Firm Level Characteristics/Predictors.parquet` | 1,934,347,395 | `8ed1aae86e820bfe0233dcc49d8bee057e087c64afabd3a15dbe016d96171edd` |
| `SignalDoc.csv` (I downloaded this one, 183,100 bytes; it is small non-LFS text, so no oid on the API) | 183,100 | `0ceb11020c2138c2477b732948beaac2e67ccaad8428753e3a79af2bb5ea0178` (computed by me with `shasum -a 256`) |

The pipeline should store these in `data/manifest.json` and refuse to run if a downloaded file
does not match. `[V]` the sha256 values above; `[U]` that the existing manifest format already
fits (I did not touch it).

### 1.5 Terms of use and licence

- Data: CC BY 4.0 `[V]` (HF dataset card metadata `license: cc-by-4.0`, and README section
  "License": "The data are licensed under CC BY 4.0. Please cite the paper below").
  Citation: Chen and Zimmermann (2022), Critical Finance Review 11(2): 207-264.
- Code: GPL-2.0 `[V]` (GitHub API `license: gpl-2.0`; `LICENSE` file begins "GNU GENERAL PUBLIC
  LICENSE Version 2, June 1991").
- Underlying vendor data (CRSP, Compustat, IBES, OptionMetrics, 13F): the OSAP site and card say
  nothing I could find about vendor terms for the derived data. I make no claim either way.
  `[U]` Flag this to the user as a question, since their standing rule is "check terms first".
  In practice the data is published by the authors under CC BY 4.0 and is derived output, not
  raw vendor files; whether that is enough is a legal judgement I did not make.
- Ken French data library: use is allowed under conditions; "We do not allow redistribution of
  the data in any form, including in software that is distributed."; "this permission may be
  rescinded in the future"; copyright Eugene F. Fama and Kenneth R. French `[V]`
  (https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). It lists Fama/French
  3 factors, 5 factors (2x3) and the Momentum factor, plus short- and long-term reversal; the
  page showed "October 2026" as the latest month. That the factor files contain an RF column is
  `[U]` (the fetched summary did not list RF; I know the files do, but I did not read one). Do
  NOT commit French files. Use a download script (his files are zip CSV at the library URLs).

### 1.6 Data risks to put in the pre-registration

- `[V]` Each release revises history. 26 of 212 predictors had non-trivial revisions (R-squared
  below 95 percent against the previous vintage) in 2026.10 (release notes), e.g. PayoutYield,
  CompositeDebtIssuance, CitationsRD, IntanEP, High52, and ten industry-based signals after the
  CRSP v2 SIC code change. A "2025 holdout" built by differencing 2025.10 and 2026.10 would mix
  new months with revised old months. Compare like for like on the same vintage, or pre-register
  which vintage is authoritative.
- `[V]` 75 percent of predictors have R-squared above 98 percent between this and the last
  vintage, so most results do not move much (release notes, "The switch moves portfolio returns
  little").
- `[V]` The long-short sign is set from the original paper ("Long-short portfolios are signed
  using the original papers' results", HF README), and `signed_predictors` use the `Sign`
  column, "so that higher signal means higher in-sample mean return". Any test on the portfolios
  inherits a selection effect for in-sample periods; the sign is not fitted to post-sample data.
  The post-publication sign should therefore be a clean test.
- `[V]` Many signals use the Fama-French timing convention (annual accounting data lagged six
  months, used for 12 more). Some signals therefore reflect information up to 18 months stale
  (OSAP FAQ, https://www.openassetpricing.com/faq/). Decay measured around the publication date
  will depend on implementation timing.
- `[V]` Only 6 of 212 predictors are published 2015 or later and sample end years run 1968 to
  2014 (my count from `SignalDoc.csv`). For most signals the post-sample window is 10 to 50
  years long.
- `[V]` There is a hidden data-snooping channel: the 212 are "predictors" because the original
  papers found them predictive (165 labelled clear, 47 likely). The population is selected on
  in-sample success. Section 3 and `literature.md` discuss this.

## 2. COSTS (the main risk)

### 2.1 What the OSAP release gives for costs

Verified negative results (searched or read; absence of a feature is hard to prove, so each is
stated with what I actually looked at):

- `[V]` The documented columns of the monthly portfolio files are signalname, port, date, ret,
  signallag, Nlong, Nshort (HF README "Data Format"; release notes "Directory"). No turnover, no
  spread. `signallag` is the portfolio's average lagged SIGNAL, not a trading statistic.
- `[V]` In the portfolio code (`Portfolios/Code/01_PortfolioFunction.R`, `00_SettingsAndTools.R`,
  `20_PredictorPorts.R`, `11_ProcessCRSP.R` on the master branch) a case-insensitive search for
  "turnover", "cost", "spread" returned zero hits. Turnover file names in the repo are only
  asset-turnover signals.
- `[V]` Daily portfolio files have only signalname, port, date, ret.
- `[V]` Alternative portfolios do give cost-relevant sensitivities WITHOUT turnover:
  `HoldPer_1/3/6/12` (signal updating period of 1, 3, 6, 12 months), and `LiqScreen_*`
  (`ME_gt_NYSE20pct`, `NYSEonly`, `Price_gt_5`, `VWforce`). Source: release notes "Full Sets Alt".
  These are crude, but they let us show how returns change when strategies trade less often or
  avoid small stocks, using only public files.
- `[V]` The 2020.07 release had a `PortCosts/` folder with two parquet files,
  `allportretdeccost.parquet` (50,710,404 bytes) and `allportretdecvwcost.parquet`
  (53,086,335 bytes), listed at
  https://huggingface.co/api/datasets/OpenSourceAP/CrossSection/tree/2020.07/PortCosts, and the
  HF release table says the release "adds trading-cost portfolios (PortCosts/)". `[U]` Their
  columns, cost definition, and end date are unknown to me (the 2020.07 README is "Entry not
  found", and reading them would mean opening return data). They are probably decile portfolio
  returns net of the Novy-Marx and Velikov style costs (the names suggest it), ending before
  2020 at the latest. They could still help to validate our own cost model on 1963-2019. The
  user should decide whether reading just the parquet schema (a footer read) is acceptable.

### 2.2 Chen and Velikov spreads

- `[V]` The high-frequency effective spreads (from Daily TAQ, Monthly TAQ and ISSM, 1983 on) are
  NOT public as data. Only the code is public:
  https://github.com/OpenSourceAP/CrossSection/tree/master/Signals/pyCode/PrepScripts/taq-chen-velikov
  (SAS scripts) and https://github.com/chenandrewy/hf-spreads-all (cited in the JFQA paper). It
  runs on the WRDS cloud (about 1 hour per its README) and needs TAQ, ISSM and CRSP. WRDS is
  required.
- `[V]` The JFQA paper says: "We make our combined low-frequency measure available at
  https://sites.google.com/site/chenandrewy/" and "LF spread data is at
  https://sites.google.com/site/chenandrewy/" (Table 1 note, JFQA printed page 975).
  `[V]` On 2026-12-25 that page's Working Papers and Publications listing did not show a spread
  file, `/data` returned 404, and `/code` listed unrelated tools. `[U]` So it may exist on a
  sub-page I could not reach, or it may have been removed. Not found, not proven absent. Ask
  the user whether to email the author (the standing rule says never contact vendors; an
  academic author is not a vendor, but it is still outreach, so it is the user's call).
- `[V]` The replication repo https://github.com/velikov-mihail/Chen-Velikov is MATLAB, needs the
  Novy-Marx and Velikov AssayingAnomalies toolkit, and needs `hf_monthly.csv` produced on WRDS.
  Its GitHub licence field is empty (no licence), so we cannot reuse the code.
- `[V]` The public firm-level panel includes a spread proxy. `BidAskSpread` in `SignalDoc.csv` is
  "Effective bid ask spread based on Corwin-Schulz scaled by stock price" (Amihud and Mendelsohn
  1986 is the cited paper, but the implementation is Corwin-Schultz). `Illiquidity` is Amihud's
  measure. Both are in the 209 downloadable signals, I believe `[U]` (SignalDoc lists them as
  Predictors, and only Price, Size, STreversal are excluded; I did not open the panel).
  Caveat `[V]`: Chen and Velikov, Section II, report that all four low-frequency spread proxies
  they test, including the high-low (Corwin-Schultz) one, are biased upward by 25 to 50 bps
  after 2003 relative to TAQ spreads (JFQA pp. 974-975, Figure 2). So a cost model built on the
  public `BidAskSpread` would overstate costs after 2003, which pushes net returns down. State
  that as a limit, not a fix.

### 2.3 Can turnover be derived from public data?

Idea `[U]` (my derivation, not verified by running anything): the firm-level signal panel plus
the portfolio rules in `SignalDoc.csv` (`LS Quantile`, `Quantile Filter`, `Portfolio Period`,
`Start Month`, `Stock Weight`, `Sign`, `Filter`) are enough to rebuild portfolio MEMBERSHIP for
many signals without WRDS. The membership change from month to month gives equal-weighted
turnover. Then the published `Nlong` and `Nshort` give a check: our rebuilt leg sizes must match
the published ones. That is a built-in validation that does not need returns.

Limits `[U]`:
- Value-weighted portfolios (28 of 212 signals use `VW` in `SignalDoc.csv`, my count) need market
  cap, which is not in the panel (Size is excluded). Those signals would need a different
  approach (skip them, or use the VW portfolio files only for gross returns).
- Equal-weighted turnover from membership changes ignores within-leg weight drift. It is an
  approximation of the turnover Chen and Velikov measure (they track weights).
- Some signals use filters (price, NYSE breakpoints, size) that need CRSP fields not in the
  panel. Check `Filter` and `Quantile Filter` per signal (`Quantile Filter` is "NYSE" for 5
  signals, my count).
- Rebuilding membership is a re-implementation. The OSAP R code is GPL-2.0, so write our own
  from the SignalDoc description and the paper text; do not copy or translate their code.

### 2.4 Proposed cost design (nothing invented)

(a) Break-even cost. For each anomaly, break-even one-way cost c* = mean gross long-short
return / (two-sided turnover). Needs turnover. Comes from the derived membership turnover in
2.3, or from nothing at all if that fails. Report c* in bps and compare it with published
cost scales below. This avoids picking a cost level.

(b) Published reference points (all read directly, JFQA 2023 Table 2, p. 978, 204 anomalies,
bps per month except turnover in percent per month):

| Panel A, original implementations | Gross | 2-sided turnover | Avg spread paid (bps) | Return reduction | Net |
|---|---|---|---|---|---|
| In-sample | 68 | 39 | 206 | 74 | -7 |
| Post-publication | 28 | 40 | 85 | 30 | -1 |
| Post-pub and post-2005 | 19 | 41 | 68 | 24 | -5 |

Panel B (cost-mitigated, selected on in-sample net return): post-pub and post-2005 gross 9,
turnover 17, spread paid 40, reduction 5, net 4. Panel C (value-weighted only): net -2. `[V]`

Limits `[V]`: costs are effective half spreads, not price impact or short-sale fees. Short-sale
costs 10 to 20 bps per month are cited from Cohen, Diether and Malloy (2007) and Drechsler and
Drechsler (2016) and "would likely wipe out the remaining profits" (JFQA p. 970). Their cost
mitigations are selected in-sample (a data-mining risk they address). Novy-Marx and Velikov (2016)
used low-frequency spreads that Chen and Velikov say are biased upward post-2003.

(c) Cost uncertainty as a grid, not a point. Do not invent per-anomaly costs. Run a small grid
of one-way cost levels and show where each anomaly's net return crosses zero (that is the
break-even in (a)). Anchor the grid to the published average spreads paid (68 to 206 bps in the
table, which are the paid spreads under original implementations; the cost per unit traded is
half of this on one side) and label the grid as an assumption, not a measurement. `[U]` The
grid levels themselves are the user's choice.

(d) Per-anomaly published costs. Novy-Marx and Velikov (2016) covers 23 anomalies (per Chen and
Velikov WP p. 6, "twenty-three of the best known, and strongest performing"). I could not read
their per-anomaly table (the PDF and NBER pages returned 403). `[U]` So per-anomaly NMV cost
numbers are not in this document. Chen and Velikov have per-anomaly figures in their appendix
and replication outputs but I did not find a downloadable per-anomaly table `[U]`.

Verdict on costs: costs-net per anomaly CAN be approximated from public data only with a
re-implementation and a proxy spread, both with stated errors. The authors' own spread and
cost series need WRDS. If the user wants costs net of TAQ-based spreads for 2006 to 2025, we
need either a WRDS account, a different public cost source (not found), or to ask the author
for the combined spread file.

## 3. NOVELTY

Papers read, with where I read them (details and numbers in `literature.md`):

- McLean and Pontiff (2016, JF): read the full text (gwern.net copy of the JF PDF) `[V]`.
- Harvey, Liu and Zhu (2016, RFS): read the first pages of the text (sribd copy) `[V]`.
- Hou, Xue and Zhang (2020, RFS): abstract only, via IDEAS `[V]` (abstract), full text not read.
- Chen and Zimmermann (2022, CFR): Fed discussion paper page (paraphrased abstract) plus
  OSAP README and HF docs `[V]` (abstract level only).
- Chen and Velikov (2023, JFQA): read the full open-access JFQA PDF and the May 2020 working
  paper intro, Section 2 and conclusion `[V]`.
- Jensen, Kelly and Pedersen (2023, JF): abstract only (IDEAS) `[V]`.
- Chen (arXiv 2206.15365, v10, 19 Nov 2025): abstract level only `[V]`.
- Chen and Welch (arXiv 2607.06502, 7 Jul 2026): read the first 11 of its pages including the
  abstract, introduction, data and Section 3 `[V]`.

### 3.1 What exists already

1. Costs plus decay plus post-2005 plus data mining, on the same OSAP signals, with TAQ spreads:
   Chen and Velikov (2023). 204 anomalies, average net expected return about 4 bps per month,
   strongest at best 10 bps after data-mining control. `[V]`
2. Post-2005 non-micro-cap, with empirical Bayes shrinkage, on the OSAP long-short portfolios:
   Chen and Welch (2026), median 7 bps per month. `[V]` Their transaction-cost treatment is a
   remark ("even minimal transaction costs would have eliminated even this"), not a modelled
   per-anomaly cost. Their abstract says "even modest allowances for luck or transaction costs
   would have eliminated even these 7 bp." `[V]`
3. Multiple testing: HLZ 2016 (t above 3.0), HXZ 2020 (hurdle 2.78), and the counter-argument
   from Chen (2025/2026, FDR bounded at 25 percent in eight of nine studies, 9 percent with a
   tighter bound) and Jensen, Kelly and Pedersen 2023 (Bayesian, most factors replicate). `[V]`
4. Post-publication decay: McLean and Pontiff 2016: 26 percent lower out of sample, 58 percent
   lower post-publication, 97 predictors, sample ends 2013. `[V]` Chen and Velikov: roughly 50
   percent decay on 204 anomalies, 72 percent if post-publication is limited to post-2005, 93
   percent after costs. `[V]`

### 3.2 Honest verdict

A straight replication of "which anomalies survive costs, decay and multiple testing" on the
2026.10 data would be a replication of Chen and Velikov (2023) plus Chen and Welch (2026) with
three extra years. The answer is already known in aggregate (close to zero for the average
anomaly). An additional finding of "still near zero" is a defensible but small contribution.
I would label it a replication and extension, not a discovery. The part that could still be
new is the heterogeneity: which specific anomalies (if any) survive, and how robust that list
is to cost assumptions. Chen and Welch find a handful of profitability and financing signals
still earn modestly more post-2005 among non-micro stocks (their Table 2 `[V]`), but they do not
net out costs per anomaly. Chen and Velikov say the strongest anomalies net at best 10 bps
after data mining (JFQA abstract `[V]`). So even that list is probably small.

### 3.3 Sharper options (each with what it needs)

Option A: a pre-registered forward test. Freeze a procedure and a signal list now, write the
pre-registration (hash of the code, the rule for each test, the data vintage), publish it with a
timestamp, and then evaluate on data that did not exist yet.
- Honest limit: the OSAP 2025 months are already public today (release 2026.10, released
  before this document), so a 2025 holdout is not blind. The Chen and Welch paper of July 2026
  has already looked at post-2005 data (their end date I did not read, `[U]`). A genuinely
  blind window would be calendar 2026, available when OSAP publishes its next release
  (expected around October 2027, `[U]`, not promised).
- Data needed: OSAP 2026.10 for fitting (data to 2025-12) and the next release for testing. No
  WRDS. The test is only as good as 12 months of data. Rough power `[U]` (my arithmetic from a
  verified input: Chen and Velikov say the standard error on one anomaly's mean return is
  around 40 bps per month for a 15-year sample, WP p. 4): scaling by the square root of the
  sample length gives roughly 40 x sqrt(180/12) = about 155 bps for a 12-month window. One
  anomaly cannot be tested alone. Only a pooled statistic (for example the average across
  predictors, or across a pre-registered subgroup) has any power. State this up front.
- Intermediate version that is honest: a pseudo-out-of-sample design on 2025.10 (data to
  2024-12): pre-register on the 2025.10 vintage, then score on the 2025 months in 2026.10,
  accepting that it is not blind and that the vintages differ.

Option B: cost-net decay with explicit cost uncertainty. Build the break-even cost c* for each
anomaly (2.4a), then report, per anomaly and pooled, the share of anomalies with positive
post-publication, post-2005 net return for each cost level in a grid (2.4c), with the paired
uncertainty from the cost-proxy bias (the public `BidAskSpread` proxy is biased up by 25 to 50
bps after 2003 per Chen and Velikov). Output is a map, not a verdict. This is the closest to
the stated question and it is partly new because Chen and Welch do not model costs and Chen and
Velikov select the best mitigation in-sample on WRDS data.
- Data: OSAP signals and portfolios (public) plus a re-implemented turnover (2.3). Verification
  that the re-implementation works: compare rebuilt `Nlong` and `Nshort` with the published
  ones. Risk: if the rebuild does not match for many signals, restrict to those that do.
- Costs of this option: the biggest risk of the project. Mitigation: pre-register what happens
  if fewer than a stated number of signals pass the membership check.

Option C: a single testable hypothesis, "post-publication decay is larger for cheap-to-trade
anomalies than for expensive ones". Use the public `BidAskSpread` and `Illiquidity` panels to
assign each anomaly its average spread and Amihud illiquidity (mean over the stocks in its
extreme legs), and test whether decay (post-publication mean over in-sample mean) correlates with
that cost bucket across anomalies.
- Prior art `[V]`: McLean and Pontiff already show post-publication returns are higher for
  portfolios concentrated in stocks with high idiosyncratic risk and low liquidity (abstract). The
  anomaly-level version across 212 signals with spread buckets is incremental. A related
  gross-versus-net blog claim exists in my search results, but it is a weak secondary source
  (agentik.blog) and I did not read it, so I make no claim from it `[U]`.
- Data: all public if the panel includes the two columns `[U]` (would need a one-column read of
  the 1.9 GB file, via `columns=` on a `hf://` path, to confirm).

My ranking: B is closest to the question and does not claim more than the data allows; C is a
cheap add-on to B (it uses the same proxy); A is worth doing for credibility, and cheap to
pre-register now, but cannot be evaluated blind until about late 2027. Recommend B as the core,
C as one pre-registered hypothesis inside it, and A as an explicitly labelled forward registry.

## 4. LICENCE

- OSAP code: GPL-2.0 `[V]`. This repo is MIT. GPL-2.0 is not compatible with relicensing copied
  code as MIT. So: do not copy, translate or closely paraphrase files from
  `OpenSourceAP/CrossSection`. Reading it to understand definitions is fine; our code must be
  written from the paper text and from `SignalDoc.csv`.
- OSAP data: CC BY 4.0 `[V]`. Allowed: download, use, transform, publish derived results, with
  attribution (cite Chen and Zimmermann 2022). Allowed to redistribute under CC BY 4.0, but our
  rule in `data/` is: do not commit it; commit the manifest, the hashes and the download script.
  Only small sample files may be committed, and those should be synthetic or a trivial slice. I
  recommend not committing any slice of vendor-derived data, to be safe `[U]`.
- Chen-Velikov code: no licence on GitHub `[V]`. Treat as all rights reserved. Do not reuse.
- Ken French data: no redistribution `[V]`. Download script only.
- Papers: cite them; do not copy text or tables. Chen and Velikov (JFQA 2023) is CC BY 4.0
  open access `[V]` (stated on the PDF's first page), so quoting their numbers with attribution
  is fine.

## 5. Decisions the lead needs from the user, with my recommendation

1. Scope. Replication-and-extension, or only the pre-registered forward test? Recommend:
   Option B as the main study, with C inside it as one hypothesis and A as a registry. Reason:
   the plain replication is already published (Chen and Velikov 2023; Chen and Welch 2026).
2. Cost source. Use the public Corwin-Schultz `BidAskSpread` proxy and a cost grid, accepting
   upward bias after 2003? Recommend yes, labelled as an upward-biased estimate of the bid-ask spread only (it leaves out borrow fees, price impact and drift rebalancing), with break-even
   cost as the headline instead of a net return at one assumed cost. Do not invent per-anomaly
   costs.
3. Outreach. Ask Andrew Chen whether the combined low-frequency spread file is still available?
   Recommend yes, one short email, because it would let us use his cost series without WRDS. This
   is the user's decision (contacting people).
4. WRDS. Does the user have WRDS (via a university)? If yes, TAQ-based spreads for 2006 to 2025
   and the three missing signals are possible. Recommend: plan the project to work without it
   and treat WRDS as an upgrade.
5. 2020.07 `PortCosts` files. Allow reading only the parquet schema (column names) to learn
   what they hold? Recommend yes, schema only, no rows.
6. Vendor terms. Does the user want a closer check of whether republishing OSAP-derived results
   (not data) is fine under CRSP and Compustat terms? Recommend: results and charts only, no
   data files in the repo, which is also the user's existing rule.
7. Holdout. Accept that a blind holdout is only calendar 2026 (next OSAP release, `[U]` about
   October 2027), and meanwhile pre-register on the 2025.10 vintage as pseudo-out-of-sample?
   Recommend yes, and call the pseudo test pseudo.
8. Vintage. Pin 2026.10 (commit `dd10542...`) as the analysis vintage and 2025.10 only for the
   pseudo-holdout comparison. Recommend yes.

## 6. Sources I could not read

- McLean-Pontiff abstract page on Wiley (403); read the gwern.net copy of the JF PDF instead.
- NBER pages (403): Novy-Marx and Velikov 2016 full text; HLZ NBER abstract (read the sribd copy
  of the RFS paper instead); NBER JKP page (read the IDEAS abstract instead).
- Chen and Zimmermann (2022) full text: not read; used the Fed discussion-paper page abstract
  (paraphrase only) and the OSAP/HF docs.
- Chen (2025) arXiv full text: only the abstract summary was returned to me.
- Per-anomaly tables in Novy-Marx and Velikov (2016) and in the Chen-Velikov appendices: not
  read.
- Hugging Face `PortCosts` file contents and the Predictors panel schema: not opened by design.
