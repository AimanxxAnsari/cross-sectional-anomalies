# Literature notes

Written 2026-12-25 by the `prereg-researcher` worker for the question "which published
anomalies survive transaction costs, post-publication decay and multiple-testing corrections,
out of sample?" Each number below was read in the source named next to it. `[V]` means I read it
in that source. `[U]` means unverified, secondary, or derived by me. Page numbers are printed
page numbers where I could see them, otherwise section names. Companion file: `feasibility.md`.

## 1. McLean and Pontiff (2016)

Citation: McLean, R. David and Jeffrey Pontiff (2016). "Does Academic Research Destroy Stock
Return Predictability?" Journal of Finance 71(1): 5-32. doi:10.1111/jofi.12365.
Read: full text, copy at https://gwern.net/doc/economics/2016-mclean.pdf `[V]`.

What it does: 97 cross-sectional predictors from peer-reviewed finance, accounting and
economics papers. Compares each predictor's long-short return in three windows: original
sample, post-sample but pre-publication, and post-publication. The pre-publication
out-of-sample window is used as an upper bound for data-mining bias.

Sample: 97 predictors (68 finance journals, 27 accounting, 2 economics); sample ends in 2013;
mean publication year 2000, median 2001 (Table I) `[V]`.

Key numbers `[V]` (abstract and Table I):
- Portfolio returns are 26 percent lower out of sample and 58 percent lower post-publication.
  The 26 percent is an upper bound on data-mining effects. The publication effect is about 32
  percent (58 minus 26).
- Mean monthly portfolio return (percent), Table I: in-sample 0.582, out-of-sample 0.402,
  post-publication 0.264. Mean observations: 323, 56 and 156 months.
- Post-publication declines are larger for predictors with higher in-sample returns. Returns
  are higher for portfolios concentrated in stocks with high idiosyncratic risk and low
  liquidity. Predictor portfolios show higher correlation with other published predictors after
  publication.
- Turnover, dollar volume and short interest rise post-publication (conclusion).

Relevance and limits: This is the decay design we would reuse. Limits: ends in 2013 (so no
post-2005 high-frequency-trading era in depth, no recent years); gross returns, no trading
costs; the three-window design requires a publication date, which `SignalDoc.csv` provides
(`Year`) but the decay results depend on the exact date definition (they use the journal cover
date, with one variation). Chen and Velikov (section 5) replicate its main result with
roughly 50 percent decay on 204 anomalies.

## 2. Harvey, Liu and Zhu (2016)

Citation: Harvey, Campbell R., Yan Liu and Heqing Zhu (2016). "... and the Cross-Section of
Expected Returns." Review of Financial Studies 29(1): 5-68.
Read: the RFS text via https://sribd-kaizhang.github.io/quantdoc/pdf/and_the_cross-section_of_expected_returns.pdf
(first 4 pages and the multiple-testing section) `[V]`.

What it does: collects published factors, builds a multiple-testing framework (Bonferroni,
Holm for family-wise error; Benjamini-Hochberg-Yekutieli for false discovery rate), and gives
a time-varying minimum t-statistic hurdle.

Sample: "we focus on 313 articles, among which are 250 published articles. We catalogue 316
different factors" (63 working papers in the set); the factor data are on Campbell Harvey's
web page (Factor-List.xlsx), cited in the paper's acknowledgement note `[V]`.

Key numbers `[V]`:
- Abstract: "A new factor needs to clear a much higher hurdle, with a t-statistic greater than
  3.0. We argue that most claimed research findings in financial economics are likely false."
- Bonferroni benchmark t-statistic starts at 1.96 and "increases to 3.78 by 2012. It reaches
  4.00 in 2032" (p. 24 of the RFS version, extrapolated on 2003 to 2012 factor production).
- The cutoffs for Holm and BHY are lower than Bonferroni (BHY the most lenient). The paper's
  main results use 5 percent for Holm (family-wise) and 1 percent for BHY (false discovery),
  stated in the section on benchmark t-statistics.

Relevance: this is the multiple-testing arm we must pre-register: which correction, which
family, and what counts as the number of trials. Limit: the count of trials is unobservable
(they admit "many more factors have been tried but did not make it to publication", p. 1), and
Chen (arXiv 2206.15365) argues their conclusion confuses "insignificant" with "false" `[V]`
(abstract summary).

## 3. Hou, Xue and Zhang (2020)

Citation: Hou, Kewei, Chen Xue and Lu Zhang (2020). "Replicating Anomalies." Review of
Financial Studies 33(5): 2019-2133. Read: abstract only, at
https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html `[V]`. I did not read the full
text.

What it does: replicates a library of anomalies, with microcaps mitigated by NYSE breakpoints
and value-weighted returns.

Key numbers `[V]` (abstract): "65% of the 452 anomalies in our extensive data library,
including 96% of the trading frictions category, cannot clear the single test hurdle of the
absolute t-value of 1.96. Imposing the higher multiple test hurdle of 2.78 at the 5%
significance level raises the failure rate to 82%. Even for replicated anomalies, their
economic magnitudes are much smaller than originally reported. In all, capital markets are more
efficient than previously recognized."

Relevance: shows that implementation (value weights, NYSE breakpoints) matters a lot. The OSAP
`Full Sets Alt` files let us show the same sensitivity (VW and NYSE variants) without WRDS.
Caveat from OSAP's own docs `[V]` (HF README, "Placebos"): "Hou, Xue, and Zhang's 'failed
replications' are mostly tests that were never shown to be predictive previously", because the
452 includes 114 placebos that OSAP separates out. Compare counts carefully.

## 4. Chen and Zimmermann (2022)

Citation: Chen, Andrew Y. and Tom Zimmermann (2022). "Open Source Cross-Sectional Asset
Pricing." Critical Finance Review 11(2): 207-264 (volume and pages as in the OSAP README and
Chen-Velikov 2023 reference list; one search snippet printed "27(2)" which I treat as an
error). Fed discussion paper FEDS 2021-037, doi:10.17016/FEDS.2021.037. Read: the Fed page
abstract (paraphrased by the fetch tool) `[V]` at
https://www.federalreserve.gov/econres/feds/open-source-cross-sectional-asset-pricing.htm, plus
the OSAP README and Hugging Face docs. Full text not read.

What it does: data and code that replicate about 319 predictors from earlier meta-studies;
compares replicated t-statistics with the original papers.

Key numbers `[V]` (Fed page, paraphrase): of 161 predictors that were clearly significant
originally, 98 percent of the reproduced long-short portfolios have t above 1.96. For 44
predictors with mixed prior evidence, reproductions average t of about 2. A regression of
reproduced on original t-statistics has slope 0.90 and R-squared 83 percent. Mean returns rise
monotonically with signals. The remaining 114 characteristics were either insignificant
originally or modifications by Hou, Xue and Zhang, and are almost always significant when the
original was. (That "114" matches the 114 placebos in the 2026.10 release.)

Relevance: this is our data source. In the 2026.10 release the sample is 212 predictors, not
the 205 of the Fed page (the repo has grown) `[V]`. A replication rate near 98 percent on
clear predictors means our "in-sample" starting point is approximately the published
performance, which is good for a decay test.

## 5. Chen and Velikov (2023)

Citation: Chen, Andrew Y. and Mihail Velikov (2023). "Zeroing In on the Expected Returns of
Anomalies." Journal of Financial and Quantitative Analysis 58(3): 968-1004.
doi:10.1017/S0022109022000874. Open access (CC BY 4.0, stated on the first page). Also FEDS
2020-039 (May 2020; 120 anomalies in that version). Read: the full JFQA PDF
(https://www.cambridge.org/core/services/aop-cambridge-core/content/view/945133D5A3ECEEAF466AEE91551FD225/S0022109022000874a.pdf/zeroing-in-on-the-expected-returns-of-anomalies.pdf),
and the FEDS 2020-039 working paper (introduction, Section 2, conclusion) `[V]`.

What it does: 204 anomalies from the OSAP set, long-short portfolios, costs measured as half
the effective bid-ask spread each time a weight changes; high-frequency spreads from TAQ and ISSM
when available (1983 on) and an average of four low-frequency proxies before; up to 21
cost-mitigated implementations per anomaly, chosen on in-sample net return; post-publication
and post-2005 windows; out-of-sample sorting and empirical Bayes for data mining.

Key numbers `[V]` (JFQA abstract and Table 2, page 978; bps per month unless stated):
- Abstract: average anomaly expected return net of costs, post-publication and modern era is
  "a measly 4 bps per month"; the strongest anomalies "net, at best, 10 bps after controlling
  for data mining"; combination methods "net around 20 bps".
- Table 2, original implementations: gross return 68 in-sample, 28 post-publication, 19
  post-publication and post-2005. Two-sided turnover (percent per month) 39, 40, 41. Average
  spread paid 206, 85, 68. Return reduction 74, 30, 24. Net return -7, -1, -5.
- Table 2, cost-mitigated selected in-sample (Panel B): net 44 in-sample, 9 post-publication, 4
  post-publication and post-2005 (gross 61, 16, 9; turnover 16, 17, 17).
- Table 2, value-weighted only (Panel C): net 35, 1, -2.
- Introduction (p. 970): gross return decay is "roughly 50%" post-publication, 72 percent if
  limited to post-2005, 93 percent after total trading costs; the 90th percentile anomaly
  produces about 6 bps per month.
- Low-frequency spread proxies are biased upward by 25 to 50 bps after 2003 relative to TAQ
  (pages 974-975, Figure 2). Short-sale costs of 10-20 bps per month are not included (p. 970).
- The 2020 working paper's headline differed: 120 anomalies, 8 bps per month, 66 bps gross
  (FEDS 2020-039, abstract and Figure 1) `[V]`. Do not mix numbers across versions.

Data and code `[V]`: code at https://github.com/velikov-mihail/Chen-Velikov (MATLAB, no licence
shown on GitHub) and https://github.com/chenandrewy/hf-spreads-all (HF spreads, needs WRDS).
Low-frequency spread data was said to be available at
https://sites.google.com/site/chenandrewy/, which I could not find on 2026-12-25 `[V]` (not
found), `[U]` (whether it exists elsewhere).

Relevance: this is the closest prior work. It already answers the question in aggregate. What
this project could add is covered in `feasibility.md`, section 3. Limit stated by the authors:
costs are effective half spreads, a lower bound; price impact and short-sale costs are omitted.

## 6. Jensen, Kelly and Pedersen (2023)

Citation: Jensen, Theis Ingerslev, Bryan Kelly and Lasse Heje Pedersen (2023). "Is There a
Replication Crisis in Finance?" Journal of Finance 78(5): 2465-2518 (volume, issue and pages
per the CBS research listing in my search results; DOI 10.1111/jofi.13249 in the same
listing, `[U]` for the DOI). Read: the abstract, at
https://ideas.repec.org/p/nbr/nberwo/28432.html (NBER w28432) `[V]`.

What it does: a Bayesian model of factor replication, applied to a new global dataset of 153
factors across 93 countries (the 153 and 93 are stated in the abstract; the number 153 was
given by the search tool summary and the abstract says "93 countries" `[V]`).

Key claims `[V]` (abstract): the majority of asset pricing factors (1) can be replicated, (2)
can be clustered into 13 themes, the majority of which are significant parts of the tangency
portfolio, (3) work out of sample in a new large dataset covering 93 countries, and (4) have
evidence that is strengthened, not weakened, by the large number of observed factors.

Relevance: the strongest counterweight to Harvey, Liu and Zhu and Hou, Xue and Zhang. Our
multiple-testing section must say why we pick a particular correction and show the answer under
more than one. Limits: it is about factors and themes (long-short and global), not net-of-cost
US decay. I did not read the full text.

## 7. Chen (arXiv 2206.15365, 2025 version) on publication bias and false discoveries

Citation: Chen, Andrew Y. "Most claimed statistical findings in cross-sectional return
predictability are likely true." arXiv:2206.15365, first posted 30 June 2022, version v10
submitted 19 November 2025 (arXiv abstract page, https://arxiv.org/abs/2206.15365 `[V]`). The
page lists no journal reference. The OSAP Hugging Face README cites it as Chen (2026), JF
Insights `[V]` (HF README "Placebos" section); I did not verify the JF Insights publication.
Read: the abstract page, summarised by the fetch tool, not quoted `[V]`.

Key claims `[V]` (summary of the abstract): bounds on the false discovery rate in publications;
a simple bound gives FDR of at most 25 percent in eight of nine previous studies; a more refined
bound gives 9 percent or less; the FDR is low because randomly chosen accounting ratios give
significant predictability far more often than they would under no predictability. The paper also
disputes Harvey, Liu and Zhu's reading `[U]` (that claim came from a search-result summary, not
from the paper text).

Related earlier paper: Chen and Zimmermann (2020), "Publication Bias and the Cross-Section of
Stock Returns," Review of Asset Pricing Studies 10(2): 249-289. Title and reference only
`[V]` (from Chen-Velikov and Chen-Welch reference lists). Not read. The Chen-Velikov paper cites
it for the finding that gross anomaly return is about 15 percent publication bias (JFQA
conclusion) `[V]`.

Relevance: the multiple-testing literature disagrees. We should not claim "most are false" or
"most are true" without saying which side we pick and why.

## 8. Related and recent work (2023 to 2026)

Items I found and read at least partly. Anything not read is marked.

### 8.1 Chen and Welch (2026), "What Useful Alphas?" (most relevant)

Citation: Chen, Andrew Y. and Ivo Welch (2026). "What Useful Alphas?" arXiv:2607.06502, draft
dated July 8, 2026 (posted 7 July 2026), target Financial Analysts Journal. Read: first 11
pages (abstract, introduction, data, Section 3) at https://arxiv.org/pdf/2607.06502 `[V]`.

What it does: about 200 OSAP long-short portfolios; filters to "non-micro" stocks (top 3,000 and
top 90 percent of market cap); splits at December 2005; empirical Bayes shrinkage; two-by-two
(era by universe) decomposition.

Key numbers `[V]` (abstract and Section 3): median monthly long-short return of 48 bps
through 2005 across all stocks; 19 bps post-2005 across all stocks; 26 bps through 2005 when
limited to non-micro stocks (top 3,000 and top 90 percent of market cap, my reading of the
abstract's ordering); 7 bps post-2005 and non-micro. Under their standard filter after 2005, the
median t-statistic across anomalies is 0.45, median annualised Sharpe ratio 0.11, median CAPM
alpha 9 bps with median alpha t of 0.64. The variance of the t-statistics is 1.09, which gives a
signal share of about 0.08 and luck-adjusted returns near zero. Best survivors are profitability
and financing signals (cash-based operating profitability, operating profitability adjusted for
R&D, gross profitability, net external financing, net equity financing) and the realized-implied
volatility spread. Their cost treatment is verbal: Chen and Velikov (2023) anomalies "turn over
roughly 40% of their two legs each month" and a half-spread of 25 bps "implies a round-trip cost
near 20 bps per month". They paraphrase Chen and Velikov as "-1 bp per month post-2005" for the
average anomaly net of costs under original implementations. The JFQA Table 2 I read shows -1
for post-publication and -5 for post-publication and post-2005. Use Table 2, not the paraphrase.

Relevance: the biggest threat to novelty. It uses the same OSAP data, the same post-2005 cut and
the same empirical Bayes idea. What it does NOT do (as far as I read) is model per-anomaly
costs, test post-publication decay against the publication date, or pre-register anything. `[U]`
for the rest of the paper (I read through Section 3 and part of the related literature; I did
not read the appendix).

### 8.2 Other items from Andrew Chen's site (descriptions only, papers not read)

From https://sites.google.com/site/chenandrewy/ (read 2026-12-25) `[V]` for what the site says;
`[U]` for what the papers contain:
- Chen and Dim, "High-Throughput Asset Pricing" (paper dated June 2025 on the site; the Chen
  and Welch reference list dates it 2023, working paper). Site blurb: "The solution to data
  mining bias is to mine data rigorously." Data for returns of 80,000 long-short strategies.
- Chen, Lopez-Lira and Zimmermann, "Does Peer-Reviewed Research Help Predict Stock Returns?"
  (paper dated Dec 2025). Site blurb: "Out-of-sample, data mining works just as well."

Relevance: both argue the evidence for out-of-sample value of published signals is weaker than
the published record suggests, or that data mining does as well. Not read when this section was
written. Chen, Lopez-Lira and Zimmermann (arXiv v7) was read in revision round 1, and its numbers
are in `docs/revision/literature.md`, section 4.

### 8.3 Other items seen in search results, not read

- "Why and how systematic strategies decay" (Falck, Rej and Thesmar), arXiv 2105.01380. Search
  result only. `[U]`
- "Has the Factor Zoo Paid Off? A Portfolio View on Mispricing and the Limited Gains from New
  Anomalies" (ResearchGate listing). Search result only. `[U]`
I make no claims about their content.

### 8.4 Novy-Marx and Velikov (2016)

Citation: Novy-Marx, Robert and Mihail Velikov (2016). "A Taxonomy of Anomalies and Their
Trading Costs." Review of Financial Studies 29(1): 104-147 (NBER w20721). Read: only a search
summary of the abstract `[U]`; NBER pages returned 403.

What the summary says `[U]`: a buy/hold spread (stricter rules for opening than for keeping
positions) is the most effective mitigation; most anomalies with less than 50 percent monthly
turnover keep significant net spreads when built to limit costs; few with higher turnover do;
strategies based on size, value and profitability have the most capacity. Chen and Velikov say
it covers 23 anomalies and uses low-frequency spreads that they find biased upward after 2003
(Chen-Velikov WP p. 6 and JFQA pp. 974-975 `[V]`).

### 8.5 Fama and French (1992) style conventions

Not a source I read; the OSAP FAQ describes the six-month lag convention (see `feasibility.md`
section 1.6) `[V]`.

### 8.6 Muravyev, Pearson and Pollet (2025), added in revision round 1 (post-registration)

Citation: Muravyev, Dmitriy, Neil D. Pearson and Joshua M. Pollet (2025). Journal of Finance
80(6), doi 10.1111/jofi.13501. Read: the NBER conference working paper of 17 May 2023 in full
`[V]`. The published text was not available (the publisher returned 403), so the published
abstract is read from Crossref only `[U]`.

What it does and finds `[V]` unless marked: 162 anomalies, July 2006 to December 2020,
equal-weighted deciles. The published abstract gives an average long-short return of 0.14% a
month before short-sale costs, coming from the short leg, and -0.01% after borrow fees `[U]`
(the working paper has 0.15% and -0.02%). Borrow fees are skewed: median 0.38% a year, mean
1.67%, 90th percentile 3%, 99th percentile 30%, with about 12% of stock-months above 1% a year
(working paper, Table 1 and printed pp. 2 and 13). For the Dechow et al. short interest signal,
the decile 1 average fee is 4.20% a year, with 36.6% of stocks above 1%, and the decile 1
abnormal return of -0.41% a month becomes -0.10% after fees (working paper, Appendix Table 1,
printed p. 56).

Where it bears on this repo: our ShortInterest net result is conditional on borrow costs that we
cannot observe. Our break-even borrow fees are in `results/revision_survivors_shortinterest.csv`,
and they are an assumption grid, not data.

### 8.7 Hartzmark and Solomon (2013) and DivYieldST, added in revision round 1 (post-registration)

Citation: Hartzmark, Samuel M. and David H. Solomon (2013). "The Dividend Month Premium." Journal
of Financial Economics 109(3): 640-660, doi 10.1016/j.jfineco.2013.02.015. Read: abstract only
`[U]`.

In the OSAP documentation (`SignalDoc.csv`) `DivYieldST` is Litzenberger and Ramaswamy (1979), a
discretised predicted dividend yield for the next month. It is nonzero only for stocks predicted
to pay a dividend, so it combines a yield and a timing signal. It is not the Hartzmark and
Solomon (2013) signal, which is `DivSeason`. Do not describe our DivYieldST survivor as the
Hartzmark and Solomon dividend month premium. `DivSeason` does not survive in our results
(`results/revision_survivors_by_signal.csv`). For the international check, DivYieldST is mapped
to the JKP signal `div12m_me`, a trailing 12-month dividend over market equity. That is the same
paper with a different construction, so the I1 result for it is approximate (see
`docs/v2_feasibility.md`).

### 8.8 Specification choices, added in revision round 1 (post-registration)

How much anomaly conclusions depend on researcher choices has been studied by Walter, Weber and
Weiss, Soebhag, van Vliet and Verwijmeren, Coqueret and Perignon, Goudarzi and Ringgenberg,
Scheuch and Voigt (2026) and, for the sample-period and universe axes on the same OSAP data, Chen
and Welch (2026). Most of these were read at abstract level or second hand; the full list and
what was and was not read are in `docs/revision/literature.md`, section 6. The specification
curve in this repo is a robustness report on a registered primary test, not a new method. The
combinations overlap heavily, so it is not a joint test.

## 9. Signal metadata available (SignalDoc)

Where I saw it: `SignalDoc.csv` and `SignalDoc.parquet`, Hugging Face branch
`Data-Release-2026.10` at
https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/Data-Release-2026.10/SignalDoc.csv
(183,100 bytes, sha256 `0ceb11020c2138c2477b732948beaac2e67ccaad8428753e3a79af2bb5ea0178`), and
the browser at https://openassetpricing.com/SignalDoc-Browser.html. I read the header, counts and
example rows for AbnormalAccruals, BidAskSpread, Illiquidity, Mom12m, BM, Accruals and Size
`[V]`.

331 rows: 212 `Predictor`, 114 `Placebo`, 5 `Drop` (`ConsNegRet`, `ConsPosRet`, `invest`,
`PosNegCons`, `sinOrig`) `[V]` (my count).

| Field | Meaning (from the file and OSAP docs) | Notes from my counts over the 212 predictors |
|---|---|---|
| `Acronym` | Signal name, matches the column in the signal and portfolio files | |
| `Cat.Signal` | Predictor, Placebo or Drop | 212 / 114 / 5 |
| `Predictability in OP` | How clearly the original paper showed predictability | 165 `1_clear`, 47 `2_likely` among predictors |
| `Signal Rep Quality` | How well OSAP replicates the original | 158 `1_good`, 39 `2_fair`, 8 `4_lack_data`, 7 `3_distant` among predictors |
| `Authors`, `Year`, `Journal` | Original paper's authors, publication year, journal code | `Year` ranges 1973 to 2016; only 6 predictors have `Year` 2015 or later and none 2020 or later |
| `LongDescription` | Human name of the signal | |
| `Cat.Form` | continuous or discrete | |
| `Cat.Data` | Accounting, Price, Analyst, Trading, Other, Options, 13F, Event | among predictors: Accounting 99, Price 45, Analyst 18, Trading 13, Other 12, Options 9, 13F 8, Event 8 |
| `Cat.Economic` | Economic category (momentum, valuation, accruals, etc.) | 35 categories |
| `SampleStartYear`, `SampleEndYear` | Original paper's sample | `SampleEndYear` ranges 1968 to 2014; no missing values among predictors |
| `Acronym2`, `Evidence Summary`, `Key Table in OP`, `Test in OP` | Notes on the original paper's test | |
| `Sign` | +1 or -1: sign of the long-short portfolio in the original paper | |
| `Return`, `T-Stat` | Hand-collected from the original paper | some blank (for example BM, BidAskSpread, Illiquidity `Return` blank) |
| `Stock Weight` | EW or VW as in the original paper | among predictors: EW 184, VW 28 |
| `LS Quantile` | Share of stocks in each leg (0.1 = decile, 0.2 = quintile) | |
| `Quantile Filter` | Breakpoint rule, "NYSE" for 5 signals | |
| `Portfolio Period` | Rebalancing (signal updating) period in months | among predictors: 1 month 109, 12 months 92, 3 months 7, 6 months 2, 36 months 1, blank 1 |
| `Start Month` | Month the portfolio forms (6 = June etc.) | |
| `Filter` | Extra sample filter | |
| `Notes`, `Detailed Definition` | Implementation notes and the construction recipe | |
| `GScholarCites202509` | Google Scholar cites as of September 2025 (from Ivo Welch per the OSAP site) | |

Fields that the question needs and that exist `[V]`: publication `Year`, `SampleStartYear`,
`SampleEndYear` (so the post-sample and post-publication windows can be defined without any
return data), `Sign`, weighting, rebalancing period, data category and economic category (for
bucketed tests), replication quality (for exclusions), and original-paper `Return` and `T-Stat`
(partly blank).

Fields that do NOT exist `[V]`: any turnover, spread, cost or capacity field; month of
publication (only the year; McLean and Pontiff use the journal cover month, so a year-only date
adds measurement error of up to 12 months to the window boundary); the paper's own
out-of-sample window; a link to the exact SSRN or DOI.
