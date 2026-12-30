# Literature check for revision round 1 (post-registration), second pass

Written 2026-12-27 by the W5 literature worker. This is post-registration context. It changes no
registered result. It replaces the abstract-only first pass.

How to read the page references. "Printed p." is the page number printed on the paper. "PDF p." is
the page of the file I downloaded. Where a paper has several versions, each number says which
version it came from. A number I did not see in the source itself is not quoted. Downloads went to a
temporary folder outside the repo and were read with Python in isolated mode.

## Summary of what could and could not be read

| Paper | Read | Version read |
|---|---|---|
| Muravyev, Pearson, Pollet | Full text | NBER conference working paper dated 17 May 2023 (59 PDF pages). Published abstract from Crossref only. |
| Meng and Chen | Full text | arXiv v2, "This version: November 2026" (30 pages) |
| Jacobs and Mueller | Authors' workshop slides (28 pages) plus Crossref and a search summary of the abstract | SUERF slides, 19 Feb 2020. The paper itself was behind a bot wall or paywall. |
| Chen, Lopez-Lira, Zimmermann | Full text | arXiv v7, December 2025 (56 pages) |
| Hartzmark and Solomon | Abstract only (Crossref, RePEc, search summaries) | none |

## 1. Muravyev, Pearson and Pollet (2025)

Journal of Finance 80(6): 3639-3694, doi 10.1111/jofi.13501 (Crossref: online 30 Sep 2025).

Versions differ. The published abstract (Crossref record) says 162 anomalies, an average long-short
return of 0.14% a month before short-sale costs, from the short leg, and -0.01% after borrow fees.
The May 2023 working paper says 0.15% and -0.02%. I read the working paper only. Use the published
figures when citing the journal, and say "0.14% and -0.01%" with the Crossref abstract as the source.

Numbers from the working paper (May 2023), printed page numbers:

* Sample: 162 of the 202 "clear" anomalies of Chen and Zimmermann, decile sorts, equal weighted,
  July 2006 to December 2020; 82.7% of the anomalies have original samples ending before 2006
  (intro, printed p. 1; sample period, printed p. 15).
* Gross long-short, raw returns: decile 1 0.80% a month, decile 10 0.96%, long-short 0.16% (intro,
  printed p. 2). Table 2 Panel A: 0.16% a month, panel-adjusted t 2.91 (printed p. 16). The 0.15%
  in the abstract is the DGTW-abnormal version (Table 3 Panel A, as referenced on printed p. 16).
* Net of fee: raw long-short -0.01% a month (1.02% minus 1.03%; printed p. 3). Abnormal (DGTW)
  net-of-fee long-short -0.02%, panel-adjusted t -0.49, naive t -1.09 (Table 5 discussion, printed
  p. 25).
* Excluding stocks with a fee above 1% a year: long-short 0.05% a month, not significant (printed
  p. 2 and p. 16). High-fee stocks are about 12% of stock-months but 22% of decile 1 observations
  (printed p. 2).
* Borrow-fee levels, all stocks in the sample (Table 1, PDF p. 45, text on printed p. 13): mean
  1.67% a year, 1st percentile 0.25%, median 0.38%, 90th percentile 3%, 99th percentile 30%.
  "High fee" means above 1% a year. Fees are indicative Markit fees, averaged over the holding
  month, and the daily fee is 97% correlated with the next month's average (printed p. 10).
* Short leg (decile 1) across the 162 anomalies: mean percentage of high-fee stocks 21.32% and mean
  fee 2.70% a year (printed p. 19). Fee adjustment lifts decile 1 by 0.23% a month and decile 10 by
  0.06% a month (printed p. 16).
* Fee-adjustment convention: the short seller pays the fee, the long side earns the fee less a
  prime-broker markup, which they cite D'Avolio (2002) as about 30% of the fee (printed p. 7;
  printed p. 3 for the treatment of the long side).
* Short interest anomaly, specifically. Appendix Table 1 (Continued C), printed p. 56, row "Short
  Interest", Dechow et al. (2001), decile 1 (short leg) only: average fee 4.20% a year, 36.6% of
  stocks high-fee, DGTW abnormal return -0.41% a month, -0.06% after excluding high-fee stocks,
  -0.10% after the fee adjustment. For comparison, the same table gives 10.01% a year and 57.4% for
  share turnover volatility, the highest fee in the passages I read. I did not find a table row for
  the long-short portfolio of Short Interest alone, so I do not quote one.

What this means for our ShortInterest result (our ShortInterest is the OSAP signal of Dechow et al.
2001, the same paper). The short leg carries a typical fee of about 4% a year and more than a third
of its stocks are above 1%. Their own number says the short-leg abnormal return of -0.41% a month is
mostly gone after fees (-0.10%) and nearly all gone when high-fee stocks are removed (-0.06%). This
supports describing our net ShortInterest pass as dependent on borrow costs that we do not observe.
The R3 break-even fee of 7.9% a year (net raw) against their 4.2% typical fee for this signal is a
comparison of different quantities (their sample is 2006 to 2020, equal-weighted deciles, DGTW
abnormal returns, and the 4.20% is the decile 1 fee for this one signal); do not present it as a
replication.
Their data is Markit and is not public, so we cannot reproduce their fees.

## 2. Meng and Chen (2026)

Authors: Shuchen Meng (Department of Financial Engineering, New York University) and Xupeng Chen
(Department of Electrical and Computer Engineering, New York University; corresponding author).
Exactly two authors, confirmed in the PDF title block (PDF p. 1) and arXiv metadata. The earlier
suspicion of extra authors is not supported.

Dates, as seen: arXiv id 2605.23905, which by the usual convention means May 2026. The arXiv page
lists v1 as submitted 23 March 2026 and v2 on 7 December 2026 (201 KB, replacing a 1,652 KB v1). The
PDF says "This version: November 2026. It replaces an earlier version of this arXiv entry" (PDF
p. 1). I cannot explain why a v1 dated March carries a May id. I report it as seen and do not
rely on it. The arXiv comments field says "30 pages, 4 figures. Fund comparisons now report
sensitivity to the classifier." The paper is not a journal article.

Findings (v2, November 2026). Data: Open Source Asset Pricing release 2025-10, 210 US predictors,
returns to December 2024 (PDF p. 3).

* Pooled McLean and Pontiff style regression, Table 1, PDF p. 5: through 2013, post-sample
  coefficient -0.16 (0.07) %/month, decline 27%, post-publication -0.24 (0.07), decline 41%.
  Through December 2024, post-sample -0.16 (0.07), 27%, post-publication -0.28 (0.05), 47%.
  In-sample mean 0.58 %/month. The McLean and Pontiff comparison figures they quote are 26% and
  58%.
* Publication versus calendar time. Retention by publication vintage, Table 2, PDF p. 6:
  before 2000 0.63 (0.10), 2000 to 2009 0.52 (0.13), 2010 to 2019 0.33 (0.10); first minus last
  contrast 0.30 (SE 0.14, p 0.030) in the main specification, 0.24 (SE 0.13, p 0.058) when the
  baseline is restricted to the documented original sample window. Calendar windows, Table 3, PDF
  p. 7: standardized post-publication returns average 1.05 before 2005, 0.44 in 2005 to 2012, 0.30 in
  2013 to 2019, 0.64 in 2020 onward. The 2020 to 2024 minus 2005 to 2012 contrast is 0.26 (SE 0.31, p
  0.408) (PDF p. 6). They report no robust evidence of a larger recent loss, and the publication-age
  analysis does not identify a decay rate (maximum R-squared 0.008, PDF p. 6).
* Sensitivity of the vintage result (section 3.2, PDF p. 8): defining vintages by original sample end
  gives retention 0.60, 0.47, 0.53 and contrast 0.07 (p 0.689); value-weighted quintiles reverse the
  order (0.22, 0.30, 0.32; contrast -0.11, p 0.679).
* Costs (section 3.5, PDF p. 11 to 12): in the cost-mitigated equal-weighted implementation of Chen
  and Velikov, gross mean falls from 0.622% to 0.130% a month and net from 0.384% to 0.080% from
  2005 on, so net returns fall by less than gross returns (change -0.304% net against -0.492% gross).
* Multiple testing: Holm over 9 selected primary contrasts, none survives (PDF p. 2).

Do they use a grid of specifications? No. They report a short list of named sensitivities (original
window, vintage definition, value-weighted quintiles, publication timing, clear-predictor subset,
two-way clustering, a bootstrap, a break at 2005). They state that a planned value-weighted decile
analysis was not completed (PDF p. 8). Their results are explicitly specification-sensitive, which
supports our framing, but it is not a specification curve.

Overlap with W1: high. They separate vintage, calendar time and publication age on the same OSAP
panel, with predictor fixed effects and month clustering, which is close to R1. They do not use a
permutation of publication dates or a break year at every year. Their sample reaches 2024 and ours
is cut at 2023-12. Cite it, and say plainly that it makes the "decay is not clearly publication"
reading less novel. Their data is the OSAP 2025-10 release and 212 signals, close to our 208.

## 3. Jacobs and Mueller (2020)

Journal of Financial Economics 135(1): 213-230, doi 10.1016/j.jfineco.2019.06.004. Crossref confirms
authors, volume, issue and pages. Crossref has no abstract.

What I read: the authors' SUERF workshop slides, 19 February 2020 (28 pages), not the paper. The
slides say: 241 anomalies, 39 countries, about 59,000 firms, 7,072 anomaly-country pairs and 2.14
million anomaly months, baseline sample January 1980 to December 2015 (slide 5, PDF p. 5); only the
US shows a strong post-publication decline, with "no clear patterns for international markets"
(slides 2 and 10); limits to arbitrage between markets have "some explanatory power" for the US
versus non-US difference, and other explanations (anomaly universe, time effects, asset pricing
models, databases) have little or none (slides 15 to 22). Their long-short portfolios are quintiles,
equal and value weighted (slide 6). The slide figures are images and I could not read the point
estimates. I quote no coefficient from this paper.

The sentence "the US is the only country with a reliable post-publication decline" also appears in
a search summary of the paper's abstract, and the slides agree. Muravyev et al. cite Jacobs and
Mueller as a paper concluding that anomalies generate abnormal returns post-publication (printed
p. 1 of their working paper), so I do not use it to claim decay is absent outside the US.

Where it bears. It is the main argument that decay in the US is not a global era effect. For our I1
result (2 of 4 signals survive internationally), a non-US anomaly persisting is the expected pattern
in their data, so it is not strong evidence on its own.

## 4. Chen, Lopez-Lira and Zimmermann, arXiv 2212.10317

"Does Peer-Reviewed Research Help Predict Stock Returns?" arXiv v7, December 2025 (v1 20 Dec 2022).
No journal reference on arXiv. A Crossref search found only an SSRN record (doi
10.2139/ssrn.4308069). Treated as a working paper.

* Abstract (PDF p. 1): mining 29,000 accounting ratios for t above 2.0 leads to predictability like
  peer review; for both, about 50% of predictability remains after the original sample; only
  research agnostic about the theoretical explanation shows signs of outperformance.
* Data-mined strategies, Table 1 Panel a, PDF p. 9 (1994 to 2020, sorting ratios each June on their
  past 30-year long-short return, equal weighted): first bin in-sample -59.0 bps a month (t -4.20),
  out of sample -47.3 bps, decay 19.8%; bin 5 decay 31.5%. Value weighted, bin 1 decay 57.7%.
* Main comparison: both published and mined strategies fall to about 50% of the in-sample mean after
  the original sample (Figure 1 and text, PDF p. 2 to 3). Agnostic research retains 31 percentage
  points more of its original-sample FF3 plus momentum alpha than data mining, but 9 points more
  in raw long-short returns; it is the largest of 33 estimates (PDF p. 4).
* Their published sample: CZ October 2024 release, 212 predictors, drops 5 with under 9 years of
  post-sample returns and 29 more so that each paper has at most 2 predictors (PDF p. 12).

Where it bears. Post-sample decay of about half appears for mined ratios that were never published,
so decay alone is weak evidence of a publication effect. This is the same logic as our R1 design
question (publication or era). It also weakens our placebo family as a control: it is a placebo of
"not predicted in the literature", not of "data mined", and mined signals keep about half their
return. It does not test our specific tests.

## 5. Hartzmark and Solomon (2013) and DivYieldST

Journal of Financial Economics 109(3): 640-660, doi 10.1016/j.jfineco.2013.02.015. Abstract only
(Crossref, RePEc, search summaries). I could not find a free full text. Abstract-level content: firms
earn positive abnormal returns in months when they are predicted to pay a dividend, more than other
firms and than payers in non-dividend months, attributed to price pressure from dividend-seeking
investors. One secondary summary gives how "predicted" is defined (a dividend paid 3, 6, 9 or 12
months earlier); I treat that as unverified. No page-referenced number from the paper is quoted.

What data/raw/SignalDoc.csv says (OSAP documentation, columns Acronym, Authors, Year, Journal,
Detailed Definition, Notes):

* The Hartzmark and Solomon signal is **DivSeason**, "Dividend seasonality", Hartzmark and Solomon
  2013, JFE, sample 1927 to 2011, t about 16 in the long-short, equal weighted, filter abs(prc) > 5,
  held 12 months. It is a 0/1 indicator of a predicted dividend in the next month.
* **DivYieldST is not attributed to Hartzmark and Solomon.** It is attributed to Litzenberger and
  Ramaswamy (1979), JFE, "Predicted div yield next month", sample 1936 to 1977, t about 6.3 in a
  multivariate regression, equal weighted. The OSAP note says the Hou, Xue and Zhang dividend
  yield (Dp) is an annual dividend yield closer to Keim (1985), and that Litzenberger and
  Ramaswamy "is actually similar to DivSeason (Hartzmark and Solomon), and we follow LR".

How OSAP defines DivYieldST (Detailed Definition, quoted from the file): keep distributions with
code beginning 12 and a third digit of 3, 4 or 5, and only stocks that paid a dividend in the last 12
months; the expected dividend is the dividend 2, 5 or 11 months ago depending on the payment
frequency code; the expected yield is that dividend over the absolute price; then discretise: 0 if
the expected yield is 0, 1 if between 0 and 0.5%, 2 if between 0.5% and 1.0%, 3 if above 1.0%. The
notes say 75% of the original variable is zero.

**Plain answer.** DivYieldST is a predicted dividend yield for the next month, built from the
payment timing of past dividends. It is nonzero only for stocks predicted to pay in the next month,
so it is both a yield and a timing signal. Most stocks sit in bin 0 each month because they are not
predicted to pay. Among those predicted to pay, the signal grades the size of the yield in three
bins. It is therefore closer to a dividend-month timing signal with a size grade than to a
conventional dividend yield. The 65 bps a month (t 9.5) we report is a gross result for this
construction. I cannot say from the documentation how much comes from timing and how much from the
yield grade; that would need a split we have not run.

The first-pass file said I had not confirmed the mapping and called DivYieldST a "candidate" for the
Hartzmark and Solomon paper. That wording should not be reused: the mapping is to Litzenberger and
Ramaswamy, and DivSeason is the Hartzmark and Solomon signal. In our own results DivSeason gross
post-publication is 8.6 bps with t 1.9 and does not survive (results/revision_survivors_by_signal.csv,
row gross_raw_full_shift0, DivSeason), so the survivor is DivYieldST and not the Hartzmark and
Solomon effect. For the international test, the mapping to JKP's `div12m_me` is a trailing 12-month
dividend over market equity (docs/v2_feasibility.md), a different object from the predicted
dividend, so that I1 result is a statement about a dividend yield, not about the OSAP signal.

## 6. Is the specification-choice question already answered?

The proposed paper question is "How much do conclusions about stock-return anomalies depend on the
researcher's choices?" Verdict, stated without softening: **as a general question this is already
asked and answered, by several groups, on the same or similar data, and a paper framed that way
would not be novel.** I could read some of these in full and others only at abstract level, and I
say which.

What exists, newest first.

* Scheuch and Voigt (arXiv 2612.01559, 1 December 2026), "The Construction Premium". Read in part
  (PDF p. 1 to 6). 23,040 specifications of each of 170 characteristics, a Bayesian hierarchical
  model that separates a characteristic's alpha from the construction premium of each choice;
  about 80% of the dispersion of estimated alphas is estimation error (PDF p. 5); trading costs
  absorb the premium from microcaps. This is the largest and most direct treatment of the question I
  found. It is about alphas of the factors, not about whether published anomalies "survive" a
  post-publication test with a registered rule.
* Chen and Welch (arXiv 2607.06502, 7 July 2026), "What Useful Alphas?". Read the first pages (PDF
  p. 1 to 4) in this round; the first 11 pages were read for `docs/literature.md`, section 8.1. About 200 OSAP long-short portfolios, a two-by-two of sample period (through 2005 or
  after) and universe (all stocks or top 90% of market cap): median 48 bps a month through 2005 on
  all stocks, 19 bps post-2005, 26 bps non-micro, 7 bps both (abstract and PDF p. 2 to 3). Keywords
  include post-publication decay. This overlaps our R7 and R4 and the sample-period and
  universe axes of R8, using the same OSAP data. It is a four-cell design, not a grid.
* Coqueret and Pérignon (2025), "Persistent Anomalies and Nonstandard Errors", HEC Paris Research
  Paper 1578 (doi 10.2139/ssrn.5276723). Abstract only (RePEc record). A framework for inference
  across many analysis paths; 29 anomalies whose 95% intervals exclude zero; nonstandard errors
  larger than standard errors for most anomalies. A search summary says 33 anomalies and seven
  choices; I could not confirm that count from a source I read, so treat it as unverified.
  This is the closest to our R8 in spirit (a grid of paths, survival counts, inference across
  paths).
* Goudarzi and Ringgenberg (2026), "Specification Choices in Asset Pricing", working paper. I could
  not find it. Scheuch and Voigt describe it (PDF p. 5): five factors rebuilt across 15
  construction choices, with the choices moving the average return far more than its estimated
  premium on individual stocks. That is a second-hand description and I did not read the paper.
* Soebhag, van Vliet and Verwijmeren (2024), J. Empirical Finance 78: 101517. Abstract and summary
  level only. Many portfolio construction choices for a small set of well-known factors; large
  dispersion in Sharpe ratios. The earlier note said 11 factors and 256 constructions from a
  secondary summary; I did not verify those counts.
* Walter, Weber and Weiss (2022), SSRN 4164117, "Non-Standard Errors in Portfolio Sorts". Abstract
  level only: 14 decision nodes, 40 sorting variables, non-standard errors of 0.05 to 0.26 percent,
  signs of premiums stable. A published version may exist (Scheuch and Voigt cite 2024); Crossref
  returns only the SSRN record.
* Menkveld et al. (2024), J. Finance 79(3): 2339-2390, "Nonstandard Errors": 343 authors in
  Crossref; research teams on the same data and hypotheses (market microstructure) disagree.
* Hou, Xue and Zhang (2020), RFS 33(5): 2019-2133, "Replicating Anomalies". Scheuch and Voigt (PDF
  p. 5) summarise it as 65% of 452 anomalies failing a t-test with NYSE breakpoints and value weights
  but 41.4% with equal weights and all-exchange breakpoints; I did not read the paper, and the earlier
  note's "447 and 286" is from a different summary. Use neither number without opening the paper.
* Hasler (2023, SSRN 4279944), "Looking Under the Hood of Data-Mining", and Hasler (2025), Critical
  Finance Review 14(3): 357-386, "Is the Value Premium Smaller Than We Thought?". Described only in
  Scheuch and Voigt (PDF p. 5): original-study choices for 92 predictors earn about 2.8% a year more
  in sample than random choices. I did not read either paper.
* van Binsbergen, Ma and Schwert, "The Factor Multiverse", Management Science (online 2026;
  article mnsc.2024.08851). July 2023 NBER version read for the abstract (PDF p. 1): excess return
  measured over a duration-matched bond portfolio changes which of 153 discovered and 1,395
  potential anomalies would have been found. A multiverse over the return-measure axis only.
* Chen and Zimmermann (2020, 2022) and Chen and Velikov (2023) supply our data and cost estimates;
  they are inputs here, not specification curves.
* Cakici, Fieberg, Neumaier, Poddig and Zaremba, "The Devil in the Details" (April 2025 draft, read
  PDF p. 1): 19,440 variations of the "pockets of predictability" method. This is about aggregate
  market return forecasting, not the cross-section, but it shows the same style of grid is now
  routine. Fieberg and co-authors have also run such designs for crypto sorts (search summary only).
* Meng and Chen (2026) discussed above: sensitivity checks, no grid.

I found no paper that crosses (a) return measure, (b) weighting and universe, (c) window start
relative to publication, (d) sample period, (e) Newey-West lags and (f) the choice of
multiple-testing correction (BY, BH, Holm) and reports, per combination, how many of a registered
set of anomalies survive a post-publication test. That list is what R8 does. But three caveats limit
the claim. First, Scheuch and Voigt, Coqueret and Pérignon and Chen and Welch were not read in full,
and Goudarzi and Ringgenberg and Hasler not at all, so I cannot rule out overlap inside them. Second,
my search was web search plus Crossref and arXiv, not SSRN, Google Scholar or Web of Science, which
a person with that access should repeat before anything is printed. Third, several axes of the grid
(weighting, microcaps, return measure, sample period) are individually well covered; what is new is
at most the combination and the focus on post-publication survival under a registered rule.

**Narrow claim that may be left for us.** Not "conclusions depend on researcher choices", which is
established. Possible wording: "For the published OSAP family, using a pre-registered primary test,
we count how many anomalies survive a post-publication test under 1,944 pre-listed combinations of
return measure, weighting, window, sample, lag and correction, and show how the survivor count
moves around the registered 11." The contribution would be a registered anchor with the spread
reported, and the link to decay and costs. It should be written as a robustness report, not as a
new method, and the grid should be described as overlapping and not a joint test (as the plan
already says). If the paper cannot lean on the registered design and the costs and borrow-fee
section, there is no distinct claim left.

## 7. References checked and not checked

Checked field by field against Crossref (authors, title, journal, volume, issue, pages, doi) and
placed in paper/references.bib: Muravyev et al. 2025; Jacobs and Mueller 2020; Hartzmark and Solomon
2013; Menkveld et al. 2024; Soebhag et al. 2024; Chen and Zimmermann 2022 (CFR 11: 207-264, issue 2);
McLean and Pontiff 2016 (JF 71(1): 5-32); Hou, Xue and Zhang 2020 (RFS 33(5): 2019-2133); Jensen,
Kelly and Pedersen 2023 (JF 78(5): 2465-2518); Benjamini and Yekutieli 2001 (Ann. Stat. 29(4):
1165-1188); Chen and Zimmermann 2020 (RAPS 10(2): 249-289); Chen and Velikov 2023 (JFQA 58(3):
968-1004); Hasler 2025 (CFR 14(3): 357-386); Walter et al. (SSRN record); Coqueret and Pérignon
(SSRN record, title and authors only); Hasler 2023 (SSRN record, title and author only).

Checked on arXiv: Chen, Lopez-Lira and Zimmermann (id, dates); Meng and Chen (authors, dates,
comments); Scheuch and Voigt (authors, title, date); Chen and Welch (authors, title, date).

Weaker than the rest, flagged in the bib notes:

* Newey and West 1987, Econometrica 55(3). Crossref returns the first page only (703), so the bib gives
  only that page.
* van Binsbergen, Ma and Schwert, Management Science. Crossref lists only one author and no volume.
  The three authors are confirmed from the 2023 NBER version. The INFORMS page returned 403. Volume and
  pages are not available.
* Hasler 2023: Crossref says 2022, Scheuch and Voigt say 2023. The bib uses the Crossref year.
* Chen, Lopez-Lira and Zimmermann: left as an arXiv entry; no journal version found.

Not found or not read: Jacobs and Mueller full text (slides only); Hartzmark and Solomon full text;
published Journal of Finance text of Muravyev et al. (Wiley returned 403; working paper read);
Coqueret and Pérignon full text (conference site was down); Goudarzi and Ringgenberg; Hasler papers;
Soebhag et al. and Walter et al. beyond abstracts; Hou, Xue and Zhang full text. I did not try
paywall workarounds or any paid service.

## 8. Proposed addition for docs/literature.md (apply by another worker; I did not edit that file)

Add to docs/literature.md under the Muravyev, Hartzmark and specification sections:

> **Muravyev, Pearson and Pollet (2025), J. Finance 80(6).** 162 anomalies, July 2006 to December
> 2020, equal-weighted deciles. Published abstract: average long-short 0.14% a month before
> short-sale costs, from the short leg; -0.01% after borrow fees. (The May 2023 working paper has
> 0.15% and -0.02%.) Borrow fees are skewed: median 0.38% a year, mean 1.67%, 90th percentile 3%,
> 99th percentile 30%, with about 12% of stock-months above 1% a year (working paper, Table 1 and
> printed p. 2 and 13). For the Dechow et al. short interest signal, the decile 1 average fee is 4.20% a
> year with 36.6% of stocks above 1%, and the decile 1 abnormal return of -0.41% a month becomes -0.10%
> after fees (working paper, Appendix Table 1, printed p. 56). Our ShortInterest net result is
> therefore conditional on borrow costs we cannot observe.
>
> **DivYieldST.** In the OSAP documentation DivYieldST is Litzenberger and Ramaswamy (1979), a
> discretised predicted dividend yield for the next month. It is nonzero only for stocks predicted to
> pay a dividend, so it combines a yield and a timing signal. It is not the Hartzmark and Solomon
> (2013) signal, which is DivSeason. Do not describe our DivYieldST survivor as the Hartzmark and
> Solomon dividend month premium. DivSeason does not survive in our results.
>
> **Specification choices.** The general question of how much anomaly conclusions depend on
> researcher choices has been studied by Walter et al., Soebhag et al., Coqueret and Pérignon,
> Goudarzi and Ringgenberg, Scheuch and Voigt (2026) and, for the sample-period and universe axes on
> the same OSAP data, Chen and Welch (2026). Our R8 grid is a robustness report on a registered
> primary test, not a new method.
