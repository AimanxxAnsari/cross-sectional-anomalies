# Literature check for revision round 1 (post-registration)

Written 2026-12-27 by the W5 literature worker. All of this is post-registration context and
changes no registered result. Access was limited to abstracts and bibliographic records
(arXiv pages, Crossref, RePEc, and secondary summaries). I could not read the full text of any
of the five papers: Wiley and Elsevier pages blocked automated access (HTTP 403) and I did not
download PDFs. So every statement about "what a paper finds" below rests on its abstract or
record, and the "where it bears" sentences are my reading of that abstract against this repo,
not a check against the paper's tables. Treat numbers as abstract-level until the full text is
read.

## Muravyev, Pearson and Pollet (2025)

Muravyev, D., Pearson, N. D., Pollet, J. M. (2025). "Anomalies and Their Short-Sale Costs."
The Journal of Finance 80(6): 3639-3694. doi 10.1111/jofi.13501. Bibliographic data checked in
Crossref. Details match what was given.

Per the abstract and secondary summaries, the paper uses 162 anomalies and finds that long-short
portfolios earn about 0.14% a month before short-sale costs, with the return coming from the
short leg. After stock borrow fees the average is about -0.01% a month, and the anomalies are
not profitable even before fees once high-fee observations (about 12% of stock-dates) are
dropped. Working-paper versions quoted slightly different averages (0.15% and -0.02%, or -0.01%),
so use the published figures only after reading the final text. This bears on the costs and
borrow-fee part of this repo. Our cost proxy is a bid-ask spread estimate that excludes borrow
fees, and our only net survivor, ShortInterest, is the signal most exposed to short-sale costs.
Their result is direct support for running the W2 borrow-fee grid and for describing our H3 pass
as dependent on unknown borrow fees. A caution: their fees are observed stock-level fees, while
our grid is a labelled assumption applied to the short leg.

## Meng and Chen (2026)

Meng, S., Chen, X. (2026). "Published Return Predictors from Machine Learning to Large Language
Models." arXiv:2605.23905 [q-fin.GN], 30 pages, no journal reference listed. Checked on the
arXiv page.

Discrepancy to flag: the arXiv number 2605 normally means May 2026, but the submission history
shows v1 on 23 March 2026 and v2 on 7 December 2026. I report this as seen and cannot explain
it. The listing also hints at more authors than the two named; I list the two shown in the
metadata.

The abstract describes 210 US predictors through 2024, separating publication vintage, calendar
time and months since publication. It reports a pooled post-publication decline of 47%, no robust
evidence that the loss grew recently, calendar-time comparisons that do not show the predicted
pattern, and net returns that decline less than gross returns from 2005 onward. Non-US results are
mixed. This is the closest paper to the W1 question (publication versus era) and to the
specification-dependence theme: it too finds the answer depends on the baseline window and
weighting, and it separates vintage, calendar time and age. Our contribution is not a duplicate
because we use a registered test, a stacked design with permutation of publication dates, and a
break at every year, but the overlap on decay-versus-era is real and should be cited. Their
sample runs through 2024 and ours is cut at 2023-12.

## Jacobs and Mueller (2020)

Jacobs, H., Müller, S. (2020). "Anomalies across the globe: Once public, no longer existent?"
Journal of Financial Economics 135(1): 213-230. doi 10.1016/j.jfineco.2019.06.004. Checked in
Crossref (volume, issue, pages, authors) and RePEc.

Abstract: 241 anomalies in 39 markets, following McLean and Pontiff (2016). The US is the only
country with a reliable post-publication decline in long-short returns. They argue that limits
to arbitrage can segment markets and that anomalies more often reflect mispricing than data
mining. This bears on the international check (I1) and on how to read decay: a US-only decline
is hard to square with a purely era-driven story, and it is the main published argument against
treating decay as a global calendar effect. It also cautions that our 2-of-4 international
result should be read against a literature where non-US decay is generally absent, so a non-US
anomaly persisting is not by itself evidence for our four signals.

## Chen, Lopez-Lira and Zimmermann (arXiv 2212.10317)

Chen, A. Y., Lopez-Lira, A., Zimmermann, T. "Does Peer-Reviewed Research Help Predict Stock
Returns?" arXiv:2212.10317 [q-fin.GN]. v1 20 December 2022, v7 29 December 2025. No journal
reference listed on arXiv. Checked on the arXiv page.

Abstract: mining about 29,000 accounting ratios for t-statistics above 2.0 gives cross-sectional
predictability similar to peer-reviewed research, and about half of it persists after the
original sample in both cases. Only research without a theoretical explanation shows signs of
outperformance. This bears on the data-mining and decay questions: if mined signals decay by
about the same amount as published ones, then post-publication decay in our H1 is hard to
attribute to publication alone, which is the same point W1 tests with permuted publication
dates. It also means our placebo family (3 of 113 survive) is a weak control, because
data-mined signals themselves keep about half their return.

## Hartzmark and Solomon (2013)

Hartzmark, S. M., Solomon, D. H. (2013). "The dividend month premium." Journal of Financial
Economics 109(3): 640-660. doi 10.1016/j.jfineco.2013.02.015. Checked in Crossref and RePEc.

Abstract: firms earn positive abnormal returns in months when they are predicted to pay a
dividend, larger than other firms and than payers in non-dividend months; the premium is about as
large as the value premium but less volatile; the authors attribute it to price pressure from
dividend-seeking investors. It bears on the survivors: DivYieldST is our strongest gross survivor
(65 bps a month, t 9.5), and I have not confirmed which signal in the OSAP list maps to this
paper. I only note it as a candidate; the mapping needs a check against SignalDoc before anyone
writes that it is the same effect. If it is a calendar-timed, demand-driven effect, its
persistence is consistent with a mechanism that does not decay through arbitrage in the usual
way, which is a hypothesis, not something I tested.

## Multiverse and specification-choice search

Searches used: web search for specification curve, multiverse and researcher degrees of freedom
with anomalies and factor returns; targeted searches for each named study. Results are from
search snippets plus Crossref records, not full texts.

* Menkveld, A. J. et al. (2024). "Nonstandard Errors." Journal of Finance 79(3): 2339-2390,
  doi 10.1111/jofi.13337 (checked, Crossref). Many research teams test the same hypotheses on
  the same data and get dispersed results. Overlap: it sets the idea of researcher-choice
  variance, but it concerns market-microstructure hypotheses, not the anomaly zoo.
* Soebhag, A., van Vliet, B., Verwijmeren, P. (2024). "Non-standard errors in asset pricing: Mind
  your sorts." Journal of Empirical Finance 78: 101517, doi 10.1016/j.jempfin.2024.101517
  (checked, Crossref). Per a secondary summary: 11 factors, 256 ways to construct each from eight
  portfolio-construction choices (breakpoints, microcaps, weighting, industry neutralisation,
  sort type), with large Sharpe ratio dispersion. Overlap: high on weighting and microcaps (our
  W4), but it studies about 11 well-known factors, not survival of a whole published family.
* Walter, D., Weber, R., Weiss, P. (2022). "Non-Standard Errors in Portfolio Sorts." SSRN,
  doi 10.2139/ssrn.4164117 (checked, Crossref; SSRN only). Per its abstract: 14 decision nodes, 40
  sorting variables, non-standard errors of 0.05 to 0.26 percent, larger on average than standard
  errors, with signs of premiums stable. Overlap: closest in method (a grid of choices over many
  signals), but it varies sorting choices, not post-publication status, costs or decay.
* van Binsbergen, J., Ma, L. and co-author(s). "The Factor Multiverse: The Role of Interest Rates
  in Factor Return Measurement." Management Science, article number mnsc.2024.08851. Per a
  summary: 153 discovered anomalies re-evaluated with duration-adjusted excess returns, giving
  66 robust, 11 false positives, 9 false negatives and 67 non-robust. Overlap: it is a
  multiverse over the return measure for the anomaly zoo, so one axis of our W2 grid (raw versus
  factor-adjusted return) has a precedent. Not added to the bib because the full author list,
  volume and pages could not be confirmed (Crossref returned one author and no volume).
* Hou, K., Xue, C., Zhang, L. "Replicating Anomalies" (NBER w23394; published in the Review of
  Financial Studies, 2020, as I recall, not verified here). Per a summary: 447 anomalies, 286
  insignificant with NYSE breakpoints and value weighting, microcaps as the driver. Overlap:
  a single-axis comparison (weighting and breakpoints) over a large family, which is the closest
  precedent for our W4 and for the weighting axis of the curve. Not in the bib, unverified.
* Chen and Zimmermann (2022), "Open Source Cross-Sectional Asset Pricing," Critical Finance
  Review 11: 207-264 (checked, Crossref). This is our data source; it supports replicating many
  signals and varying design, but is not itself a specification study.
* Hasler and Coqueret: I searched for specification-choice work by these authors and found
  nothing I could identify or cite. I make no claim about them.

## Honest verdict on novelty

A specification curve over anomaly survival, in the sense of one pre-listed grid crossing
return measure, weighting, window start, sample period, lag and multiple-testing correction,
and then counting survivors per cell and how often each anomaly survives, was not found in my
search. But the neighbours are close and some axes are already covered. Weighting, breakpoints
and microcaps over many anomalies: Hou, Xue and Zhang and Soebhag et al. Portfolio-sort
choices as non-standard errors: Walter et al. and Soebhag et al. The return-measure axis:
van Binsbergen et al. Decay versus era with several windows: Meng and Chen, and McLean and
Pontiff. So the claim "no one has varied choices on anomalies" is false and must not be made.
What may still be new here is narrower: (1) a registered primary test with the spread of
survivor counts shown around it (11 under the registered test, with a range), (2) crossing
post-publication decay and survival with costs and borrow fees in one grid, and (3) a
publication-date permutation test of the decay split. I only searched the web through
snippets and could not do a full literature sweep (no SSRN or Google Scholar queries), so
the correct wording is "we did not find a prior specification curve of post-publication anomaly
survival", not "none exists". Someone with Scholar access should rerun this search before the
claim is printed.

## Unchecked or inaccessible items

* Full text of all five papers: not read. Statements rest on abstracts and Crossref/RePEc/arXiv
  records. Muravyev et al. numbers come from working-paper abstracts and search summaries and
  differ slightly by version.
* Meng and Chen: arXiv id versus v1 date mismatch (see above); possible extra authors not
  listed in the metadata I could see.
* Soebhag et al. and Walter et al. findings: from summaries and abstracts, not the papers.
* van Binsbergen, Ma et al. (Management Science): author list, volume and pages not confirmed.
  Left out of references.bib.
* Hou, Xue and Zhang "Replicating Anomalies": journal details not verified. Left out.
* McLean and Pontiff (2016, Journal of Finance 71(1): 5-32, doi 10.1111/jofi.12365): Crossref
  returned HTTP 429 in this session. It is cited in docs/literature.md from an earlier full read,
  but I did not re-check it here, so it is not in references.bib.
* Chen and Zimmermann (2020), "Publication Bias and the Cross-Section of Stock Returns,"
  Review of Asset Pricing Studies 10(2): 249-289 or 290 (sources disagree on the last page;
  one listing adds a third author): not added.
* Hasler and Coqueret specification-choice papers: not found.
* Hartzmark and Solomon mapping to a specific OSAP signal: not checked.
