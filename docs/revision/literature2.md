# Literature check for revision round 2 (post-registration)

Written 2026-12-31 by the r2-literature worker. It changes no registered result and does not repeat
`docs/literature.md` or `docs/revision/literature.md`.

## Verdict: partly settled

The question is whether anomaly returns fall at the end of the original sample or at publication,
that is, whether the post-publication change (b2) differs from the post-sample change (b1).

* **Testing b2 - b1 is not new.** McLean and Pontiff (2016, Table II) report p = 0.024 for equality of
  the two coefficients. Jacobs and Mueller (2020, accepted version) report p = 0.033 (equal weighted)
  and p = 0.100 (value weighted) for US anomalies. Neither test controls for calendar time, and both
  use data ending in 2013 or 2015.
* **With month fixed effects, the two peer-reviewed sources give both coefficients and no test of the
  difference.** McLean and Pontiff, Table III column 4; Jacobs and Mueller, Table 6 Panel B.
* **With month effects, a test on recent data has appeared outside peer review.** An unsigned,
  partly paywalled Substack post (Alpha in Academia, 18 September 2026) reports a within-month
  difference of +0.035 points a month (t = 0.67), and +0.002 (t = 0.03) against each anomaly's own
  average, on Open Source Asset Pricing data to 2024. A working paper (Chen, Lopez-Lira and
  Zimmermann, Table IA.9) reports a publication increment with a standard error, without month
  effects. A student-journal abstract (Dadoo and Gao, 24 September 2026) reports a stacked estimate
  of -0.05 (t = -0.6) with cohort-by-year effects, but does not define its windows well enough to
  say that this is b2 - b1.

So no peer-reviewed paper I read tests the difference with calendar time held fixed. But "nobody
has tested this" cannot be written. If this study finds no extra fall at publication, that point
estimate is already public, and **the novelty of the headline is then small.**
`docs/revision2_plan.md` section 7 says work stops if existing work already answers the question. My
reading is that it is not answered to a citable standard, but this is the lead's and the owner's
call, not mine.

| Source | Both changes | Difference tested (SE, t or p) | With month effects or same month | Data after 2013 | Robust to staggered timing with varying effects | Peer reviewed |
|---|---|---|---|---|---|---|
| McLean and Pontiff 2016 | yes | yes (p) | coefficients only | no | no | yes |
| Jacobs and Mueller 2020 | yes | yes (p) | coefficients only | to 2015 | no | yes (I read the accepted version) |
| Penasse (2017 draft) | yes | no | coefficients only | to 2016 | no | a short version is published, not read |
| Chen, Lopez-Lira, Zimmermann v7 | yes | SE on increment | no | published returns from the October 2024 release | no | no |
| Meng and Chen v2 | yes | no | no for the pooled model | to 2024 | no | no |
| Alpha in Academia post | yes | yes (t) | yes | to 2024 | no | no |
| Dadoo and Gao (abstract) | partly | unclear | cohort-by-year | to 2024 | stacked; details unknown | student journal |

The "robust to staggered timing" column is my judgement from what each source says it ran.

## Source by source

Differences marked "my subtraction" are arithmetic I did on printed numbers. They have no published
standard error.

### McLean and Pontiff (2016), Journal of Finance 71(1): 5-32

Version read: the published article (journal page layout), copy at
https://gwern.net/doc/economics/2016-mclean.pdf, full text of pp. 5-27.

**Design.** 97 predictors, extreme-quintile long-short returns, sample ending 2013. Predictor fixed
effects with two dummies (equation 1, p. 12). Post-sample is months after the original sample ends
and before publication. Post-publication is months after publication. Publication is the year and
month on the journal cover (p. 11). Variants with library arrival stamps and with the first SSRN date
are reported on p. 11: the library version gave "nearly identical results" and with SSRN dates they "again obtain the same results". Standard errors come from feasible GLS allowing contemporaneous
correlation; they say clustering on time gives similar results (p. 12).

| Specification | b1 (post-sample) | b2 (post-publication) | b2 - b1 (my subtraction) | Test of b1 = b2 |
|---|---|---|---|---|
| Table II col 1, 97 predictors (p. 13) | -0.150 (0.077) | -0.337 (0.090) | -0.187 | p = 0.024 |
| Table II col 2, 85 predictors | -0.180 (0.085) | -0.387 (0.097) | -0.207 | p = 0.021 |
| Table III col 3, time trend and post-1993 (p. 19) | -0.190 (0.081) | -0.362 (0.124) | -0.172 | not reported |
| Table III col 4, **time fixed effects** | -0.179 (0.080) | -0.310 (0.122) | -0.131 | not reported |

Units are percent a month.

**Raw means or regression coefficients?** The headline 26% and 58% are **regression coefficients**
(-0.150 and -0.337) divided by the raw in-sample mean of 0.582 (p. 13). The raw means in Table I
(p. 11: 0.582, 0.402, 0.264) give different declines, 30.9% and 54.6% (my arithmetic). The raw means
weight each predictor equally; the regression pools months.

**What this means for the plan's benchmarks** (reported, not a proposal to change the deposited
design). As a share of the in-sample mean, the publication increment is 23.7% from raw means, 32%
from Table II and 22.5% from the time-fixed-effects column (0.131 / 0.582, my arithmetic). The last,
which is the closest to the plan's primary model, is below the 23.7% main benchmark.

**Finer timing.** Figure 2 and pp. 16-17: the first 12 months post-sample look like the in-sample
months; after that and before publication returns are more than 20 bps lower; they stay there for two
years after publication and fall further in years three and four.

**Leaves open.** A test of b2 - b1 with time fixed effects; years after 2013; month or two-way
clustering shown beside each other; a benchmark for how large a difference matters.

**How their design compares with this study.** Same three windows and fixed effects. This study has
208 predictors against 97, data to 2023, year-only dates against cover months, month effects as the
primary model, a pre-stated size that matters and a rule for reading the interval.

### Jacobs and Mueller (2020), Journal of Financial Economics 135(1): 213-230

**Now read in full text.** Version read: the authors' accepted draft, "This version: October 2018,
Journal of Financial Economics, forthcoming", hosted at
https://www.wiwi.hu-berlin.de/en/Professorships/bwl/finance/seminars/papers-fin-acc-res-seminars/17s/jacobs.pdf.
The published typeset article was not read, so cite page and table numbers as the October 2018
draft. This replaces the slides-only note in `docs/revision/literature.md`.

**Design.** 241 anomalies, 39 markets, January 1980 to December 2015. In-sample starts at the later
of the original sample start and 1980, so pre-sample months are excluded (PDF p. 9). Post-publication
starts in the publication month. Anomaly fixed effects, standard errors clustered by month
(PDF p. 16).

**US results** (percent a month, PDF p. 38 for Table 4, p. 40 for Table 6):

| Specification | b1 | b2 | b2 - b1 (my subtraction) | Test |
|---|---|---|---|---|
| Equal weighted | -0.276 (t -3.43) | -0.450 (t -4.75) | -0.174 | p = 0.033 (footnote 7, PDF p. 17) |
| Value weighted | -0.173 (t -2.02) | -0.305 (t -2.96) | -0.132 | p = 0.100 |
| Equal weighted, month fixed effects | -0.119 (t -2.18) | -0.168 (t -2.18) | -0.049 | none |
| Value weighted, month fixed effects | -0.116 (t -1.79) | -0.189 (t -2.50) | -0.073 | none |
| Equal weighted, linear trend | -0.188 (t -2.68) | -0.299 (t -2.62) | -0.111 | none |

The US in-sample mean is 0.724 equal weighted, so the month-effects difference is about 7% of it (my
arithmetic), well under both of the plan's benchmarks. No test or SE is given for it.

**Leaves open.** The test under month effects; data after 2015. Their subject is international
markets, where they find no reliable post-publication decline.

### Alpha in Academia, "A Drift, Not an Event" (also headed "The Calendar, Not the Paper"), 18 September 2026

https://www.alphainacademia.com/p/a-drift-not-an-event. **Closest match to the question, and the
weakest source.** No named author, not peer reviewed, marked paid. I read only what the page served:
it stops at "Keep reading with a 7-day free trial", partway through the results. I read it through
WebFetch, which summarises the page with a small model, so check any quotation in a browser before
using it. No code or data link was on the page.

Data: Open Source Asset Pricing, October 2025 release, 210 of 212 predictors, to December 2024.
Pre-sample months are kept as their own regime, not counted as in-sample. Publication year counts as
pre-publication. Standard errors clustered by month.

In-sample 0.671% a month, post-sample -0.247 (t -3.77), post-publication -0.338 (t -6.56).

| Difference (post-publication minus post-sample) | Points a month | t | 95% interval |
|---|---|---|---|
| Pooled | -0.090 | -1.30 | -0.227 to +0.046 |
| Pooled, against each anomaly's own average | -0.118 | -1.64 | not shown |
| Within the same month | +0.035 | 0.67 | not shown |
| Within the same month, against own average | +0.002 | 0.03 | not shown |

The row closest to this study's primary model (anomaly and month effects) is the last one, +0.002,
t = 0.03. Its interval **cannot** be recovered: with figures rounded this much the implied standard
error runs from about 0.04 to 0.10, so I cannot say whether it excludes a fall of 23.7% of the
in-sample mean (about 0.16). The month-effects-only row (+0.035, t = 0.67) implies roughly -0.07 to
+0.14 (my arithmetic). Data and method differ from the plan's, so none of this is a result for this
study, but readers may treat it as prior art.

### Dadoo and Gao, "Do Anomalies Die When They Are Published?"

Journal of Student-Scientists' Research 8 (2026), ASSIP abstracts issue, published 24 September 2026,
https://journals.gmu.edu/jssr/article/view/5634. **Abstract only; the page offers no download.** The
DOI shown, 10.13021/jssr2026.5634, could not be checked at Crossref (404).

212 predictors, 173,302 anomaly-months to 2024. Post-publication returns 0.27 points lower with
anomaly effects (t -7.9) and 0.24 lower with anomaly and month effects (t -3.2). Stacked
difference-in-differences: -0.37 (t -5.2) with cohort-anomaly effects and -0.05 (t -0.6) with
cohort-by-calendar-year effects. It also shuffles publication dates within each anomaly's out-of-sample
life: the true date is not special for the level decay (p = 0.31) and only marginally for the
incremental effect (p = 0.08). This is prior work for the plan's reassigned-date check (A6). The abstract does not define the comparison window precisely enough
to know whether 0.27 and 0.24 are b2 or b2 - b1. The authors call the decline largely an
out-of-sample effect.

### Chen, Lopez-Lira and Zimmermann, arXiv:2212.10317 (v7, December 2025)

Read for this question: Table IA.9 (PDF p. 53), section 6 (p. 27) and IA.6 (p. 55).

**Table IA.9** regresses long-short returns on Post-Sample and Post-Pub dummies with interactions for
risk and mispricing explanations, clustered by month. Column 2: Post-Sample -25.4 (7.1), Post-Pub
-4.2 (7.8) bps. Column 4: -22.9 (10.7) and -3.0 (12.5). Intercept 71.4. Because both dummies appear
together and Post-Pub is "defined similarly", I read Post-Pub as the increment at publication
(b2 - b1) for the baseline group. That is my reading; the note does not say so. The return unit is
printed as "bps pm, scaled" without saying how. The table has no month effects. The paper's subject
is risk versus mispricing, not timing.

The conclusion says noise makes it hard to "separate publication effects (McLean and Pontiff 2016)
from technological changes" (p. 27). That is a statement of the open problem from a strong source.

**New here beyond it:** month effects, a direct estimate and interval for b2 - b1 without the risk
interactions, and stacked designs. **Not new:** the finding that about half the in-sample return
survives, and that the fall starts at sample end.

### Meng and Chen, arXiv:2605.23905v2 (7 December 2026)

Re-read for this question: PDF pp. 1-17 and parts of appendices C and H; the rest was only text searched. The library has 212 predictors and they keep **210** (PDF
p. 3); "210" and "212" in the earlier note are both right.

Table 1 (PDF p. 5), pooled, predictor fixed effects, month-clustered: b1 = -0.16 (0.07) and
b2 = -0.24 (0.07) through 2013; -0.16 (0.07) and -0.28 (0.05) through 2024. My subtraction gives
-0.08 and -0.12. **No test or SE for the difference, and no month fixed effects in this model.**
Their main baseline counts pre-start months as in-sample (36,964 observations, 33.3%), the same
issue this round corrects. On the documented sample window the declines become 37% / 50% through 2013
and 37% / 55% through 2024 (Table C.1 Panel B, PDF p. 24), so the gap between the two is 13 to 18
points of the in-sample mean. Windows are year based, as ours are. Calendar-window dummies are used
for their vintage contrast, not for b2 - b1 (Table 4).

**New here beyond it:** the test of b2 - b1, month effects, a stated size that matters, power, stacked
designs. **Honest size of that:** it is a modest step on nearly the same data. Their Table 1 already
shows that most of the pooled fall is present before publication.

### Penasse, "Understanding Alpha Decay" (working paper dated 18 December 2017)

26 anomalies, value weighted, July 1963 to December 2016, predictor fixed effects, plus a dummy for
six months either side of publication. Table I (PDF p. 24): post-sample -0.186 (t -1.35) and
post-publication -0.224 (t -1.49) without that dummy; with time fixed effects and the dummy,
-0.214 (t -1.37) and -0.263 (t -1.67). No test of the difference. The paper's point is that returns
should rise while prices adjust, so a window around publication can contaminate b2. The published
version (Management Science 68(5): 3966-3973) is much shorter and was not read.

### Falck, Rej and Thesmar, arXiv:2105.01380 (May 2021)

72 strategies, Sharpe ratios before and after publication. No sample-end window. Figure 4 (PDF p. 25)
shows performance falling about a year and a half **before** publication, which they link to
preprint circulation. Published as "When do systematic strategies decay?", Quantitative Finance 22(11):
1955-1969 (not read).

### Chen and Zimmermann, "Publication Bias in Asset Pricing Research", arXiv:2209.13623 (v3)

A review. Uses sample end as event time: returns fall about 25% three years post-sample and 40% five
years post-sample, reaching the 50% post-publication figure about ten years out (section 4.2, PDF
pp. 20-21). No separate publication effect is estimated.

### Looked at and not about this question

* Linnainmaa and Roberts (2018; June 2017 draft read in part): pre-sample, in-sample and post-sample
  periods; I found no publication split.
* Ivkovic and Zekhnini, "Publication Effect: Accelerating Anomalies" (17 March 2026, read in part):
  short-horizon reactions around accounting disclosure dates before and after publication.
* Marrow (working paper copy dated 2024 in its address): a text search found no sample-end split.
* Search summaries only, **do not cite for any claim**: Calluzzo, Moneta and Topaloglu (2019); Bowles,
  Reed, Ringgenberg and Thornock, "Anomaly Time"; Shanaev and Ghimire (2021); Jensen, Kelly and
  Pedersen's in-sample analysis (not re-read).

## What this study can still claim

Do not claim to be first to separate sample end from publication, to test the difference, or to add
month effects. What I did not find in any source read:

1. An interval for b2 - b1 judged against a size fixed in advance, with a power analysis.
2. Month and anomaly clustering and a block bootstrap side by side for that difference.
3. Separate stacks for the two events, with controls that keep their status.
4. An estimator built for two staggered events with varying effects.
5. Date swaps constrained to keep the real publication lags, with sample dates held fixed.

Other checks in the plan have precedents: publication dates shuffled (Dadoo and Gao), other
publication dates (McLean and Pontiff, p. 11; Meng and Chen, section 3.2) and returns collapsed to
the paper level (Jacobs and Mueller, section 3.2, online appendix, not read).

**On the benchmark.** The published month-effects differences I computed above are about 22.5% of
the in-sample mean (McLean and Pontiff), 7% (Jacobs and Mueller, equal weighted) and 16% (value
weighted: 0.073 / 0.464). All are below the plan's 23.7%. So excluding the
benchmark does not by itself exclude these earlier estimates. Whether an interval also excludes them
has to be read from that interval, on a stated scale: bps, or a share of this study's in-sample mean.
The design is not changed here.

These are gains in rigour, not a new finding. This study is also not blind (plan section 2), which
limits what "fixed in advance" can carry.

## Candidate estimators (no choice made)

The structure: two absorbing treatments, the second after the first, both staggered, and no
never-treated predictor. Last sample year is 2014 and last publication year 2016 (plan section 3.2),
so no comparison exists for publication after December 2016, or for sample end after 2014 when units
are censored at publication.

| Method | Comparison group | What it needs from this design | Version read |
|---|---|---|---|
| Borusyak, Jaravel and Spiess (2024), imputation | All untreated observations, used to fit unit and period effects | Run it once per event (for publication, "untreated" means post-sample). Months with no untreated unit give no identified period effect, and some long-run effects are not identified (their section 3.4). No anticipation and parallel trends | arXiv v5, searched and read in part |
| Callaway and Sant'Anna (2021), group-time effects | Not-yet-treated groups (no never-treated here) | When all units are eventually treated, effects are identified only before the last group is treated, less any anticipation, and not for that last group (PDF p. 11) | arXiv, 1 December 2020, read in part |
| Sun and Abraham (2021), interaction weighted | The last-treated cohort when there is no never-treated group (PDF p. 5) | Sample must stop before the last cohort is treated. A small last cohort makes a thin control. No anticipation | arXiv, 22 September 2020, read in part |
| de Chaisemartin and D'Haultfoeuille (2023), several treatments | For the second treatment, groups with the same first-treatment date not yet given the second | Fits this design most directly: their Assumption 6 is staggered, absorbing, second after first. Needs cohorts sharing a sample-end year with different publication years (Assumption 10), no anticipation, and that the first effect evolves the same way across groups (Assumption 9) (PDF pp. 42-44) | arXiv v8, read in part |

Two cautions apply to all four. Circulation of working papers before publication strains the no
anticipation assumption (Falck et al., Figure 4). And with year-only dates, post-sample months can
include months after the article appeared.

Stacked designs are already in the plan. For reference: Wing, Freedman and Hollingsworth, "Stacked
Difference-in-Differences", NBER working paper 32054 (not read; the NBER page returned 403, so
[NEEDS VERIFICATION]).

## Sources reached and not reached

* Reached: WebSearch, arXiv, journal and author or university pages listed above, RePEc/EconPapers,
  Crossref (some requests).
* **Not reached:** Google Scholar (the fetch was redirected to a sync page and I did not follow it);
  SSRN (403 on the one page tried); Web of Science (subscription, not tried); NBER (403); the
  Linnainmaa and Roberts author page at Wharton (redirects to a 404). Crossref returned 429 for one
  record and EconPapers was used instead. **SSRN, Google Scholar and Web of Science are still not
  searched** except where WebSearch happened to index them. A person with access should repeat the
  search before anything says "no published paper".

## Search terms

1. anomaly returns decay at end of original sample versus publication date, separate effects, difference post-sample post-publication month fixed effects
2. SSRN "when do anomalies decay" sample end publication date return predictability 2025 2026
3. stacked difference-in-differences staggered publication dates anomaly returns unpublished predictors control group
4. Falck Rej Thesmar "Why and how systematic strategies decay" out-of-sample decay publication date
5. Penasse "Understanding alpha decay" publication anomaly
6. Calluzzo Moneta Topaloglu "When anomalies are publicized broadly, do institutions trade accordingly?"
7. Bowles Reed Ringgenberg Thornock "Anomaly Time" information release dates
8. Jacobs Mueller "Anomalies across the globe" full text SSRN
9. Ivkovich Zekhnini "Dissecting the Timing of Anomalies" SSRN 4606746
10. "post-sample" "post-publication" coefficients "calendar time" anomalies "month fixed effects" publication effect disappears
11. NBER working paper return predictability decay after sample period versus after publication
12. RePEc IDEAS "publication effect" versus "sample end" factor premium decline test difference international
13. Linnainmaa Roberts "The History of the Cross-Section of Stock Returns"
14. Shanaev Ghimire anomaly publication effect event study decay
15. Dadoo Gao anomalies published; Alpha in Academia McLean Pontiff calendar-month unpublished anomalies
16. arXiv q-fin 2026 anomaly decay sample end versus publication event study unpublished predictors calendar time
17. China OR Europe OR crypto anomalies post-sample versus post-publication decline test equality McLean Pontiff
18. One search each for the publication details of the four estimator papers

## Proposed references (paper/references.bib not edited)

"Checked" names the page the fields were compared with. Already in the bib: McLean and Pontiff, Jacobs
and Mueller, Chen, Lopez-Lira and Zimmermann, Meng and Chen.

| Key | Fields | Checked |
|---|---|---|
| borusyak2024revisiting | Borusyak, Kirill; Jaravel, Xavier; Spiess, Jann. "Revisiting Event-Study Designs: Robust and Efficient Estimation". Review of Economic Studies 91(6): 3253-3285, 2024. doi 10.1093/restud/rdae007 | Crossref |
| callaway2021difference | Callaway, Brantly; Sant'Anna, Pedro H. C. "Difference-in-Differences with multiple time periods". Journal of Econometrics 225(2): 200-230, 2021. doi 10.1016/j.jeconom.2020.12.001 | EconPapers (Crossref returned 429) |
| sun2021estimating | Sun, Liyang; Abraham, Sarah. "Estimating dynamic treatment effects in event studies with heterogeneous treatment effects". Journal of Econometrics 225(2): 175-199, 2021. doi 10.1016/j.jeconom.2020.09.006 | Crossref |
| dechaisemartin2023several | de Chaisemartin, Clement; D'Haultfoeuille, Xavier. "Two-way fixed effects and differences-in-differences estimators with several treatments". Journal of Econometrics 236(2): 105480, 2023. doi 10.1016/j.jeconom.2023.105480 | Crossref |
| penasse2022understanding | Penasse, Julien. "Understanding Alpha Decay". Management Science 68(5): 3966-3973, 2022. doi 10.1287/mnsc.2022.4353. Numbers above come from the 2017 working paper, not this version | Crossref |
| falck2022when | Falck, Antoine; Rej, Adam; Thesmar, David. "When do systematic strategies decay?". Quantitative Finance 22(11): 1955-1969, 2022. doi 10.1080/14697688.2022.2098810 | Crossref |
| linnainmaa2018history | Linnainmaa, Juhani T.; Roberts, Michael R. "The History of the Cross-Section of Stock Returns". Review of Financial Studies 31(7): 2606-2649, 2018. doi 10.1093/rfs/hhy030 | Crossref |
| calluzzo2019when (only if cited) | Calluzzo, Paul; Moneta, Fabio; Topaloglu, Selim. "When Anomalies Are Publicized Broadly, Do Institutions Trade Accordingly?". Management Science 65(10): 4555-4574, 2019. doi 10.1287/mnsc.2018.3066 | Crossref |
| chen2022publication | Chen, Andrew Y.; Zimmermann, Tom. "Publication Bias in Asset Pricing Research". arXiv:2209.13623, v1 27 September 2022, v3 21 September 2023, no journal reference | arXiv abstract page |
| dadoo2026anomalies | Dadoo, Christopher; Gao, Lei. "Do Anomalies Die When They Are Published?". Journal of Student-Scientists' Research 8, 2026 (abstract) | journal page only |
| alphainacademia2026drift | Alpha in Academia (no named author). "A Drift, Not an Event". Substack post, 18 September 2026, URL above | the page itself |

If the paper discusses prior evidence on b2 - b1 at all, it should cite the last two, however weak,
since they report the closest estimates.
