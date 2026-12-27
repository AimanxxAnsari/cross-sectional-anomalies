# Evidence pack for the white paper

This folder is an evidence pack. It holds the text, tables, figures and numbers that a white paper can
draw on. It is not the paper. Registered results (fixed before the data were read) are never replaced.
Everything run after them is labelled post-registration.

Built from commit `c8a652c` on branch `revision-1` (results, figures and tables). The commit that last
changed each source file is in `numbers.json`, field `commit`.

## Text files

| File | What it is |
|---|---|
| `README.md` | This index. |
| `summary.md` | Two pages: the question, why it is not new, a narrower framing with candidate titles, the main findings in order of strength, and what cannot be claimed. |
| `methods.md` | Data (release, commit, checksums), windows, tests, formulas (Newey-West, Benjamini-Yekutieli, pooled regression with fixed effects, permutation, alphas, costs, power), the registered design, and every deviation. |
| `limitations.md` | What could change a conclusion, ranked by how much. |
| `disclosure.md` | A factual statement of how AI tools were used. Draft for the owner to approve. Items marked "owner to confirm" cannot be verified from the repository. |
| `defence-notes.md` | The 15 hardest questions a referee or interviewer would ask, with short answers, reasoning, numbers and concessions. |

## Figures (`figures/`, each as `.pdf` and `.png`)

| Name | Shows |
|---|---|
| `fig1_break_years` | Post-publication coefficient when a calendar break dummy is added, for every break year from 1995 to 2010, pooled and with anomaly fixed effects. |
| `fig2_era_window_means` | Mean return by window (in-sample, post-sample, post-publication) and calendar era. |
| `fig3_spec_curve` | The specification curve: survivor count across the 1,944 combinations. |
| `fig4_borrow_fee` | ShortInterest net result against an assumed annual borrow fee. |
| `fig5_breakeven_costs` | Break-even trading costs of the survivors. |
| `fig6_permutations` | Three shuffles on one scale: date pairs with both fixed effects, publication years only with the same fixed effects, and publication years only in the pooled model. |
| `fig7_tiny_stocks` | Registered survivors in the value-weighted and liquidity-screened portfolio files. |

## Tables (`tables/`, CSV)

| Name | Contents |
|---|---|
| `table1_registered_results` | Registered results H1 to H5 and the international check, with the later reading. |
| `table2_decay_models` | The post-publication coefficient in every decay model, including all 16 break years. |
| `table3_survivors_by_measure_and_period` | Survivors by return measure, sample period and date shift. |
| `table4_shortinterest_checks` | ShortInterest checks: Newey-West lags, sub-periods, extreme months, borrow fee. |
| `table5_costs_of_survivors` | Cost status of the 11 registered gross survivors. |
| `table6_tiny_stocks` | Registered survivors in the value-weighted and liquidity-screened files. |
| `table7_spec_curve_by_choice` | Survivor count for each value of each choice in the specification curve. |
| `table8_signal_robustness` | Survival share of the registered 11 and the ten other signals with the highest share. |
| `table9_power` | Power of the registered holdout test for ShortInterest. |
| `table10_part1_case_study` | Part 1 momentum case study: interval and detectable outperformance. |
| `NOTES.csv` | Title, units, source files and status of each table. |

Other files in the pack:

| File | Contents |
|---|---|
| `numbers.json` | The numbers the paper may use, unrounded, each with its unit, source file, commit and status (registered or post-registration). Start from the `headline` block. |
| `references.bib` | References, each checked against Crossref, the publisher page or arXiv. Entries that could not be checked are left out and listed in `docs/revision/literature.md`, section 7. |

## How to read it

* Numbers are in bps a month unless stated. After each number or group of numbers the source file is given in
  backticks. Files in `results/` are in this repository. The Part 1 figures come from
  `momentum-trading-strategy/results/revision_power.csv` in the companion repository.
* "Registered" and "post-registration" are labels, used throughout.
* The reference numbers from an earlier review (author not recorded, see `disclosure.md`, item 2) were seen before the checks were built. See `methods.md`,
  section 7.
* Literature numbers come only from `docs/revision/literature.md`, with the version read stated in the text.
* Tables and text that use JKP data (including the international check in `summary.md`) carry the attribution: Derived from JKP Global Factor Data
  (https://jkpfactors.com), Jensen, Kelly and Pedersen (2023), CC BY-NC 4.0. Changes: monthly returns
  summarised into means, t-statistics and tests.
* Part 1 uses Bloomberg price data that cannot be redistributed, so its backtests cannot be rebuilt here.

## Rebuilding

Results are rebuilt from the pinned OSAP release (`data/manifest.json`) with the scripts in `scripts/`. The
revision scripts are `scripts/revision_*.py`. The pack itself is built by `scripts/build_pack_figures.py`,
`scripts/build_pack_tables.py` and `scripts/build_pack_numbers.py`. Results from live data sources state their data-through date
in `methods.md`, section 1. JKP files are not committed and may be overwritten by their owner.
