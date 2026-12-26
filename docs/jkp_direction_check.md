# JKP direction check (before any return was read)

Done on 2026-12-26, after the v2 pre-registration was public (tag `v2-prereg`) and before the
JKP loader opened any return. Only the columns `location`, `name`, `freq`, `weighting`,
`direction`, `n_countries` and `date` were read; the `ret` column was excluded when reading.

## File

`[world_ex_us]_[all_factors]_[monthly]_[vw_cap].csv`, pinned in `data/manifest_jkp.json`.
Columns: `location, name, freq, weighting, direction, n_countries, date, ret`. One location
(`world_ex_us`), one frequency (`monthly`), one weighting (`vw_cap`).

| JKP factor | OSAP signal | direction | first month | last month | months |
|---|---|---|---|---|---|
| `ret_1_0` | STreversal | -1 | 1986-02 | 2025-12 | 479 |
| `niq_su` | EarningsSurprise | 1 | 2000-05 | 2025-12 | 306 |
| `pi_nix` | Tax | 1 | 1986-01 | 2025-12 | 480 |
| `div12m_me` | DivYieldST | 1 | 1986-12 | 2025-12 | 469 |

## Is `ret` already signed?

Yes. The JKP documentation (https://jkpfactors.s3.amazonaws.com/documents/Documentation.pdf,
section on factor construction) says: "The factor is then defined as the high-tercile return
minus the low-tercile return, corresponding to the excess return of a long-short
zero-net-investment strategy. The factor is long (short) the tercile identified by the original
paper to have the highest (lowest) expected return." The `direction` column records which tercile
that was ("1" means long the high tercile, "-1" means short it).

So `ret` is used as given, as section 2 of the pre-registration expected. No multiplication by
`direction` is needed, and no deviation is logged for direction.

## Column names

The file has one count column, `n_countries`, instead of the `n_stocks` and `n_stocks_min`
columns the loader assumed from the tidyfinance description. The count is unused in the
analysis. The loader's schema was changed to match the real file, under the "file-format adapter"
rule in section 11, and logged as a deviation before any return was read.
