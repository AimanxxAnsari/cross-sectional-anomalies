"""W2 survivors (post-registration): robustness of the gross and net BY survivors.

Run: uv run python scripts/revision_survivors.py
Reads returns through the locked loader (no month after 2023-12), costs from
data/interim/costs_monthly.parquet and the pinned French factors. Writes
results/revision_survivors_{specs,by_signal,net,shortinterest}.csv.
The borrow fee grid is an assumption, not data.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from csa.data.config import REPO_ROOT
from csa.registered import REGISTERED
from csa.revision import (
    CAPM,
    alpha_row,
    load_factors,
    load_family,
    load_long,
    mean_row,
    post_publication_wide,
    windows_for,
)
from csa.revision.survivor_specs import (
    FEE_STEP,
    TRIM_K,
    break_even_fee_pct,
    fee_grid,
    first_failure,
    halves,
    net_wide,
    nw_lag_table,
    restrict_start,
    run_spec,
    short_leg_fee,
    tag,
    trim_months,
)

log = logging.getLogger("revision_survivors")
OUT = REPO_ROOT / "results"
COSTS = REPO_ROOT / "data" / "interim" / "costs_monthly.parquet"
VALIDATION = OUT / "turnover_validation.csv"
H3_PRIMARY = OUT / "h3_net_primary.csv"
LABEL = "post-registration"
SI = "ShortInterest"
MEASURES = ("raw", "capm", "six")
STARTS: tuple[str | None, ...] = (None, "2006-01", "2014-01")
Q = REGISTERED.fdr_q


def gross_specs(
    long: pd.DataFrame, family: pd.DataFrame, factors: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gross tests: measure x first month, then raw with publication shifted +1, +2, +3."""
    names = family["signalname"].tolist()
    specs, by_signal = [], []
    grid = [(m, s, 0) for s in STARTS for m in MEASURES] + [("raw", None, k) for k in (1, 2, 3)]
    for measure, start, shift in grid:
        win = windows_for(names, family, publication_shift_years=shift)
        wide = restrict_start(post_publication_wide(long, win), start)
        table, summ = run_spec(wide, measure, factors)
        sid = f"gross_{measure}_{start or 'full'}_shift{shift}"
        specs.append(
            {
                "spec_id": sid,
                "return_kind": "gross",
                "measure": measure,
                "sample_start": start or "post-publication",
                "publication_shift_years": shift,
                "borrow_fee_per_year": np.nan,
                "label": LABEL,
                **summ,
            }
        )
        if len(table):
            by_signal.append(
                tag(
                    table,
                    spec_id=sid,
                    return_kind="gross",
                    measure=measure,
                    sample_start=start or "post-publication",
                    publication_shift_years=shift,
                )
            )
        log.info("%s tested=%s by=%s", sid, summ["n_tested"], summ["n_by"])
    return pd.DataFrame(specs), pd.concat(by_signal, ignore_index=True)


def net_specs(
    gross: pd.DataFrame, costs: pd.DataFrame, names: list[str], factors: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Net tests on the 22 primary signals, raw, CAPM and six-factor."""
    net = net_wide(gross, costs, names)
    specs, by_signal = [], []
    for measure in MEASURES:
        table, summ = run_spec(net, measure, factors)
        sid = f"net_{measure}_full_shift0"
        specs.append(
            {
                "spec_id": sid,
                "return_kind": "net",
                "measure": measure,
                "sample_start": "post-publication",
                "publication_shift_years": 0,
                "borrow_fee_per_year": 0.0,
                "label": LABEL,
                **summ,
            }
        )
        by_signal.append(
            tag(
                table,
                spec_id=sid,
                return_kind="net",
                measure=measure,
                sample_start="post-publication",
                publication_shift_years=0,
            )
        )
    return net, pd.DataFrame(specs), pd.concat(by_signal, ignore_index=True)


def net_signal_file(
    by_net: pd.DataFrame, gross: pd.DataFrame, net: pd.DataFrame, h3: pd.DataFrame
) -> pd.DataFrame:
    """Per-signal net results, with the registered H3 mean and p_by beside the raw rows."""
    out = by_net.copy()
    out["gross_mean_bps_same_months"] = [
        float(gross.loc[net[s].notna(), s].mean() * 1e4) for s in out["signalname"]
    ]
    ref = h3.set_index("signalname")[["mean_bps", "p_by", "reject_by"]].add_prefix("h3_")
    ref = ref.astype({"h3_reject_by": float})
    out = out.merge(ref, left_on="signalname", right_index=True, how="left")
    out.loc[out["measure"] != "raw", ["h3_mean_bps", "h3_p_by", "h3_reject_by"]] = np.nan
    return out


def shortinterest(net: pd.DataFrame, gross: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Sub-periods, trimmed months, break-even fee and the borrow fee grid for ShortInterest."""
    rows: list[dict[str, object]] = []
    capm = factors[list(CAPM)]
    si_net, si_gross = net[SI].dropna(), gross.loc[net[SI].notna(), SI]
    for half, idx in {"full": si_net.index, **halves(pd.PeriodIndex(si_net.index))}.items():
        for kind, ser in (("gross", si_gross), ("net", si_net)):
            s = ser.loc[idx]
            for measure, res in (("raw", mean_row(s)), ("capm", alpha_row(s, capm))):
                rows.append(
                    {
                        "block": "sub_period",
                        "item": half,
                        "return_kind": kind,
                        "measure": measure,
                        "first_month": str(idx[0]),
                        "last_month": str(idx[-1]),
                        "note": "single test, no family correction",
                        "label": LABEL,
                        **res,
                        "reject_single": bool(res["p"] < Q),
                    }
                )
    rows += trim_rows(net, factors)
    rows += break_even_rows(net, factors)
    rows += fee_rows(net, factors)
    return pd.DataFrame(rows)


TRIM_NOTE = (
    "dropping the best months is biased against the signal by design, so a failure here is "
    "expected and shows only how much rests on those months; dropping the worst months is the "
    "mirror image and is biased in favour; Newey-West treats the remaining months as "
    "consecutive; only ShortInterest is trimmed, the other 21 signals are untouched"
)


def trim_rows(net: pd.DataFrame, factors: pd.DataFrame) -> list[dict[str, object]]:
    """ShortInterest without its six highest or six lowest net months, raw and CAPM.

    Months are ranked on the net return, and the same months are removed for both measures.
    Single-test p, and BY p inside the 22-signal family with only ShortInterest trimmed.
    """
    out: list[dict[str, object]] = []
    for which, item in (("top", "drop_top6"), ("bottom", "drop_bottom6")):
        trimmed, dropped = trim_months(net[SI], TRIM_K, which)
        adj = net.copy()
        adj[SI] = trimmed
        for d in dropped:
            out.append(
                {
                    "block": "trim_dropped",
                    "item": item,
                    "return_kind": "net",
                    "first_month": str(d),
                    "estimate_bps": float(net[SI].to_dict()[d] * 1e4),
                    "note": f"net return of a month dropped in {item}",
                    "label": LABEL,
                }
            )
        for measure in ("raw", "capm"):
            table, _ = run_spec(adj, measure, factors)
            r = table.loc[table["signalname"] == SI].iloc[0]
            out.append(
                {
                    "block": "trim",
                    "item": item,
                    "return_kind": "net",
                    "measure": measure,
                    "first_month": str(trimmed.dropna().index[0]),
                    "last_month": str(trimmed.dropna().index[-1]),
                    "estimate_bps": r["estimate_bps"],
                    "se_bps": r["se_bps"],
                    "t": r["t"],
                    "p": r["p"],
                    "n_months": r["n_months"],
                    "reject_single": bool(r["p"] < Q),
                    "p_by": r["p_by"],
                    "reject_by": bool(r["reject_by"]),
                    "note": TRIM_NOTE,
                    "label": LABEL,
                }
            )
    return out


def break_even_rows(net: pd.DataFrame, factors: pd.DataFrame) -> list[dict[str, object]]:
    """Break-even borrow fee: 12 x the net mean and 12 x the net CAPM alpha, percent a year."""
    capm = factors[list(CAPM)]
    s = net[SI].dropna()
    out = []
    for measure, res in (("raw", mean_row(s)), ("capm", alpha_row(s, capm))):
        out.append(
            {
                "block": "break_even",
                "item": f"net_{measure}",
                "return_kind": "net",
                "measure": measure,
                "estimate_bps": res["estimate_bps"],
                "n_months": res["n_months"],
                "break_even_pct_per_year": break_even_fee_pct(res["estimate_bps"]),
                "note": "12 x net estimate, in percent a year: the borrow fee that takes the "
                "estimate to zero, if charged on the short leg every month",
                "label": LABEL,
            }
        )
    return out


def fee_rows(net: pd.DataFrame, factors: pd.DataFrame) -> list[dict[str, object]]:
    """Net raw (BY inside the 22-signal family) and net CAPM (single test) by borrow fee."""
    capm = factors[list(CAPM)]
    fees = fee_grid()
    out, raw_rej, capm_rej, capm_by_rej = [], [], [], []
    for fee in fees:
        adj = net.copy()
        adj[SI] = short_leg_fee(adj[SI], fee)
        table, summ = run_spec(adj, "raw", factors)
        r = table.loc[table["signalname"] == SI].iloc[0]
        c = alpha_row(adj[SI].dropna(), capm)
        ct, _ = run_spec(adj, "capm", factors)
        cr = ct.loc[ct["signalname"] == SI].iloc[0]
        raw_rej.append(bool(r["reject_by"]))
        capm_rej.append(bool(c["p"] < Q))
        capm_by_rej.append(bool(cr["reject_by"]))
        common = {
            "block": "fee_grid",
            "borrow_fee_per_year": fee,
            "label": LABEL,
            "note": "borrow fee is an assumption, not data",
        }
        out.append(
            {
                **common,
                "item": "net_raw_by_family",
                "estimate_bps": r["estimate_bps"],
                "t": r["t"],
                "p": r["p"],
                "p_by": r["p_by"],
                "reject_by": bool(r["reject_by"]),
                "n_months": r["n_months"],
                "n_family_by": summ["n_by"],
            }
        )
        out.append(
            {
                **common,
                "item": "net_capm_single",
                "estimate_bps": c["estimate_bps"],
                "t": c["t"],
                "p": c["p"],
                "reject_single": bool(c["p"] < Q),
                "n_months": c["n_months"],
            }
        )
        out.append(
            {
                **common,
                "item": "net_capm_by_family",
                "estimate_bps": cr["estimate_bps"],
                "t": cr["t"],
                "p": cr["p"],
                "p_by": cr["p_by"],
                "reject_by": bool(cr["reject_by"]),
                "n_months": cr["n_months"],
            }
        )
    out.append(
        {
            "block": "fee_failure",
            "item": "net_raw_by_family",
            "label": LABEL,
            "borrow_fee_per_year": first_failure(fees, raw_rej),
            "note": f"smallest grid fee with no BY rejection; grid is 0.01% steps below "
            f"0.5% and {FEE_STEP:.1%} steps above",
        }
    )
    out.append(
        {
            "block": "fee_failure",
            "item": "net_capm_single",
            "label": LABEL,
            "borrow_fee_per_year": first_failure(fees, capm_rej),
            "note": "smallest grid fee with p >= 0.05",
        }
    )
    out.append(
        {
            "block": "fee_failure",
            "item": "net_capm_by_family",
            "label": LABEL,
            "borrow_fee_per_year": first_failure(fees, capm_by_rej),
            "note": "smallest grid fee with no BY rejection when the CAPM alphas of the 22 "
            "net signals are the family (the fee is applied to ShortInterest only)",
        }
    )
    return out


def main() -> int:
    """Run every specification and write the four CSVs."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    factors = load_factors()
    family = load_family()
    long = load_long(family["signalname"].tolist())
    g_specs, g_sig = gross_specs(long, family, factors)

    win = windows_for(family["signalname"].tolist(), family)
    gross_wide = post_publication_wide(long, win)
    val = pd.read_csv(VALIDATION).set_index("signalname")["status"]
    names = val.index[val == "pass"].tolist()
    costs = pd.read_parquet(COSTS)
    costs["month"] = pd.PeriodIndex(pd.to_datetime(costs["month"]), freq="M")
    net, n_specs, n_sig = net_specs(gross_wide, costs, names, factors)

    h3 = pd.read_csv(H3_PRIMARY)
    raw_by = set(n_sig.loc[(n_sig["measure"] == "raw") & n_sig["reject_by"], "signalname"])
    h3_by = set(h3.loc[h3["reject_by"], "signalname"])
    log.info("raw net BY survivors %s; registered H3 %s; match=%s", raw_by, h3_by, raw_by == h3_by)

    specs = pd.concat([g_specs, n_specs], ignore_index=True)
    specs.to_csv(OUT / "revision_survivors_specs.csv", index=False)
    pd.concat([g_sig, n_sig], ignore_index=True).to_csv(
        OUT / "revision_survivors_by_signal.csv", index=False
    )
    net_signal_file(n_sig, gross_wide, net, h3).to_csv(
        OUT / "revision_survivors_net.csv", index=False
    )
    lag_tab = nw_lag_table(net)
    lag_tab.to_csv(OUT / "revision_survivors_nw_lags.csv", index=False)
    reg = lag_tab[lag_tab["lag_setting"] == "registered"].set_index("signalname")
    h3i = h3.set_index("signalname")
    cols = ["mean_bps", "p", "p_by", "lags", "n_months"]
    ref = h3i.loc[reg.index, ["mean_bps", "p", "p_by", "lags", "n_months"]]
    mine = reg[["estimate_bps", "p", "p_by", "lags_used", "n_months"]]
    ok = np.allclose(mine.to_numpy(float), ref[cols].to_numpy(float), rtol=1e-9, atol=1e-9)
    log.info("registered-rule rows equal h3_net_primary: %s", ok)
    if not ok:
        raise SystemExit("registered-rule lag rows differ from results/h3_net_primary.csv")
    shortinterest(net, gross_wide, factors).to_csv(
        OUT / "revision_survivors_shortinterest.csv", index=False
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
