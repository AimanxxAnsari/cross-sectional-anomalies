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
    fee_grid,
    first_failure,
    halves,
    net_wide,
    restrict_start,
    run_spec,
    short_leg_fee,
    tag,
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
    """Lags (not done), sub-periods and the borrow fee grid for ShortInterest."""
    rows: list[dict[str, object]] = [
        {
            "block": "signal_lag",
            "item": f"lag_{k}",
            "status": "not done",
            "note": "needs stock returns to rebuild a lagged long-short return; the data has "
            "signals and spreads only (no CRSP returns), so any lagged series would be an "
            "approximation",
            "label": LABEL,
        }
        for k in (0, 2, 4, 8, 12, 18)
    ]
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
    rows += fee_rows(net, factors)
    return pd.DataFrame(rows)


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
    shortinterest(net, gross_wide, factors).to_csv(
        OUT / "revision_survivors_shortinterest.csv", index=False
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
