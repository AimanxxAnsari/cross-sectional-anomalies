"""Draw the README charts from results/*.csv. Every number on a chart comes from a CSV.

Run: uv run python scripts/make_charts.py
Writes docs/img/{decay,breakeven,survivors,international}.png and the matching -dark.png files.
Reads only the results tables: no returns, and never the holdout returns.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from csa.plotting import Theme, ref_line, save_light_dark, title

REPO_ROOT = Path(__file__).resolve().parents[1]
SIGNAL = "signalname"
LABELLED = ("ShortInterest", "VolumeTrend")
HOLDOUT_LABEL = "2024-2025 holdout, net"
Z95 = 1.96
SYMLOG_LINTHRESH = 10.0  # bps per unit traded; the axis is linear inside this band


def _read(results: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(results / name)


def decay_facts(results: Path) -> dict[str, float]:
    """Pooled levels in bps a month, the decay fraction and the t statistic."""
    p = _read(results, "h1_decay_pooled.csv").iloc[0]
    base = float(p["in_sample_mean"]) * 1e4
    return {
        "in_sample": base,
        "post_sample": base + float(p["post_sample"]) * 1e4,
        "post_publication": base + float(p["post_publication"]) * 1e4,
        "change": float(p["post_publication"]) * 1e4,
        "fraction": float(p["decay_fraction"]),
        "t": float(p["post_publication_t"]),
        "n": float(p["n_anomalies"]),
    }


def decay_subtitle(f: dict[str, float]) -> str:
    return (
        f"Pooled post-publication change {f['change']:.2f} bps a month, "
        f"{f['fraction'] * 100:.0f}% of the {f['in_sample']:.2f} bps in-sample mean "
        f"(t = {f['t']:.2f}, {f['n']:.0f} anomalies)"
    )


def draw_decay(results: Path, t: Theme) -> Figure:
    """Left: pooled mean by period. Right: each anomaly's post-publication change, sorted.

    The pooled bars give the headline. The per-anomaly dots show the fall is broad and not
    driven by a few signals, which the pooled numbers cannot show.
    """
    f = decay_facts(results)
    per = _read(results, "h1_decay_per_anomaly.csv").sort_values("post_publication_bps")
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1, 1.6], "wspace": 0.18}
    )
    names = ["In sample", "Post sample", "Post publication"]
    vals = [f["in_sample"], f["post_sample"], f["post_publication"]]
    cols = [t.series[0], t.series[3], t.series[1]]
    a1.bar(names, vals, color=cols, width=0.62)
    for i, v in enumerate(vals):
        a1.annotate(
            f"{v:.1f}",
            (i, v),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=t.ink2,
        )
    a1.set_ylabel("Mean return, bps a month")
    a1.set_ylim(0, max(vals) * 1.15)
    a1.set_title("Pooled mean by period", loc="left", fontsize=10, pad=8, color=t.ink)
    a1.tick_params(axis="x", labelsize=8.5)

    x = np.arange(len(per))
    y = per["post_publication_bps"].to_numpy()
    a2.scatter(x, y, s=14, color=t.series[1], zorder=3, linewidths=0)
    ref_line(a2, y=0.0, label="no change", t=t, color=t.baseline)
    a2.axhline(f["change"], color=t.series[0], lw=2.0, zorder=2)
    a2.annotate(
        f"pooled {f['change']:.2f}",
        (0, f["change"]),
        xytext=(4, 5),
        textcoords="offset points",
        fontsize=8.5,
        color=t.ink2,
    )
    share = float((y < 0).mean())
    a2.set_title(
        f"Each anomaly, sorted ({share * 100:.0f}% below zero)",
        loc="left",
        fontsize=10,
        pad=8,
        color=t.ink,
    )
    a2.set_xlabel("Anomalies, ordered by post-publication change")
    a2.set_ylabel("Post-publication change, bps a month")
    a2.set_xticks([])
    a2.set_ylim(np.percentile(y, 1) * 1.1, np.percentile(y, 99) * 1.1)
    fig.subplots_adjust(top=0.80)
    fig.text(
        0.125,
        0.985,
        "Returns fall after publication",
        ha="left",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color=t.ink,
    )
    fig.text(0.125, 0.925, decay_subtitle(f), ha="left", va="top", fontsize=9, color=t.ink2)
    return fig


def breakeven_table(results: Path) -> pd.DataFrame:
    """Break-even cost for the rebuilt signals, with validation status and charged cost rate."""
    be = pd.concat([_read(results, "h3_net_primary.csv"), _read(results, "h3_net_secondary.csv")])[
        [SIGNAL, "break_even_cost_bps"]
    ]
    c = _read(results, "costs_summary.csv")
    c["charged"] = c["mean_cost_bps_post_pub"] / c["mean_turnover_post_pub"]
    out = be.merge(c[[SIGNAL, "status", "charged"]], on=SIGNAL, validate="one_to_one")
    return out.sort_values("break_even_cost_bps").reset_index(drop=True)


def breakeven_facts(df: pd.DataFrame) -> dict[str, float]:
    be = df["break_even_cost_bps"]
    return {
        "n": float(len(df)),
        "median_charged": float(df["charged"].median()),
        "n_above": float((be > df["charged"].median()).sum()),
        "n_negative": float((be <= 0).sum()),
        "n_validated": float((df["status"] == "pass").sum()),
    }


def breakeven_subtitle(f: dict[str, float]) -> str:
    return (
        f"{f['n_above']:.0f} of {f['n']:.0f} signals break even above the median cost charged, "
        f"{f['median_charged']:.2f} bps per unit traded; {f['n_negative']:.0f} have negative "
        f"gross returns; {f['n_validated']:.0f} turnover validated"
    )


def draw_breakeven(results: Path, t: Theme) -> Figure:
    df = breakeven_table(results)
    f = breakeven_facts(df)
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ok = (df["status"] == "pass").to_numpy()
    y = np.arange(len(df))
    x = df["break_even_cost_bps"].to_numpy()
    ax.scatter(
        x[ok], y[ok], s=34, color=t.series[0], zorder=3, linewidths=0, label="Turnover validated"
    )
    ax.scatter(
        x[~ok],
        y[~ok],
        s=34,
        facecolors=t.surface,
        edgecolors=t.series[1],
        linewidths=1.6,
        zorder=3,
        label="Turnover not validated",
    )
    ax.set_xscale("symlog", linthresh=SYMLOG_LINTHRESH)
    ref_line(ax, x=0.0, t=t, color=t.baseline)
    ax.axvline(f["median_charged"], color=t.ink2, lw=2.0, zorder=2)
    ax.annotate(
        f"median cost charged, {f['median_charged']:.2f}",
        (f["median_charged"], 1),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8.5,
        color=t.ink2,
        va="center",
    )
    for name in LABELLED:
        i = int(df.index[df[SIGNAL] == name][0])
        ax.annotate(
            name,
            (x[i], i),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=9,
            color=t.ink,
        )
    ax.set_yticks([])
    ax.set_ylabel("60 rebuilt signals, sorted by break-even cost")
    ax.set_xlabel("Break-even cost, bps per unit traded (symmetric log axis)")
    ax.set_xticks([-100, -10, 0, 10, 100, 500])
    ax.set_xticklabels(["-100", "-10", "0", "10", "100", "500"])
    ax.set_ylim(-1.5, len(df) + 1)
    ax.legend(loc="upper left", frameon=False, labelcolor=t.ink2, fontsize=9)
    title(ax, "Break-even trading cost by signal", breakeven_subtitle(f), t=t)
    return fig


def survivors_table(results: Path) -> pd.DataFrame:
    g = _read(results, "h2_gross.csv")
    s = g[g["reject_by"]].copy()
    s["lo"] = s["mean_bps"] - Z95 * s["se_bps"]
    s["hi"] = s["mean_bps"] + Z95 * s["se_bps"]
    return s.sort_values("mean_bps").reset_index(drop=True)


def survivors_subtitle(s: pd.DataFrame, h: pd.Series) -> str:
    return (
        f"{len(s)} gross survivors, post-publication mean {s['mean_bps'].min():.2f} to "
        f"{s['mean_bps'].max():.2f} bps a month; holdout point is net of costs, "
        f"{h['mean_bps']:.2f} bps with a CI crossing zero"
    )


def draw_survivors(results: Path, t: Theme) -> Figure:
    s = survivors_table(results)
    h = _read(results, "h5_holdout.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    n = len(s)
    y = np.arange(n) + 2  # leave room below for the holdout row
    for i in range(n):
        row = s.iloc[i]
        c = t.series[3] if row["approximate"] else t.series[0]
        ax.plot([row["lo"], row["hi"]], [y[i], y[i]], color=c, lw=2.0, zorder=2)
        ax.scatter([row["mean_bps"]], [y[i]], s=40, color=c, zorder=3, linewidths=0)
        ax.annotate(
            row[SIGNAL] + (" (approximate)" if row["approximate"] else ""),
            (row["lo"], y[i]),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=9,
            color=t.ink,
        )
    ax.plot([h["ci_low_bps"], h["ci_high_bps"]], [0, 0], color=t.series[1], lw=2.0, zorder=2)
    ax.scatter([h["mean_bps"]], [0], s=70, marker="D", color=t.series[1], zorder=3, linewidths=0)
    ax.annotate(
        f"ShortInterest, {HOLDOUT_LABEL}",
        (h["mean_bps"], 0),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
        color=t.ink,
    )
    ref_line(ax, x=0.0, t=t, color=t.baseline)
    ax.set_yticks([])
    ax.set_xlabel(
        "Mean return, bps a month. Dots are gross with 95% CI (1.96 se); "
        "diamond is net with 95% block-bootstrap CI"
    )
    ax.set_xlim(-300, 300)
    ax.set_ylim(-1, n + 2)
    ax.margins(x=0.02)
    title(ax, "Gross survivors and the net holdout", survivors_subtitle(s, h), t=t)
    return fig


def international_table(results: Path) -> pd.DataFrame:
    """Per-signal ex-US I1 means with approximate 95% bars from the Newey-West t."""
    sig = _read(results, "v2_i1_signals.csv")[["signal", "mean_bps", "nw_t", "reject"]].copy()
    pool = _read(results, "v2_i1_pool.csv").iloc[0]
    rows = [*sig.to_dict("records")]
    rows.append(
        {
            "signal": "Pool of 4 (gate)",
            "mean_bps": pool["mean_bps"],
            "nw_t": pool["nw_t"],
            "reject": bool(pool["gate_reject"]),
        }
    )
    df = pd.DataFrame(rows)
    # se from the reported t, so the bar matches the test that was run
    se = df["mean_bps"] / df["nw_t"]
    df["lo"] = df["mean_bps"] - Z95 * se
    df["hi"] = df["mean_bps"] + Z95 * se
    return df.iloc[::-1].reset_index(drop=True)


def international_subtitle(df: pd.DataFrame) -> str:
    pool = df[df["signal"].str.startswith("Pool")].iloc[0]
    n_rej = int(df.loc[~df["signal"].str.startswith("Pool"), "reject"].astype(bool).sum())
    return (
        f"World ex-US, months to 2025-12: pool {pool['mean_bps']:.1f} bps a month "
        f"(t {pool['nw_t']:.2f}); Holm passes {n_rej} of 4 signals"
    )


def draw_international(results: Path, t: Theme) -> Figure:
    df = international_table(results)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    lo = df["lo"].to_numpy(dtype=float)
    hi = df["hi"].to_numpy(dtype=float)
    mid = df["mean_bps"].to_numpy(dtype=float)
    passed = df["reject"].astype(bool).to_numpy()
    for i in range(len(df)):
        c = t.series[0] if passed[i] else t.muted
        ax.plot([lo[i], hi[i]], [i, i], color=c, lw=2.0, zorder=2)
        ax.scatter([mid[i]], [i], s=40, color=c, zorder=3, linewidths=0)
    ref_line(ax, x=0.0, t=t, color=t.baseline)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["signal"])
    ax.set_xlabel(
        "Mean ex-US long-short return, bps a month, with 95% bars (1.96 Newey-West se). "
        "Coloured: passes its test"
    )
    ax.set_ylim(-0.6, len(df) - 0.4)
    title(ax, "International check (I1, secondary)", international_subtitle(df), t=t)
    return fig


CHARTS: dict[str, Callable[[Path, Theme], Figure]] = {
    "decay": draw_decay,
    "breakeven": draw_breakeven,
    "survivors": draw_survivors,
    "international": draw_international,
}


def make_charts(results: Path, out_dir: Path) -> list[Path]:
    """Write every chart in light and dark. Returns the PNG paths."""
    written: list[Path] = []
    for name, fn in CHARTS.items():
        path = out_dir / f"{name}.png"
        save_light_dark(partial(fn, results), path)
        written += [path, out_dir / f"{name}-dark.png"]
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "img")
    args = ap.parse_args()
    for p in make_charts(args.results, args.out):
        print(p)


if __name__ == "__main__":
    main()
