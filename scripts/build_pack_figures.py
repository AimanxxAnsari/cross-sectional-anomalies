"""Draw the evidence-pack figures (paper/pack/figures) and two README charts from results/*.csv.

Run: uv run python scripts/build_pack_figures.py
Writes fig1..fig7 as vector PDF and 300 dpi PNG on white, readable in greyscale (marker, line
style and hatching carry the identity, never hue alone). Writes docs/img/break-years{,-dark}.png
and docs/img/spec-curve{,-dark}.png in the repo's house style. Every plotted or annotated number
is read from a results CSV. No returns are read.

The PDFs are byte-reproducible: the creation date is None and fonts are embedded as Type 42.
"""

# mypy: disable-error-code="arg-type,call-overload,dict-item,index,operator"
# These are pandas-stubs and matplotlib-stubs scalar typing noise on row lookups and rc dicts.
from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from csa.plotting import Theme, save_light_dark

REPO_ROOT = Path(__file__).resolve().parents[1]
Z95 = 1.96
PNG_DPI = 300
FEW_ANOMALIES = 30  # era cells with fewer anomalies than this are marked as thin
BREAK_YEARS = range(1995, 2011)
SIGNAL = "signalname"
SYMLOG_LINTHRESH = 10.0
N_BINS = 54  # spec-curve density panel: 1,944 combinations in bins of 36

INK = "#111111"
MID = "#555555"
LIGHT_GREY = "#bbbbbb"
ACCENT = "#1f5fa8"  # dark enough to read as a dark grey in greyscale

PACK_RC: dict[str, Any] = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9.5,
    "axes.edgecolor": MID,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e4e4e4",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 100,
}


def _read(results: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(results / name)


def save_pack_figure(fig: Figure, stem: Path) -> list[Path]:
    """Save ``stem``.pdf and ``stem``.png. PDF metadata is fixed so reruns are byte-identical."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = stem.with_suffix(".pdf"), stem.with_suffix(".png")
    fig.savefig(pdf, metadata={"CreationDate": None, "Creator": "csa build_pack_figures"})
    fig.savefig(png, dpi=PNG_DPI, metadata={"Software": None})
    plt.close(fig)
    return [pdf, png]


# ---------------------------------------------------------------- figure 1


def break_year_table(results: Path) -> pd.DataFrame:
    """Post-publication coefficient (bps a month) by break year, pooled and anomaly FE."""
    m = _read(results, "revision_decay_models.csv")
    m["model_id"] = m["model_id"].astype(str)
    rows = []
    for y in BREAK_YEARS:
        for kind, key in (("pooled", f"4_{y}"), ("anomaly fixed effects", f"4fe_{y}")):
            r = m[m["model_id"] == key].iloc[0]
            rows.append(
                {
                    "year": y,
                    "model": kind,
                    "coef": r["coef_bps"],
                    "lo": r["coef_bps"] - Z95 * r["se_bps"],
                    "hi": r["coef_bps"] + Z95 * r["se_bps"],
                }
            )
    return pd.DataFrame(rows)


def registered_coef(results: Path) -> float:
    m = _read(results, "revision_decay_models.csv")
    return float(m.loc[m["model_id"].astype(str) == "1", "coef_bps"].iloc[0])


def draw_fig1(results: Path) -> Figure:
    df = break_year_table(results)
    reg = registered_coef(results)
    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    styles = {
        "pooled": dict(marker="o", mfc=INK, color=INK, ls="-", dx=-0.12),
        "anomaly fixed effects": dict(marker="s", mfc="white", color=MID, ls="--", dx=0.12),
    }
    for kind, s in styles.items():
        d = df[df["model"] == kind]
        x = d["year"].to_numpy() + s["dx"]
        ax.errorbar(
            x,
            d["coef"],
            yerr=[d["coef"] - d["lo"], d["hi"] - d["coef"]],
            fmt=s["marker"],
            mfc=s["mfc"],
            color=s["color"],
            ls=s["ls"],
            lw=1.0,
            ms=5.5,
            capsize=2.5,
            label=f"{kind} (break dummy added)",
        )
    ax.axhline(0, color=MID, lw=0.8)
    ax.axhline(reg, color=ACCENT, lw=1.4, ls=":", label=f"registered estimate, no break: {reg:.1f}")
    ax.set_xticks(list(BREAK_YEARS))
    ax.set_xlabel("Calendar break year (dummy for months after December of this year)")
    ax.set_ylabel("Post-publication coefficient, bps a month (95% interval)")
    ax.set_title("Post-publication effect after allowing a calendar break")
    ax.legend(loc="lower right")
    return fig


def draw_break_years_readme(results: Path, t: Theme) -> Figure:
    """README version of figure 1, in the house style."""
    df = break_year_table(results)
    reg = registered_coef(results)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (kind, mk) in enumerate((("pooled", "o"), ("anomaly fixed effects", "s"))):
        d = df[df["model"] == kind]
        ax.errorbar(
            d["year"].to_numpy() + (-0.1 if i == 0 else 0.1),
            d["coef"],
            yerr=[d["coef"] - d["lo"], d["hi"] - d["coef"]],
            fmt=mk,
            color=t.series[i],
            ms=5,
            lw=1.0,
            capsize=2,
            label=kind,
        )
    ax.axhline(0, color=t.baseline, lw=1.2)
    ax.axhline(reg, color=t.ink2, lw=1.2, ls=":", label=f"registered, no break: {reg:.1f}")
    ax.set_xticks(list(BREAK_YEARS))
    ax.set_xlabel("Calendar break year")
    ax.set_ylabel("Post-publication coefficient, bps a month (95% interval)")
    ax.set_title("The post-publication effect depends on the calendar break year", loc="left")
    ax.legend(loc="lower right")
    return fig


# ---------------------------------------------------------------- figure 2

ERAS = [
    ("before_1995", "Before 1995"),
    ("1995_2004", "1995 to 2004"),
    ("2005_2014", "2005 to 2014"),
    ("2015_2023", "2015 to 2023"),
]
WINDOWS = [
    ("in_sample", "In sample", "o", INK, INK),
    ("post_sample", "Post sample", "s", MID, "white"),
    ("post_publication", "Post publication", "^", ACCENT, LIGHT_GREY),
]


def draw_fig2(results: Path) -> Figure:
    d = _read(results, "revision_decay_era_means.csv").set_index(["era", "window"])
    fig, ax = plt.subplots(figsize=(7.8, 4.8), layout="constrained")
    offsets = {"in_sample": -0.2, "post_sample": 0.0, "post_publication": 0.2}
    for key, _label, marker, edge, _face in WINDOWS:
        for i, (era, _) in enumerate(ERAS):
            row = d.loc[(era, key)]
            x = i + offsets[key]
            if np.isnan(row["mean_bps"]):
                ax.annotate(
                    "no data",
                    (x, 0),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=MID,
                    rotation=90,
                )
                continue
            thin = row["n_anomalies"] < FEW_ANOMALIES
            ax.errorbar(
                x,
                row["mean_bps"],
                yerr=Z95 * row["se_bps"],
                fmt=marker,
                color=edge,
                mfc="white" if thin else edge,
                ms=6,
                lw=1.0,
                capsize=2.5,
            )
            if thin:
                ax.annotate(
                    f"{int(row['n_anomalies'])} anomalies",
                    (x, row["mean_bps"] + Z95 * row["se_bps"]),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=MID,
                )
    ax.axhline(0, color=MID, lw=0.8)
    ax.set_xticks(range(len(ERAS)))
    ax.set_xticklabels([lab for _, lab in ERAS])
    ax.set_xlabel("Calendar era")
    ax.set_ylabel("Mean long-short return, bps a month (95% interval)")
    ax.set_title("Mean return by window and calendar era")
    handles = [
        Line2D([], [], marker=m, color=e, mfc=e, ls="", ms=6, label=lab)
        for _, lab, m, e, _f in WINDOWS
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            color=MID,
            mfc="white",
            ls="",
            ms=6,
            label="open: under 30 anomalies",
        )
    )
    ax.legend(handles=handles, loc="upper left", ncol=2)
    return fig


# ---------------------------------------------------------------- figure 4


def fee_tables(results: Path) -> dict[str, pd.DataFrame | dict[str, float]]:
    s = _read(results, "revision_survivors_shortinterest.csv")
    grid = s[s["block"] == "fee_grid"]
    fail = s[s["block"] == "fee_failure"].set_index("item")["borrow_fee_per_year"].to_dict()
    be = s[s["block"] == "break_even"].set_index("item")["break_even_pct_per_year"].to_dict()
    return {
        "raw": grid[grid["item"] == "net_raw_by_family"].sort_values("borrow_fee_per_year"),
        "capm": grid[grid["item"] == "net_capm_by_family"].sort_values("borrow_fee_per_year"),
        "fail": fail,
        "break_even": be,
    }


def draw_fig4(results: Path) -> Figure:
    f = fee_tables(results)
    raw, capm = f["raw"], f["capm"]
    fail, be = f["fail"], f["break_even"]
    assert isinstance(raw, pd.DataFrame) and isinstance(capm, pd.DataFrame)
    assert isinstance(fail, dict) and isinstance(be, dict)
    fig, ax = plt.subplots(figsize=(7.8, 4.8), layout="constrained")
    for df, label, ls, color, mk, key in (
        (raw, "Net raw return (BY within the 22 net signals)", "-", INK, "o", "net_raw_by_family"),
        (
            capm,
            "Net CAPM alpha (BY within the 22 net signals)",
            "--",
            ACCENT,
            "s",
            "net_capm_by_family",
        ),
    ):
        x = df["borrow_fee_per_year"].to_numpy() * 100
        ax.plot(x, df["estimate_bps"], ls=ls, color=color, lw=1.6, label=label)
        stop = fail[key] * 100
        y_stop = float(np.interp(stop, x, df["estimate_bps"]))
        ax.plot([stop], [y_stop], marker=mk, color=color, mfc="white", ms=8, mew=1.6, zorder=5)
        ax.annotate(
            f"BY stops rejecting at {stop:.2f}%",
            (stop, y_stop),
            xytext=(14, 14) if key == "net_capm_by_family" else (14, 26),
            textcoords="offset points",
            fontsize=8.5,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8},
        )
    single = fail["net_capm_single"] * 100
    ax.axvline(single, color=LIGHT_GREY, lw=1.0, ls=":")
    ax.annotate(
        f"single CAPM test (no family) stops at {single:.1f}%",
        (single, 71.0),
        xytext=(-5, 0),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=MID,
    )
    ax.axhline(0, color=MID, lw=0.8)
    ax.text(
        0.01,
        0.04,
        f"estimate reaches zero at {be['net_raw']:.1f}% (raw) and "
        f"{be['net_capm']:.1f}% (CAPM, off the axis)",
        transform=ax.transAxes,
        ha="left",
        fontsize=8,
        color=MID,
    )
    ax.set_xlim(0, 10)
    ax.set_xlabel("Assumed annual borrow fee on the short leg, % a year (an assumption, not data)")
    ax.set_ylabel("ShortInterest net mean, bps a month")
    ax.set_title("ShortInterest against an assumed borrow fee")
    ax.legend(loc="upper right")
    ax.set_ylim(
        min(0.0, float(raw["estimate_bps"].min())) - 5, float(capm["estimate_bps"].max()) * 1.25
    )
    return fig


# ---------------------------------------------------------------- figure 5


def breakeven_table(results: Path) -> pd.DataFrame:
    """Break-even cost and the estimated cost charged, per rebuilt signal (bps per unit traded)."""
    be = pd.concat([_read(results, "h3_net_primary.csv"), _read(results, "h3_net_secondary.csv")])[
        [SIGNAL, "break_even_cost_bps"]
    ]
    c = _read(results, "costs_summary.csv")
    c["charged"] = c["mean_cost_bps_post_pub"] / c["mean_turnover_post_pub"]
    out = be.merge(c[[SIGNAL, "status", "charged"]], on=SIGNAL, validate="one_to_one")
    return out.sort_values("break_even_cost_bps").reset_index(drop=True)


def draw_fig5(results: Path) -> Figure:
    df = breakeven_table(results)
    fig, ax = plt.subplots(figsize=(7.8, 7.4), layout="constrained")
    ax.grid(axis="y", visible=False)
    y = np.arange(len(df))
    ok = (df["status"] == "pass").to_numpy()
    x = df["break_even_cost_bps"].to_numpy()
    ax.hlines(y, df["charged"], x, color="#cccccc", lw=0.8, zorder=1)
    ax.scatter(df["charged"], y, marker="|", s=40, color=MID, zorder=2, linewidths=1.2)
    ax.scatter(
        x[ok], y[ok], s=26, marker="o", color=INK, zorder=3, label="Break-even, turnover validated"
    )
    ax.scatter(
        x[~ok],
        y[~ok],
        s=26,
        marker="s",
        facecolors="white",
        edgecolors=INK,
        linewidths=1.1,
        zorder=3,
        label="Break-even, turnover not validated",
    )
    ax.scatter([], [], marker="|", s=40, color=MID, label="Estimated cost charged (spread)")
    ax.set_xscale("symlog", linthresh=SYMLOG_LINTHRESH)
    ax.axvline(0, color=MID, lw=0.8)
    med = float(df["charged"].median())
    ax.axvline(med, color=ACCENT, lw=1.3, ls=":")
    ax.plot([], [], color=ACCENT, lw=1.3, ls=":", label=f"Median cost charged, {med:.2f}")
    for name in ("ShortInterest", "VolumeTrend"):
        i = int(df.index[df[SIGNAL] == name][0])
        ax.annotate(
            name,
            (x[i], i),
            xytext=(8, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    ax.set_yticks([])
    ax.set_ylabel(f"{len(df)} rebuilt signals, sorted by break-even cost")
    ax.set_xlabel("Cost, bps per unit traded (symmetric log axis)")
    ax.set_xticks([-100, -10, 0, 10, 100, 1000])
    ax.set_xticklabels(["-100", "-10", "0", "10", "100", "1000"])
    ax.set_xlim(right=3000)
    ax.set_ylim(-1.5, len(df) + 1)
    ax.set_title("Break-even trading cost against the cost charged")
    ax.legend(loc="upper left")
    return fig


# ---------------------------------------------------------------- figure 6


def draw_fig6(results: Path) -> Figure:
    """Three permutation tests: two with both fixed effects on one scale, then the pooled one."""
    pairs = _read(results, "revision_decay_permutation_pairs.csv")
    years = _read(results, "revision_decay_permutation.csv")
    ps = pairs[pairs["row_type"] == "summary"].set_index("item")["value"]
    ys = years[years["row_type"] == "summary"].set_index("item")["value"]
    pair_draws = pairs[pairs["row_type"] == "draw"]
    n = int(ps["n_perm"])
    both = float(ps["actual_coef_bps"])
    panels = (
        (
            pair_draws["coef_bps"],
            both,
            "A. Date pairs shuffled\n(anomaly and month fixed effects)",
            float(ps["share_at_or_below"]),
            "#999999",
            None,
        ),
        (
            pair_draws["years_only_fe_coef_bps"],
            both,
            "B. Publication years only shuffled\n(anomaly and month fixed effects)",
            float(ps["diag_years_only_fe_share_at_or_below"]),
            "#cccccc",
            "//",
        ),
        (
            years[years["row_type"] == "draw"]["coef_bps"],
            float(ys["actual_coef_bps"]),
            "C. Publication years only shuffled\n(pooled model, no fixed effects)",
            float(ys["share_at_or_below"]),
            "#e6e6e6",
            "..",
        ),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), layout="constrained")
    bins = np.linspace(-32.0, 24.0, 57)  # one shared scale, 1 bp bins
    for ax, (draws, actual, title, share, fc, hatch) in zip(axes, panels, strict=True):
        ax.hist(draws, bins=bins, color=fc, edgecolor=MID, linewidth=0.5, hatch=hatch)
        ax.axvline(actual, color=INK, lw=1.8)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.set_title(title, fontsize=9.5)
        ax.text(
            0.98,
            0.97,
            f"actual {actual:.1f} (black line)\n"
            f"{round(share * n):,} of {n:,} draws ({share * 100:.1f}%)\n"
            "at or below the actual",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color=INK,
        )
        ax.set_xlabel("Post-publication coefficient, bps a month")
    axes[0].set_ylabel("Number of draws")
    fig.suptitle(
        "Permutation tests of the post-publication coefficient",
        x=0.01,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    return fig


# ---------------------------------------------------------------- figure 7

FILE_LABELS = {
    "PredictorPortsFull.parquet": "Original\n(reference)",
    "PredictorAltPorts_DecilesVW.parquet": "Value-weighted\ndeciles",
    "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet": "Size above\nNYSE 20th pct",
    "PredictorAltPorts_LiqScreen_Price_gt_5.parquet": "Price\nabove $5",
    "PredictorAltPorts_LiqScreen_NYSEonly.parquet": "NYSE\nonly",
    "PredictorAltPorts_LiqScreen_VWforce.parquet": "Forced value\nweighting",
}


def draw_fig7(results: Path) -> Figure:
    d = _read(results, "revision_tiny_survivors.csv")
    sigs = list(d.loc[d["file"] == "PredictorPortsFull.parquet", SIGNAL])
    files = list(FILE_LABELS)
    st = d.set_index(["file", SIGNAL])["status"]
    fig, ax = plt.subplots(figsize=(7.8, 5.6), layout="constrained")
    ax.grid(False)
    for j, f in enumerate(files):
        for i, s in enumerate(sigs):
            status = st[(f, s)]
            kw: dict[str, Any] = {"facecolor": "white", "edgecolor": MID, "lw": 0.8}
            text = ""
            if status == "yes":
                kw.update(facecolor=INK)
                text = "Yes"
            elif status == "no":
                kw.update(facecolor="#e6e6e6")
                text = "No"
            else:
                kw.update(facecolor="white", hatch="////", edgecolor="#888888")
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, **kw))
            if text:
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if status == "yes" else INK,
                )
    ax.set_xlim(-0.5, len(files) - 0.5)
    ax.set_ylim(len(sigs) - 0.5, -0.5)
    ax.set_xticks(range(len(files)))
    ax.set_xticklabels([FILE_LABELS[f] for f in files], fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(sigs)))
    ax.set_yticklabels(sigs)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("The 11 registered survivors in each portfolio file", pad=44)
    handles = [
        Patch(facecolor=INK, edgecolor=MID, label="Survives BY at 5% in that file"),
        Patch(facecolor="#e6e6e6", edgecolor=MID, label="Tested, not detected"),
        Patch(facecolor="white", edgecolor="#888888", hatch="////", label="Missing from the file"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    return fig


# ---------------------------------------------------------------- figure 3 and spec-curve chart

SPEC_SEED = 20261227  # tie-break order for combinations with the same survivor count
SPEC_CHOICES: list[tuple[str, str, dict[str, str]]] = [
    ("measure", "Return measure", {"raw": "raw", "capm": "CAPM alpha", "six": "six-factor alpha"}),
    (
        "weighting",
        "Weighting and universe",
        {
            "original": "original",
            "vw_deciles": "value-weighted deciles",
            "me_nyse20": "size above NYSE 20th pct",
            "price5": "price above $5",
            "nyse_only": "NYSE only",
            "vw_force": "forced value weighting",
        },
    ),
    ("publication_shift_years", "Window start (years after publication)", {}),
    (
        "sample_start",
        "Sample period",
        {"all": "all months", "2006-01": "from 2006", "2014-01": "from 2014"},
    ),
    ("lag_setting", "Newey-West lags", {"0": "0", "registered": "registered rule", "12": "12"}),
    ("correction", "Correction", {"by": "BY", "bh": "BH", "holm": "Holm"}),
]


def load_spec_curve(results: Path) -> pd.DataFrame:
    """The specification curve sorted by survivor count; ties in a fixed random order.

    Adds ``rank`` (0 to n-1) after sorting. Raises if the CSV is missing.
    """
    path = results / "revision_spec_curve.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/revision_spec_curve.py first")
    df = _read(results, "revision_spec_curve.csv")
    for col in ("lag_setting", "sample_start", "publication_shift_years"):
        df[col] = df[col].astype(str)
    order = np.random.default_rng(SPEC_SEED).permutation(len(df))
    df = df.iloc[order].sort_values("n_survivors", kind="stable").reset_index(drop=True)
    df["rank"] = np.arange(len(df))
    return df


def spec_density(df: pd.DataFrame) -> tuple[np.ndarray, list[str], list[int]]:
    """Share of combinations using each choice value, in bins along the sorted axis.

    Returns the (rows x N_BINS) matrix, the row labels, and the gap-row index of each choice.
    """
    bins = np.array_split(np.arange(len(df)), N_BINS)
    rows: list[np.ndarray] = []
    labels: list[str] = []
    starts: list[int] = []
    for col, _name, names in SPEC_CHOICES:
        rows.append(np.full(N_BINS, np.nan))  # gap row that carries the group title
        labels.append("")
        starts.append(len(rows) - 1)
        values = list(names) if names else sorted(df[col].unique())
        for v in values:
            used = (df[col] == v).to_numpy()
            rows.append(np.array([used[b].mean() for b in bins]))
            labels.append(names.get(v, f"+{v}"))
    return np.vstack(rows), labels, starts


def _spec_registered(df: pd.DataFrame) -> tuple[int, int, int]:
    """Rank, survivor count and number of combinations tying with the registered one."""
    reg = df[df["is_registered"].astype(bool)].iloc[0]
    n = int(reg["n_survivors"])
    return int(reg["rank"]), n, int((df["n_survivors"] == n).sum())


def _draw_spec(
    df: pd.DataFrame,
    *,
    ink: str,
    muted: str,
    line: str,
    mark: str,
    cmap: Any,
    bad: str,
    figsize: tuple[float, float],
    title: str,
) -> Figure:
    rank, n_reg, ties = _spec_registered(df)
    dens, labels, starts = spec_density(df)
    fig, (top, bot) = plt.subplots(
        2,
        1,
        figsize=figsize,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.0, 1.7]},
        sharex=True,
    )
    x = df["rank"].to_numpy()
    y = df["n_survivors"].to_numpy()
    top.step(x, y, where="post", color=line, lw=1.6)
    top.axhline(n_reg, color=muted, lw=0.9, ls=":")
    top.plot([rank], [n_reg], marker="*", ms=12, color=mark, mec=ink, mew=0.8, zorder=5)
    top.annotate(
        f"registered specification: {n_reg} survivors\n({ties} of {len(df):,} combinations tie)",
        (rank, n_reg),
        xytext=(0, 38),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        color=ink,
        arrowprops={"arrowstyle": "-", "color": muted, "lw": 0.8},
    )
    top.set_ylabel("Survivors, signals")
    top.set_title(title)
    top.set_ylim(0, float(y.max()) * 1.3)
    cmap = cmap.copy()
    cmap.set_bad(bad)
    im = bot.imshow(
        dens,
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=1,
        extent=(-0.5, len(df) - 0.5, len(labels) - 0.5, -0.5),
        interpolation="nearest",
    )
    bot.grid(False)
    bot.set_yticks(range(len(labels)))
    bot.set_yticklabels(labels, fontsize=7.5)
    for st, (_col, name, _n) in zip(starts, SPEC_CHOICES, strict=True):
        bot.text(
            0.003 * len(df),
            st,
            name,
            fontsize=7.5,
            fontweight="bold",
            color=ink,
            va="center",
            ha="left",
        )
    bot.set_xlabel(
        f"Combinations sorted by survivor count ({len(df):,}; ties in fixed random order). "
        "Shading: share of combinations in each bin using the value.\n"
        "The combinations overlap heavily, so this shows sensitivity, not a joint test."
    )
    for sp in ("left", "top", "right"):
        bot.spines[sp].set_visible(False)
    fig.colorbar(im, ax=bot, fraction=0.025, pad=0.01, label="share of bin")
    return fig


def draw_fig3(results: Path) -> Figure:
    from matplotlib.colors import LinearSegmentedColormap

    df = load_spec_curve(results)
    cmap = LinearSegmentedColormap.from_list("grey_spec", ["#ffffff", "#111111"])
    return _draw_spec(
        df,
        ink=INK,
        muted=MID,
        line=INK,
        mark="white",
        cmap=cmap,
        bad="white",
        figsize=(9.5, 8.2),
        title="Specification curve: survivors across 1,944 combinations of choices",
    )


def draw_spec_curve_readme(results: Path, t: Theme) -> Figure:
    """README version of figure 3 in the house style."""
    from matplotlib.colors import LinearSegmentedColormap

    df = load_spec_curve(results)
    cmap = LinearSegmentedColormap.from_list("spec_theme", [t.surface, t.series[0]])
    return _draw_spec(
        df,
        ink=t.ink,
        muted=t.muted,
        line=t.series[0],
        mark=t.series[1],
        cmap=cmap,
        bad=t.surface,
        figsize=(9.5, 7.6),
        title="The number of survivors depends on the choices made",
    )


# ---------------------------------------------------------------- driver

PACK_FIGURES: dict[str, Callable[[Path], Figure]] = {
    "fig1_break_years": draw_fig1,
    "fig2_era_window_means": draw_fig2,
    "fig3_spec_curve": draw_fig3,
    "fig4_borrow_fee": draw_fig4,
    "fig5_breakeven_costs": draw_fig5,
    "fig6_permutations": draw_fig6,
    "fig7_tiny_stocks": draw_fig7,
}


def build_all(results: Path, out_dir: Path, img_dir: Path) -> list[Path]:
    """Write every pack figure and README chart. Returns the paths written."""
    written: list[Path] = []
    for name, fn in PACK_FIGURES.items():
        with plt.rc_context(PACK_RC):
            written += save_pack_figure(fn(results), out_dir / name)
    save_light_dark(partial(draw_break_years_readme, results), img_dir / "break-years.png")
    written += [img_dir / "break-years.png", img_dir / "break-years-dark.png"]
    save_light_dark(partial(draw_spec_curve_readme, results), img_dir / "spec-curve.png")
    written += [img_dir / "spec-curve.png", img_dir / "spec-curve-dark.png"]
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "paper" / "pack" / "figures")
    ap.add_argument("--img", type=Path, default=REPO_ROOT / "docs" / "img")
    args = ap.parse_args()
    for p in build_all(args.results, args.out, args.img):
        print(p)


if __name__ == "__main__":
    main()
