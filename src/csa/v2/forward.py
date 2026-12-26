"""The F1 look runner, pool membership and the descriptive net report (F2, F3).

One look uses exactly the first 12, 24 or 36 balanced forward months (look index 0, 1, 2).
The pool series is the equal-weighted mean of the pool signals each month. The test is the
registered one: csa.stats.pooled_mean_bootstrap, one-sided ("greater"), stationary block
bootstrap, studentise="hac", re-seeded with the integer 20261225 at every look so a look gives
the same answer wherever and whenever it is run. The decision is an integer rule on
c = 1 + #{bootstrap t >= observed t} = p * (n_boot + 1), compared with the calibrated
max_count of that look (csa.v2.calibration.look_rejects).

Pool membership: the exits of section 4.4 step 3 (``pool_exits``) depend only on the release,
never on the look length. ``trigger_look`` says which look a release triggers. The
cutoffs of the reduced pool must be recalibrated on its v1 noise months BEFORE the look's data
are opened, with ``cutoffs_for_membership``. The lead commits them first.

The net report (ShortInterest, VolumeTrend) is descriptive only: no test decision is made.
Units: returns are decimals per month, reported means are in basis points per month.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from csa.errors import StatsInputError
from csa.stats import newey_west_mean, pooled_mean_bootstrap
from csa.v2.calibration import CalibratedCutoffs, calibrate_robust_cutoffs, look_rejects
from csa.v2.forward_data import LOOK_MONTHS

logger = logging.getLogger(__name__)

BOOT_SEED = 20261225
PERIODS = 12
BPS = 1e4
MIN_NOISE_MONTHS = 120
INTEGRAL_TOL = 1e-9
CI_LEVEL = 0.95
DISCONTINUED_GAP_MONTHS = 12

Calibrator = Callable[..., CalibratedCutoffs]


@dataclass(frozen=True)
class LookResult:
    """Outcome of one F1 look.

    look is 1, 2 or 3 (look_index + 1). n_months is the number of balanced months used. mean_bps
    is the pool's mean per month in basis points. hac_t is the observed Newey-West t. p_value is
    (1 + count) / (n_boot + 1). count is the integer 1 + #{t_boot >= t_obs} (= p * (n_boot + 1)).
    max_count is the calibrated cutoff, reject is count <= max_count. sharpe_annual is
    mean / sd * sqrt(12) of the pool series. members are the pool signals used.
    """

    look: int
    look_index: int
    n_months: int
    first_month: str
    last_month: str
    mean_bps: float
    hac_t: float
    p_value: float
    count: int
    max_count: int
    reject: bool
    members: tuple[str, ...]
    sharpe_annual: float
    n_boot: int
    block_length: int
    seed: int
    n_blocks_positive: int
    n_blocks: int
    mirrored_count: int | None = None
    mirrored_max_count: int | None = None
    mirrored_rejects: bool | None = None


def blocks_positive(
    series: Sequence[float] | np.ndarray | pd.Series, n: int = 12
) -> tuple[int, int]:
    """Consecutive blocks of n months with a positive mean, and the number of blocks.

    Input: a monthly series (decimals) in date order, whose length is a multiple of n. The
    series is cut in order into blocks of n months. Output: (blocks with mean above zero, block
    count). A block whose mean is exactly zero is not positive. This is the count that
    PREREGISTRATION_v2.md section 7 uses. Raises StatsInputError if n < 1, the series is empty,
    has a non-finite value, or its length is not a multiple of n.
    """
    x = np.asarray(series, dtype=float)
    if n < 1:
        raise StatsInputError(f"block size must be at least 1, got {n}")
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise StatsInputError("the series must be a non-empty, finite 1-D sequence")
    if x.size % n:
        raise StatsInputError(f"series length {x.size} is not a multiple of the block size {n}")
    means = x.reshape(-1, n).mean(axis=1)
    return int((means > 0.0).sum()), int(means.size)


def pool_series(months: pd.DataFrame, members: Sequence[str] | None = None) -> pd.Series:
    """Equal-weighted pool return per month (decimals) from a months-by-signals frame.

    ``members`` picks and orders columns (default all). Raises StatsInputError on NaN, an empty
    pool or a member that is not a column: the forward months must already be balanced.
    """
    names = list(months.columns) if members is None else list(members)
    if not names:
        raise StatsInputError("the pool has no members")
    missing = [m for m in names if m not in months.columns]
    if missing:
        raise StatsInputError(f"pool members not in the forward months: {missing}")
    panel = months[names]
    if panel.isna().any().any():
        raise StatsInputError("forward months are not balanced: a pool member has a NaN")
    return panel.mean(axis=1)


def _integral_count(p: float, n_boot: int) -> int:
    raw = p * (n_boot + 1)
    count = round(raw)
    if abs(raw - count) > INTEGRAL_TOL:
        raise StatsInputError(f"p * (n_boot + 1) = {raw!r} is not an integer; bootstrap changed?")
    return count


def run_look(
    months: pd.DataFrame,
    look_index: int,
    cutoffs: CalibratedCutoffs,
    *,
    members: Sequence[str] | None = None,
    lower_max_counts: Sequence[int] | None = None,
) -> LookResult:
    """Run one F1 look on the balanced forward months of a pool.

    Inputs: months, a frame of exactly cutoffs.looks[look_index] balanced months by signals
    (decimals, month-end index, from load_forward_months); look_index 0, 1 or 2; the calibrated
    cutoffs of THIS pool; members, the pool signals (default all columns). The bootstrap uses the
    cutoffs' n_boot and block_length, alternative "greater", studentise "hac" and seed 20261225.
    lower_max_counts: the mirrored test's max count at each look (section 7), for this pool. If
    given, the same procedure is run on the NEGATED pool series and the result is stored in the
    mirrored_* fields, with reject iff its count <= lower_max_counts[look_index]. No strong or
    directional label is computed here.
    Output: a LookResult. Raises StatsInputError if the month count does not equal the look's.
    """
    if not 0 <= look_index < len(cutoffs.looks):
        raise StatsInputError(f"look_index {look_index} is outside 0..{len(cutoffs.looks) - 1}")
    expected = cutoffs.looks[look_index]
    if len(months) != expected:
        raise StatsInputError(
            f"look {look_index + 1} needs exactly {expected} balanced months, got {len(months)}"
        )
    names = tuple(months.columns) if members is None else tuple(members)
    series = pool_series(months, names)
    boot = pooled_mean_bootstrap(
        series.to_numpy(),
        block_length=cutoffs.block_length,
        n_boot=cutoffs.n_boot,
        rng=BOOT_SEED,
        alternative="greater",
        studentise="hac",
    )
    count = _integral_count(boot.p_value, cutoffs.n_boot)
    sd = float(series.std(ddof=1))
    sharpe = float(series.mean()) / sd * math.sqrt(PERIODS)
    idx = pd.DatetimeIndex(series.index).to_period("M")
    pos, n_blocks = blocks_positive(series, PERIODS)
    mirror = _mirrored(series, cutoffs, look_index, lower_max_counts)
    return LookResult(
        look=look_index + 1,
        look_index=look_index,
        n_months=int(series.size),
        first_month=str(idx[0]),
        last_month=str(idx[-1]),
        mean_bps=boot.mean * BPS,
        hac_t=boot.t_stat,
        p_value=boot.p_value,
        count=count,
        max_count=cutoffs.max_count[look_index],
        reject=look_rejects(count, look_index, cutoffs),
        members=names,
        sharpe_annual=sharpe,
        n_boot=cutoffs.n_boot,
        block_length=cutoffs.block_length,
        seed=BOOT_SEED,
        n_blocks_positive=pos,
        n_blocks=n_blocks,
        mirrored_count=mirror[0],
        mirrored_max_count=mirror[1],
        mirrored_rejects=mirror[2],
    )


def _mirrored(
    series: pd.Series,
    cutoffs: CalibratedCutoffs,
    look_index: int,
    lower_max_counts: Sequence[int] | None,
) -> tuple[int | None, int | None, bool | None]:
    """Section 4.2 on the negated series: (count, max count, rejects), or Nones if not asked."""
    if lower_max_counts is None:
        return None, None, None
    if len(lower_max_counts) != len(cutoffs.looks):
        raise StatsInputError(
            f"need {len(cutoffs.looks)} lower max counts, got {len(lower_max_counts)}"
        )
    boot = pooled_mean_bootstrap(
        -series.to_numpy(),
        block_length=cutoffs.block_length,
        n_boot=cutoffs.n_boot,
        rng=BOOT_SEED,
        alternative="greater",
        studentise="hac",
    )
    count = _integral_count(boot.p_value, cutoffs.n_boot)
    limit = int(lower_max_counts[look_index])
    return count, limit, count <= limit


def load_lower_max_counts(path: Path, pool: str, looks: Sequence[int]) -> tuple[int, ...]:
    """Mirrored max counts of one pool from a CSV like results/power_v2_cutoffs_lower.csv.

    Needs columns pool, look_months and max_count. Output: max_count at each of ``looks`` for
    the rows whose pool equals ``pool`` ("narrow" or "wide"). Raises StatsInputError if the file
    cannot be read, or a look is missing or listed twice.
    """
    try:
        table = pd.read_csv(path)
        sub = table.loc[table["pool"] == pool]
        out = []
        for m in looks:
            rows = sub.loc[sub["look_months"] == m, "max_count"]
            if len(rows) != 1:
                raise StatsInputError(f"{path}: {len(rows)} rows for pool {pool} look {m}")
            out.append(int(rows.iloc[0]))
    except (OSError, ValueError, KeyError) as exc:
        raise StatsInputError(f"cannot read lower cutoffs file {path}: {exc}") from exc
    return tuple(out)


def _months_between(later: pd.Period, earlier: pd.Period) -> int:
    return int((later.year - earlier.year) * 12 + later.month - earlier.month)


def pool_exits(
    previous: Sequence[str],
    extent: pd.DataFrame,
    release_last_month: pd.Period,
    changed: Collection[str] = (),
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Apply the pool exits of PREREGISTRATION_v2.md section 4.4 step 3. Dates only.

    Inputs: the members so far, the frame from csa.v2.forward_data.read_forward_extent (columns
    signal, n_forward_months, last_month, present), the last month of the release as a monthly
    Period, and the names the revision check marked "definition changed".
    A signal leaves for good, with one reason (first match in this order), if:
      "absent": the release does not list it (renamed or dropped);
      "definition changed": it is in ``changed``;
      "ended before 2026-01": n_forward_months is 0 (last_month is NaT);
      "discontinued": release_last_month minus the month of last_month is more than 12 months,
      counted as year * 12 + month on monthly periods, so a gap of exactly 12 stays.
    The rule does not depend on the look length. Output: (kept, dropped) where kept keeps the
    original order and dropped maps name to reason. A signal that left is never offered again
    because the caller passes ``kept`` as the next ``previous``.
    Raises StatsInputError if a member is missing from ``extent``.
    """
    rows = {
        str(sig): (int(n), last, bool(present))
        for sig, n, last, present in zip(
            extent["signal"],
            extent["n_forward_months"],
            extent["last_month"],
            extent["present"],
            strict=True,
        )
    }
    unknown = [s for s in previous if s not in rows]
    if unknown:
        raise StatsInputError(f"members missing from the extent table: {unknown}")
    changed_set = set(changed)
    kept: list[str] = []
    dropped: dict[str, str] = {}
    for name in previous:
        n_forward, last_month, present = rows[name]
        if not present:
            dropped[name] = "absent"
        elif name in changed_set:
            dropped[name] = "definition changed"
        elif n_forward == 0 or pd.isna(last_month):
            dropped[name] = "ended before 2026-01"
        elif _months_between(release_last_month, pd.Period(last_month, freq="M")) > (
            DISCONTINUED_GAP_MONTHS
        ):
            dropped[name] = "discontinued"
        else:
            kept.append(name)
    return tuple(kept), dropped


def trigger_look(balanced_months: int, looks_run: int) -> int | None:
    """The look a release triggers under PREREGISTRATION_v2.md section 4.3, or None.

    Inputs: balanced forward months of the narrow pool's remaining members (a month is balanced
    when every remaining member has a row, from 2026-01), and the highest look number already
    run (0 if none). Output: the highest look number n in 1, 2, 3 with n > looks_run and
    LOOK_MONTHS[n - 1] <= balanced_months, else None. Looks below the one that runs are lost.
    Raises StatsInputError for a negative count or looks_run outside 0..3.
    """
    if balanced_months < 0:
        raise StatsInputError(f"balanced_months must be >= 0, got {balanced_months}")
    if looks_run not in range(len(LOOK_MONTHS) + 1):
        raise StatsInputError(f"looks_run must be 0, 1, 2 or 3, got {looks_run}")
    for look in range(len(LOOK_MONTHS), looks_run, -1):
        if balanced_months >= LOOK_MONTHS[look - 1]:
            return look
    return None


def noise_series(noise_panel: pd.DataFrame, members: Sequence[str]) -> np.ndarray:
    """Equal-weighted pool series over the balanced v1 months of ``members``.

    noise_panel: months by signals of v1 post-publication returns (decimals), NaN where a
    signal has no return. Only months where every member has a return are used.
    """
    names = list(members)
    if not names:
        raise StatsInputError("the pool has no members")
    missing = [m for m in names if m not in noise_panel.columns]
    if missing:
        raise StatsInputError(f"members not in the noise panel: {missing}")
    sub = noise_panel[names].dropna(how="any")
    return np.asarray(sub.mean(axis=1).to_numpy(), dtype=float)


def cutoffs_for_membership(
    noise_panel: pd.DataFrame,
    members: Sequence[str],
    *,
    calibrate: Calibrator = calibrate_robust_cutoffs,
    min_months: int = MIN_NOISE_MONTHS,
    **settings: Any,
) -> CalibratedCutoffs:
    """Calibrated cutoffs for a (possibly reduced) pool, from its v1 balanced noise months.

    Inputs: the v1 post-publication panel (months by signals, decimals, NaN if missing), the
    members, a calibrate function and its settings as keyword arguments (looks, alphas,
    n_paths, n_boot, block_length, seed). The default is the registered rule,
    csa.v2.calibration.calibrate_robust_cutoffs: the strictest count across the block-resample,
    normal AR(1) and t(4) AR(1) nulls. Its defaults are the registered settings.
    Output: CalibratedCutoffs.
    Raises StatsInputError if fewer than ``min_months`` balanced months remain, because a noise
    series that short cannot support the calibration. Call this before the look's data are
    opened and commit the result.
    """
    series = noise_series(noise_panel, members)
    if series.size < min_months:
        raise StatsInputError(
            f"only {series.size} balanced noise months for {len(list(members))} members, "
            f"need at least {min_months}"
        )
    return calibrate(series, **settings)


@dataclass(frozen=True)
class NetReport:
    """Descriptive net-of-cost summary for one signal. No test decision is made.

    All means are basis points per month. net = gross - cost month by month. ci_low and ci_high
    are a 95% interval for the net mean from a Newey-West standard error and a Student t with
    n - 1 df. break_even_cost_bps is the gross mean divided by the mean two-sided turnover, in
    basis points per unit traded (the cost per unit traded at which the net mean is zero).
    """

    signal: str
    n_months: int
    gross_mean_bps: float
    cost_mean_bps: float
    net_mean_bps: float
    lags: int
    se_bps: float
    ci_low_bps: float
    ci_high_bps: float
    mean_turnover: float
    break_even_cost_bps: float


def net_descriptive(
    gross: pd.Series, cost: pd.Series, turnover: pd.Series, *, signal: str = ""
) -> NetReport:
    """Net mean, Newey-West 95% interval and break-even cost for one signal.

    Inputs: monthly gross long-short return, monthly cost and two-sided turnover, all decimals,
    indexed by month; only months present in all three are used. The lag rule is
    floor(4 (T/100)^(2/9)) with a Bartlett kernel. Raises StatsInputError if fewer than 8 shared
    months, a NaN, or zero mean turnover.
    """
    frame = pd.concat({"g": gross, "c": cost, "t": turnover}, axis=1, join="inner")
    if frame.isna().any().any():
        raise StatsInputError(f"{signal or 'series'}: NaN in gross, cost or turnover")
    net = (frame["g"] - frame["c"]).to_numpy()
    nw = newey_west_mean(net, PERIODS, distribution="t")
    mean_turn = float(frame["t"].mean())
    if mean_turn <= 0.0:
        raise StatsInputError(f"{signal or 'series'}: mean turnover is not positive")
    half = float(sps.t.ppf(0.5 + CI_LEVEL / 2.0, nw.n - 1)) * nw.se
    gross_mean = float(frame["g"].mean())
    return NetReport(
        signal=signal,
        n_months=nw.n,
        gross_mean_bps=gross_mean * BPS,
        cost_mean_bps=float(frame["c"].mean()) * BPS,
        net_mean_bps=nw.mean * BPS,
        lags=nw.lags,
        se_bps=nw.se * BPS,
        ci_low_bps=(nw.mean - half) * BPS,
        ci_high_bps=(nw.mean + half) * BPS,
        mean_turnover=mean_turn,
        break_even_cost_bps=gross_mean / mean_turn * BPS,
    )


def save_cutoffs(path: Path, cutoffs: CalibratedCutoffs, members: Sequence[str]) -> None:
    """Write calibrated cutoffs and the pool they belong to as JSON, to be committed first."""
    body = {"members": list(members), "cutoffs": dataclasses.asdict(cutoffs)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_cutoffs(path: Path) -> tuple[CalibratedCutoffs, tuple[str, ...]]:
    """Read cutoffs and pool members written by save_cutoffs. Raises StatsInputError."""
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        raw = body["cutoffs"]
        members = tuple(str(m) for m in body["members"])
        cut = CalibratedCutoffs(
            looks=tuple(int(v) for v in raw["looks"]),
            alphas=tuple(float(v) for v in raw["alphas"]),
            max_count=tuple(int(v) for v in raw["max_count"]),
            n_boot=int(raw["n_boot"]),
            n_paths=int(raw["n_paths"]),
            block_length=int(raw["block_length"]),
            seed=int(raw["seed"]),
            null=str(raw["null"]),
            achieved_marginal=tuple(float(v) for v in raw["achieved_marginal"]),
            achieved_any_look=float(raw["achieved_any_look"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StatsInputError(f"cannot read cutoffs file {path}: {exc}") from exc
    return cut, members
