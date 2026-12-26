"""Block bootstrap of whole time blocks, and a Romano-Wolf max-t test for many anomalies.

The resampling indices are drawn once per replication and applied to every column (anomaly) at
the same time, so the cross-anomaly correlation and the short-range time dependence inside
blocks are preserved in each resampled panel. Resampling is circular, so every date can start
a block and the sample wraps around at the end.

Block length rule (default): ceil(T ** (1/3)), a common rule of thumb for the mean (9 for
T = 600). For the stationary bootstrap (Politis and Romano 1994) this is the mean block length
and actual lengths are geometric; for the moving bootstrap it is the fixed block length.

Romano-Wolf (2005) stepdown: the family is the means of the K series, tested against zero.
Each statistic is a score of t_k = mean_k / se_k: t_k for alternative "greater" (mean > 0),
-t_k for "less", |t_k| for "two-sided" (signed max-t, no abs, for the one-sided versions). The
bootstrap distribution is built on series re-centred to mean zero (the null), and the critical
values come from the max of the replicated scores over the hypotheses still standing at each
step.

Studentisation (se_k), the same rule for the data and for every replication:
  * "iid" (default): se_k = sd_k / sqrt(T). Cheap. The block resampling carries the dependence,
    so the max-t distribution is still a consistent approximation, but the statistic is not
    asymptotically pivotal when the series are autocorrelated.
  * "hac": se_k is the Newey-West standard error with hac_lags lags (default rule if None).
    Slower (one HAC pass per replication) but pivotal under serial dependence, which is what
    the bootstrap theory wants. Use it when the returns are autocorrelated.
Bootstrap p-values use the (1 + count) / (B + 1) convention, so they are never exactly zero.

Unbalanced panels (NaN = not observed, for example before an anomaly's first month or after its
last): each anomaly's mean and standard error use only its own observed months. The bootstrap
resamples calendar months (one index row, shared by every anomaly, so cross-anomaly dependence
and the common shocks are kept), re-centres each anomaly on its own observed mean (the null),
and computes each resampled statistic from the anomaly's observed months inside the resampled
calendar. The HAC autocovariance at lag l sums products only over month pairs (t, t - l) in
the resampled calendar where both months are observed, divided by the anomaly's own count of
observed months n_k (for a series with no gaps this is the ordinary Newey-West estimate on its
own sample). Each anomaly keeps one lag count for the data and for every replication: hac_lags
if given, else floor(4 (n_k / 100) ^ (2 / 9)) from its own n_k, capped at n_k - 1. A replication
in which an anomaly has too few observed months (fewer than lags + 2) or zero variance gets
score -inf for that anomaly, so it can never count as extreme; the data itself must be
estimable or an error is raised. A panel without NaN gives exactly the results of the
complete-panel code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from csa.errors import StatsInputError
from csa.stats._checks import (
    Alternative,
    FloatArray,
    as_vector,
    check_positive_int,
    check_test_options,
    check_unit_interval,
    make_rng,
)
from csa.stats.newey_west import default_lags, newey_west_matrix

BlockMethod = Literal["stationary", "moving"]
Studentisation = Literal["iid", "hac"]
MIN_OBS = 20
MIN_OBS_POOLED = 12  # one year, the first look of the v2 forward test


def default_block_length(n: int) -> int:
    """Default block length ceil(n ** (1/3)), at least 1."""
    check_positive_int(n, "n")
    return max(1, math.ceil(n ** (1.0 / 3.0)))


def block_bootstrap_indices(
    n: int,
    n_boot: int,
    block_length: int | None = None,
    rng: np.random.Generator | int = 0,
    method: BlockMethod = "stationary",
) -> NDArray[np.int64]:
    """Row indices of shape (n_boot, n) for a circular block bootstrap of n time points.

    method "stationary": a new random block starts at each step with probability 1 / block_length
    (geometric block lengths). method "moving": fixed blocks of block_length consecutive dates,
    each starting at a random date. Use the same index row for every column to keep dependence.
    """
    n = check_positive_int(n, "n", 2)
    n_boot = check_positive_int(n_boot, "n_boot")
    length = default_block_length(n) if block_length is None else block_length
    length = check_positive_int(length, "block_length")
    if length > n:
        raise StatsInputError(f"block_length {length} exceeds the sample size {n}")
    if method not in ("stationary", "moving"):
        raise StatsInputError(f"unknown method {method!r}, use 'stationary' or 'moving'")
    gen = make_rng(rng)
    steps = np.arange(n)
    starts = gen.integers(0, n, size=(n_boot, n))
    if method == "stationary":
        restart = gen.random((n_boot, n)) < 1.0 / length
    else:
        restart = np.broadcast_to(steps % length == 0, (n_boot, n)).copy()
    restart[:, 0] = True
    last_restart = np.maximum.accumulate(np.where(restart, steps, 0), axis=1)
    anchor = np.take_along_axis(starts, last_restart, axis=1)
    out: NDArray[np.int64] = ((anchor + steps - last_restart) % n).astype(np.int64)
    return out


def _score(t: FloatArray, alternative: str) -> FloatArray:
    """Test score for which large values mean evidence against the null."""
    if alternative == "greater":
        return t
    if alternative == "less":
        return -t
    return np.abs(t)


@dataclass(frozen=True)
class RomanoWolfResult:
    """Romano-Wolf output, one entry per column of the input, in input order.

    means are per period (decimals). t_stats are signed. pvalues_adjusted are familywise
    adjusted p-values for the stated alternative; reject is True where pvalues_adjusted <= alpha.
    alternative, studentisation and hac_lags record how the test was run (hac_lags is None for
    iid studentisation; with HAC it is the largest per-anomaly lag count). n is the number of
    calendar months in the panel, n_obs the observed months of each anomaly, and
    hac_lags_by_anomaly the lag count each anomaly used (None for iid).
    """

    means: FloatArray
    t_stats: FloatArray
    pvalues_unadjusted: FloatArray
    pvalues_adjusted: FloatArray
    reject: NDArray[np.bool_]
    alpha: float
    n_boot: int
    block_length: int
    method: str
    n: int
    alternative: str
    studentisation: str
    hac_lags: int | None
    n_obs: NDArray[np.int64]
    hac_lags_by_anomaly: NDArray[np.int64] | None


def _as_panel(returns: ArrayLike) -> FloatArray:
    """(T, K) float panel; NaN marks months an anomaly is not observed. Rejects +-inf."""
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 2:
        raise StatsInputError(f"returns must be two-dimensional (T x K), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise StatsInputError(f"returns is empty, shape {arr.shape}")
    if np.any(np.isinf(arr)):
        raise StatsInputError("returns contains infinite values")
    if arr.shape[0] < MIN_OBS:
        raise StatsInputError(f"returns has {arr.shape[0]} rows, need at least {MIN_OBS}")
    n_obs = np.isfinite(arr).sum(axis=0)
    if np.any(n_obs < MIN_OBS):
        bad = np.flatnonzero(n_obs < MIN_OBS)[:5].tolist()
        raise StatsInputError(
            f"every column needs at least {MIN_OBS} non-missing months, columns {bad} have fewer"
        )
    return arr


def _column_lags(n_obs: NDArray[np.int64], hac_lags: int | None) -> NDArray[np.int64]:
    """Newey-West lags per anomaly: hac_lags or the default rule from its own n_k, capped."""
    if hac_lags is not None:
        if isinstance(hac_lags, bool) or not isinstance(hac_lags, int | np.integer) or hac_lags < 0:
            raise StatsInputError(f"hac_lags must be an integer >= 0, got {hac_lags!r}")
        base = np.full(n_obs.shape, hac_lags, dtype=np.int64)
    else:
        base = np.array([default_lags(int(n)) for n in n_obs], dtype=np.int64)
    out: NDArray[np.int64] = np.minimum(base, n_obs - 1)
    return out


def _masked_t_stats(
    values: FloatArray,
    mask: FloatArray,
    lags: NDArray[np.int64],
    studentisation: str,
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Signed t-stats of the column means over observed entries, and whether each is estimable.

    values are zero where mask is 0 (mask is 1.0 where observed). The lag weights are per
    column, so each anomaly keeps its own Bartlett window. Not estimable: fewer than lags + 2
    observed months or a zero variance estimate (t is NaN there).
    """
    n = mask.sum(axis=0)
    safe_n = np.maximum(n, 1.0)
    d = (values - values.sum(axis=0) / safe_n) * mask
    # A constant series leaves rounding noise in d, so compare against the scale of the data.
    floor = (1e-12 * np.abs(values).max(axis=0)) ** 2
    if studentisation == "hac":
        lrv = (d * d).sum(axis=0) / safe_n
        for lag in range(1, int(lags.max()) + 1):
            weight = np.where(lags >= lag, 1.0 - lag / (lags + 1.0), 0.0)
            lrv += 2.0 * weight * (d[lag:] * d[:-lag]).sum(axis=0) / safe_n
        var_mean = lrv / safe_n
        ok = (n >= lags + 2) & (lrv > floor)
    else:
        var_mean = (d * d).sum(axis=0) / (np.maximum(n - 1.0, 1.0) * safe_n)
        ok = (n >= 3.0) & (var_mean > floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ok, (values.sum(axis=0) / safe_n) / np.sqrt(var_mean), np.nan)
    return t, ok


def _bootstrap_scores(
    centred: FloatArray,
    mask: FloatArray,
    idx: NDArray[np.int64],
    alternative: str,
    studentisation: str,
    lags: NDArray[np.int64],
) -> FloatArray:
    """Replicated scores, shape (B, K). Non-estimable (replication, anomaly) cells get -inf."""
    out = np.empty((idx.shape[0], centred.shape[1]))
    for b in range(idx.shape[0]):
        t, ok = _masked_t_stats(centred[idx[b]], mask[idx[b]], lags, studentisation)
        out[b] = np.where(ok, _score(np.where(ok, t, 0.0), alternative), -np.inf)
    return out


def romano_wolf(
    returns: ArrayLike,
    alpha: float = 0.05,
    n_boot: int = 1000,
    block_length: int | None = None,
    rng: np.random.Generator | int = 0,
    block_method: BlockMethod = "stationary",
    stepdown: bool = True,
    alternative: Alternative = "two-sided",
    studentisation: Studentisation = "iid",
    hac_lags: int | None = None,
) -> RomanoWolfResult:
    """Max-t multiple-testing bootstrap for the means of K return series (H0: every mean is zero).

    Inputs: returns, a (T, K) array of periodic returns (decimals, at least 20 rows; NaN allowed
    for months an anomaly is not observed, at least 20 observed months per column, see the module
    docstring for how unbalanced panels are handled);
    alpha, the familywise level in (0, 1); n_boot replications; block_length (None for
    ceil(T^(1/3))); rng a Generator or integer seed; stepdown False gives the single-step
    max-t test (White's reality check style); alternative "two-sided" (default, kept for
    backwards compatibility), "greater" (mean > 0, signed max-t) or "less"; studentisation
    "iid" or "hac" with hac_lags Newey-West lags (see module docstring). Output:
    RomanoWolfResult. Controls the familywise error rate, which is stricter than FDR control.
    """
    x = _as_panel(returns)
    level = check_unit_interval(alpha, "alpha")
    check_test_options(alternative, "normal")
    if studentisation not in ("iid", "hac"):
        raise StatsInputError(f"studentisation must be 'iid' or 'hac', got {studentisation!r}")
    n, k = x.shape
    length = default_block_length(n) if block_length is None else block_length
    idx = block_bootstrap_indices(n, n_boot, length, rng, block_method)
    mask = np.isfinite(x).astype(np.float64)
    n_obs = mask.sum(axis=0).astype(np.int64)
    lags = _column_lags(n_obs, hac_lags)
    values = np.where(mask > 0.0, x, 0.0)
    t_stats, estimable = _masked_t_stats(values, mask, lags, studentisation)
    if not np.all(estimable):
        raise StatsInputError(
            "a series has zero variance or too few observations, the t-statistic is undefined"
        )
    means = values.sum(axis=0) / n_obs
    score = _score(t_stats, alternative)
    centred = (values - means) * mask
    boot = _bootstrap_scores(centred, mask, idx, alternative, studentisation, lags)
    unadjusted = (1.0 + (boot >= score).sum(axis=0)) / (n_boot + 1.0)
    order = np.argsort(-score, kind="stable")
    # Max over the hypotheses ranked j..K in every replication, for each rank j.
    tail_max = np.maximum.accumulate(boot[:, order][:, ::-1], axis=1)[:, ::-1]
    if not stepdown:
        tail_max = np.repeat(tail_max[:, :1], k, axis=1)
    ranked = (1.0 + (tail_max >= score[order]).sum(axis=0)) / (n_boot + 1.0)
    ranked = np.minimum(np.maximum.accumulate(ranked), 1.0)
    adjusted = np.empty(k)
    adjusted[order] = ranked
    used_lags = int(lags.max()) if studentisation == "hac" else None
    return RomanoWolfResult(
        means=means,
        t_stats=t_stats,
        pvalues_unadjusted=unadjusted,
        pvalues_adjusted=adjusted,
        reject=adjusted <= level,
        alpha=level,
        n_boot=n_boot,
        block_length=length,
        method="romano_wolf" if stepdown else "single_step_max_t",
        n=n,
        alternative=alternative,
        studentisation=studentisation,
        hac_lags=used_lags,
        n_obs=n_obs,
        hac_lags_by_anomaly=lags if studentisation == "hac" else None,
    )


@dataclass(frozen=True)
class PooledMeanBootstrap:
    """Block-bootstrap test of one mean. mean and the CI are per period (decimals).

    t_stat is mean / se, with se the iid standard error sd / sqrt(n) or the Newey-West one,
    as recorded in studentisation. p_value is for the stated alternative. The CI is a
    percentile interval from the resampled means at level ci_level. hac_lags is the Bartlett
    lag count when studentisation is "hac", else None.
    """

    mean: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    ci_level: float
    alternative: str
    n: int
    n_boot: int
    block_length: int
    method: str
    studentisation: str = "iid"
    hac_lags: int | None = None


def _hac_t_rows(rows: FloatArray) -> FloatArray:
    """t-statistics of the mean of each row of a (B, n) array, Newey-West standard error.

    Uses the rule floor(4 (n / 100) ^ (2 / 9)) capped at n - 1 (2 lags at 12 and 24 months, 3 at
    36), the same code as csa.stats.newey_west_matrix. The deviations are taken from each row's
    own mean, so a re-centred series gives a t-statistic that does not depend on its location.
    """
    means, ses, _ = newey_west_matrix(rows.T)
    out: FloatArray = means / ses
    return out


def pooled_mean_bootstrap(
    returns_1d: ArrayLike,
    block_length: int | None = None,
    n_boot: int = 2000,
    rng: np.random.Generator | int = 0,
    alternative: Alternative = "greater",
    ci_level: float = 0.95,
    block_method: BlockMethod = "stationary",
    studentise: Studentisation = "iid",
) -> PooledMeanBootstrap:
    """Block-bootstrap test of H0: mean = 0 for a single return series (for a pooled portfolio).

    Inputs: returns_1d, periodic returns (decimals, at least 12, no NaNs; 12 allows a first look
    at one year, while the multi-series romano_wolf still needs 20); block_length (None for
    ceil(n^(1/3))); n_boot replications; rng a Generator or integer seed; alternative "greater"
    (default, mean > 0), "less" or "two-sided"; ci_level in (0, 1) for the percentile CI.
    The null distribution comes from the series re-centred to mean zero, studentised by the
    standard error in the data and in each replication: studentise "iid" (default, sd / sqrt(n))
    or "hac" (Newey-West, Bartlett kernel, default lag rule, see _hac_t_rows). p = (1 + count) /
    (B + 1).
    """
    if studentise not in ("iid", "hac"):
        raise StatsInputError(f"studentise must be 'iid' or 'hac', got {studentise!r}")
    x = as_vector(returns_1d, "returns_1d", MIN_OBS_POOLED)
    level = check_unit_interval(ci_level, "ci_level")
    check_test_options(alternative, "normal")
    n = x.size
    length = default_block_length(n) if block_length is None else block_length
    idx = block_bootstrap_indices(n, n_boot, length, rng, block_method)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    if sd <= 0.0:
        raise StatsInputError("returns have zero variance, the t-statistic is undefined")
    centred = (x - mean)[idx]
    if studentise == "hac":
        t_obs = float(_hac_t_rows(x[None, :])[0])
        t_boot = _hac_t_rows(centred)
        lags: int | None = min(default_lags(n), n - 1)
    else:
        t_obs = mean / (sd / math.sqrt(n))
        sd_b = centred.std(axis=1, ddof=1)
        if np.any(sd_b <= 0.0):
            raise StatsInputError("a bootstrap replication had zero variance")
        t_boot = centred.mean(axis=1) / (sd_b / math.sqrt(n))
        lags = None
    score_obs = _score(np.array(t_obs), alternative)
    count = int((_score(t_boot, alternative) >= score_obs).sum())
    means_boot = x[idx].mean(axis=1)
    low, high = np.quantile(means_boot, [(1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0])
    return PooledMeanBootstrap(
        mean=mean,
        t_stat=t_obs,
        p_value=(1.0 + count) / (n_boot + 1.0),
        ci_low=float(low),
        ci_high=float(high),
        ci_level=level,
        alternative=alternative,
        n=n,
        n_boot=n_boot,
        block_length=length,
        method=block_method,
        studentisation=studentise,
        hac_lags=lags,
    )
