"""F1 look runner, pool membership and the descriptive net report on synthetic months."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from csa.errors import StatsInputError
from csa.stats import newey_west_mean, pooled_mean_bootstrap
from csa.v2.calibration import CalibratedCutoffs, look_rejects
from csa.v2.forward import (
    cutoffs_for_membership,
    net_descriptive,
    noise_series,
    pool_exits,
    pool_series,
    run_look,
    trigger_look,
)

N_BOOT = 999


def cutoffs(max_count: tuple[int, int, int] = (5, 15, 15)) -> CalibratedCutoffs:
    """A small hand-made rule so the tests do not run a calibration."""
    return CalibratedCutoffs(
        looks=(12, 24, 36),
        alphas=(0.01, 0.02, 0.02),
        max_count=max_count,
        n_boot=N_BOOT,
        n_paths=0,
        block_length=3,
        seed=20261225,
        null="block_resample",
        achieved_marginal=(0.0, 0.0, 0.0),
        achieved_any_look=0.0,
    )


def months(n: int, drift: float, rng: np.random.Generator, k: int = 4) -> pd.DataFrame:
    idx = pd.period_range("2026-01", periods=n, freq="M").to_timestamp(how="end").normalize()
    return pd.DataFrame(
        rng.normal(drift, 0.02, (n, k)), index=idx, columns=[f"S{i}" for i in range(k)]
    )


def test_look_matches_a_direct_bootstrap(rng: np.random.Generator) -> None:
    m = months(12, 0.01, rng)
    res = run_look(m, 0, cutoffs())
    direct = pooled_mean_bootstrap(
        m.mean(axis=1).to_numpy(),
        block_length=3,
        n_boot=N_BOOT,
        rng=20261225,
        alternative="greater",
        studentise="hac",
    )
    assert res.p_value == direct.p_value
    assert res.hac_t == direct.t_stat
    assert res.count == round(direct.p_value * (N_BOOT + 1))
    assert res.mean_bps == pytest.approx(direct.mean * 1e4)
    assert res.look == 1
    assert res.n_months == 12
    assert res.first_month == "2026-01"
    assert res.last_month == "2026-12"
    assert res.members == ("S0", "S1", "S2", "S3")


def test_same_seed_at_every_look_gives_same_answer(rng: np.random.Generator) -> None:
    m = months(12, 0.004, rng)
    a = run_look(m, 0, cutoffs())
    b = run_look(m.copy(), 0, cutoffs())
    assert a == b


def test_strong_drift_rejects_and_zero_drift_does_not(rng: np.random.Generator) -> None:
    strong = run_look(months(12, 0.05, rng), 0, cutoffs())
    assert strong.reject
    assert strong.count <= strong.max_count
    weak = run_look(months(12, -0.01, rng), 0, cutoffs())
    assert not weak.reject
    assert weak.count > weak.max_count


def test_decision_uses_the_integer_rule(rng: np.random.Generator) -> None:
    m = months(12, 0.01, rng)
    base = run_look(m, 0, cutoffs())
    tight = run_look(m, 0, cutoffs((base.count - 1, 15, 15)))
    exact = run_look(m, 0, cutoffs((base.count, 15, 15)))
    assert not tight.reject
    assert exact.reject
    assert look_rejects(base.count, 0, cutoffs((base.count, 15, 15)))


def test_sharpe_is_annualised_pool_series(rng: np.random.Generator) -> None:
    m = months(12, 0.01, rng)
    s = m.mean(axis=1)
    res = run_look(m, 0, cutoffs())
    assert res.sharpe_annual == pytest.approx(s.mean() / s.std(ddof=1) * math.sqrt(12))


def test_wrong_month_count_or_nan_or_look_index_raise(rng: np.random.Generator) -> None:
    with pytest.raises(StatsInputError):
        run_look(months(13, 0.0, rng), 0, cutoffs())
    with pytest.raises(StatsInputError):
        run_look(months(12, 0.0, rng), 3, cutoffs())
    m = months(12, 0.0, rng)
    m.iloc[2, 1] = np.nan
    with pytest.raises(StatsInputError):
        run_look(m, 0, cutoffs())
    with pytest.raises(StatsInputError):
        pool_series(months(12, 0.0, rng), ["S0", "nope"])


def test_members_subset_changes_the_pool(rng: np.random.Generator) -> None:
    m = months(24, 0.01, rng)
    res = run_look(m, 1, cutoffs(), members=["S0", "S1"])
    assert res.members == ("S0", "S1")
    assert res.mean_bps == pytest.approx(m[["S0", "S1"]].mean(axis=1).mean() * 1e4)


def extent(rows: list[tuple[str, int, str | None, bool]]) -> pd.DataFrame:
    """Extent table: (signal, n_forward_months, last month or None, present)."""
    return pd.DataFrame(
        {
            "signal": [r[0] for r in rows],
            "n_forward_months": [r[1] for r in rows],
            "last_month": [
                pd.Timestamp(r[2]) + pd.offsets.MonthEnd(0) if r[2] else pd.NaT for r in rows
            ],
            "present": [r[3] for r in rows],
        }
    )


RELEASE_LAST = pd.Period("2027-12", "M")


def test_pool_exits_each_reason_and_order() -> None:
    ext = extent(
        [
            ("OK", 24, "2027-12", True),
            ("CHG", 24, "2027-12", True),
            ("END", 0, None, True),
            ("DISC", 10, "2026-10", True),
            ("GONE", 0, None, False),
        ]
    )
    pool = ["OK", "CHG", "END", "DISC", "GONE"]
    kept, dropped = pool_exits(pool, ext, RELEASE_LAST, changed=["CHG"])
    assert kept == ("OK",)
    assert dropped == {
        "CHG": "definition changed",
        "END": "ended before 2026-01",
        "DISC": "discontinued",
        "GONE": "absent",
    }
    # An absent name that is also flagged changed is reported as absent.
    _, d2 = pool_exits(["GONE"], ext, RELEASE_LAST, changed=["GONE"])
    assert d2 == {"GONE": "absent"}


def test_pool_exits_discontinued_boundary() -> None:
    ext = extent(
        [
            ("TWELVE", 12, "2026-12", True),  # 2027-12 minus 2026-12 is 12 months: stays
            ("THIRTEEN", 11, "2026-11", True),  # 13 months: leaves
        ]
    )
    kept, dropped = pool_exits(["TWELVE", "THIRTEEN"], ext, RELEASE_LAST)
    assert kept == ("TWELVE",)
    assert dropped == {"THIRTEEN": "discontinued"}


def test_pool_exits_do_not_depend_on_look_and_never_return() -> None:
    ext = extent([("A", 12, "2027-12", True), ("B", 5, "2027-12", True)])
    kept, dropped = pool_exits(["A", "B"], ext, RELEASE_LAST)
    assert kept == ("A", "B")  # few months is no reason to leave
    assert dropped == {}
    kept2, _ = pool_exits(kept, ext, RELEASE_LAST, changed=["B"])
    assert kept2 == ("A",)
    kept3, _ = pool_exits(kept2, ext, RELEASE_LAST)
    assert kept3 == ("A",)


def test_pool_exits_member_missing_from_extent_raises() -> None:
    with pytest.raises(StatsInputError):
        pool_exits(["Z"], extent([("A", 12, "2027-12", True)]), RELEASE_LAST)


def test_trigger_look_order() -> None:
    assert trigger_look(11, 0) is None
    assert trigger_look(12, 0) == 1
    assert trigger_look(24, 0) == 2  # look 1 is lost
    assert trigger_look(36, 0) == 3
    assert trigger_look(30, 2) is None  # look 2 already run, 30 months is not enough for 3
    assert trigger_look(36, 2) == 3
    assert trigger_look(36, 3) is None
    assert trigger_look(24, 1) == 2
    assert trigger_look(12, 1) is None
    with pytest.raises(StatsInputError):
        trigger_look(-1, 0)
    with pytest.raises(StatsInputError):
        trigger_look(12, 4)


def noise_panel(rng: np.random.Generator) -> pd.DataFrame:
    idx = pd.period_range("2000-01", periods=200, freq="M").to_timestamp(how="end").normalize()
    panel = pd.DataFrame(rng.normal(0.004, 0.02, (200, 4)), index=idx, columns=list("ABCD"))
    panel.iloc[:80, 3] = np.nan  # D starts late, so it shortens the balanced window
    return panel


def test_noise_series_uses_balanced_months_only(rng: np.random.Generator) -> None:
    panel = noise_panel(rng)
    full = noise_series(panel, list("ABCD"))
    reduced = noise_series(panel, list("ABC"))
    assert len(full) == 120
    assert len(reduced) == 200
    assert reduced[100] == pytest.approx(panel.iloc[100][["A", "B", "C"]].mean())


def test_membership_recalibrates_with_a_fake_calibrator(rng: np.random.Generator) -> None:
    panel = noise_panel(rng)
    seen: list[tuple[int, dict[str, object]]] = []

    def fake(noise: np.ndarray, **kw: object) -> CalibratedCutoffs:
        seen.append((len(noise), kw))
        return cutoffs()

    got = cutoffs_for_membership(panel, list("ABC"), calibrate=fake, n_paths=50, n_boot=99)
    assert got == cutoffs()
    assert seen == [(200, {"n_paths": 50, "n_boot": 99})]
    # The full pool has 120 balanced months, still enough with the default floor of 120.
    cutoffs_for_membership(panel, list("ABCD"), calibrate=fake)
    assert seen[-1][0] == 120
    with pytest.raises(StatsInputError):
        cutoffs_for_membership(panel, list("ABCD"), calibrate=fake, min_months=121)
    with pytest.raises(StatsInputError):
        cutoffs_for_membership(panel, ["A", "Z"], calibrate=fake)
    with pytest.raises(StatsInputError):
        cutoffs_for_membership(panel, [], calibrate=fake)


def test_net_report_matches_hand_calculation(rng: np.random.Generator) -> None:
    n = 48
    idx = pd.period_range("2026-01", periods=n, freq="M").to_timestamp(how="end").normalize()
    gross = pd.Series(rng.normal(0.008, 0.02, n), index=idx)
    turn = pd.Series(np.full(n, 0.5) + rng.uniform(0, 0.1, n), index=idx)
    cost = turn * 0.002
    rep = net_descriptive(gross, cost, turn, signal="X")
    net = (gross - cost).to_numpy()
    nw = newey_west_mean(net, 12, distribution="t")
    half = stats.t.ppf(0.975, n - 1) * nw.se
    assert rep.n_months == n
    assert rep.lags == math.floor(4 * (n / 100) ** (2 / 9))
    assert rep.net_mean_bps == pytest.approx(net.mean() * 1e4)
    assert rep.gross_mean_bps - rep.cost_mean_bps == pytest.approx(rep.net_mean_bps)
    assert rep.ci_low_bps == pytest.approx((net.mean() - half) * 1e4)
    assert rep.ci_high_bps == pytest.approx((net.mean() + half) * 1e4)
    assert rep.break_even_cost_bps == pytest.approx(gross.mean() / turn.mean() * 1e4)


def test_net_report_rejects_nan_and_zero_turnover(rng: np.random.Generator) -> None:
    n = 24
    idx = pd.period_range("2026-01", periods=n, freq="M").to_timestamp(how="end").normalize()
    g = pd.Series(rng.normal(0.01, 0.02, n), index=idx)
    t = pd.Series(np.full(n, 0.4), index=idx)
    bad = g.copy()
    bad.iloc[3] = np.nan
    with pytest.raises(StatsInputError):
        net_descriptive(bad, t * 0.001, t)
    with pytest.raises(StatsInputError):
        net_descriptive(g, t * 0.001, t * 0.0)


def test_blocks_positive_counts_consecutive_blocks() -> None:
    from csa.v2.forward import blocks_positive

    x = np.concatenate([np.full(12, 0.01), np.full(12, -0.01), np.full(12, 0.002)])
    assert blocks_positive(x, 12) == (2, 3)
    assert blocks_positive(np.zeros(12), 12) == (0, 1)  # a zero mean is not positive
    assert blocks_positive(pd.Series(np.full(24, 0.1)), 12) == (2, 2)
    for bad in (np.ones(13), np.array([]), np.array([np.nan] * 12)):
        with pytest.raises(StatsInputError):
            blocks_positive(bad, 12)
    with pytest.raises(StatsInputError):
        blocks_positive(np.ones(12), 0)


def test_mirrored_test_matches_a_direct_bootstrap_on_the_negated_series(
    rng: np.random.Generator,
) -> None:
    m = months(12, 0.02, rng)
    res = run_look(m, 0, cutoffs(), lower_max_counts=(500, 15, 15))
    direct = pooled_mean_bootstrap(
        -pool_series(m).to_numpy(),
        block_length=3,
        n_boot=N_BOOT,
        rng=20261225,
        alternative="greater",
        studentise="hac",
    )
    assert res.mirrored_count == round(direct.p_value * (N_BOOT + 1))
    assert res.mirrored_max_count == 500
    assert res.mirrored_rejects == (res.mirrored_count <= 500)
    # A series with a clearly positive mean never rejects in the mirrored direction.
    strict = run_look(m, 0, cutoffs(), lower_max_counts=(1, 15, 15))
    assert strict.mirrored_rejects is False
    assert 0 <= res.n_blocks_positive <= res.n_blocks == 1
    plain = run_look(m, 0, cutoffs())
    assert plain.mirrored_count is None and plain.mirrored_rejects is None
    with pytest.raises(StatsInputError):
        run_look(m, 0, cutoffs(), lower_max_counts=(1, 2))


def test_load_lower_max_counts(tmp_path: Path) -> None:
    from csa.v2.forward import load_lower_max_counts

    path = tmp_path / "low.csv"
    pd.DataFrame(
        {
            "pool": ["narrow"] * 3 + ["wide"] * 3,
            "look_months": [12, 24, 36] * 2,
            "max_count": [17, 73, 92, 3, 4, 5],
        }
    ).to_csv(path, index=False)
    assert load_lower_max_counts(path, "narrow", (12, 24, 36)) == (17, 73, 92)
    assert load_lower_max_counts(path, "wide", (12, 24, 36)) == (3, 4, 5)
    with pytest.raises(StatsInputError):
        load_lower_max_counts(path, "other", (12, 24, 36))
    with pytest.raises(StatsInputError):
        load_lower_max_counts(path.with_name("none.csv"), "narrow", (12,))
