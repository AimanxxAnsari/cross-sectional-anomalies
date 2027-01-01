"""Synthetic known-answer tests for csa.revision.stacks2 (post-registration)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.revision import stacks2 as s2
from csa.revision.contrast import ContrastFit

B_END, B_PUB = -0.002, -0.001


def _panel(
    end_effect: float = B_END,
    pub_effect: float = B_PUB,
    *,
    noise: float = 0.0,
    seed: int = 1,
    ramp: bool = False,
    n_units: int = 40,
) -> pd.DataFrame:
    """Predictors with unit and month effects plus step effects at sample end and publication."""
    rng = np.random.default_rng(seed)
    month_effect = rng.normal(0, 0.01, 12 * 60)
    frames = []
    for i in range(n_units):
        end = 1990 + i % 6
        pub = end + 2 + (i // 6) % 5
        start = end - 10 - i % 3
        mo = np.arange((start - 1970) * 12, (2012 - 1970) * 12)
        year = 1970 + mo // 12
        since_end = mo - int(s2.dec_ordinal(end))
        fall = (since_end > 0) * end_effect
        if ramp:
            fall = end_effect * np.clip(since_end / 96, 0, 1) * (1 + i % 6)
        ret = (
            0.001 * i
            + month_effect[mo - (1970 - 1970) * 12]
            + fall
            + (year > pub) * pub_effect
            + rng.normal(0, noise, mo.size)
        )
        frames.append(
            pd.DataFrame(
                {"anomaly": f"s{i:02d}", "mo": mo, "ret": ret, "start": start, "end": end}
            ).assign(pub=pub)
        )
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("months", [24, 36])
@pytest.mark.parametrize(("end_effect", "pub_effect"), [(B_END, B_PUB), (B_END, 0.0), (0.0, B_PUB)])
def test_each_stack_recovers_its_own_effect_and_no_other(
    months: int, end_effect: float, pub_effect: float
) -> None:
    panel = _panel(end_effect, pub_effect)
    for kind, want in (("sample_end", end_effect), ("publication", pub_effect)):
        stack = s2.build_stack(panel, kind, months)  # type: ignore[arg-type]
        for clustering in s2.CLUSTERINGS:
            effect, _, _ = s2.fit_stack(stack.rows, clustering)
            assert effect.estimate == pytest.approx(want, abs=1e-12)


def test_two_way_stack_error_adds_the_predictor_clusters() -> None:
    panel = _panel(noise=0.002)
    # A different true effect per predictor, so errors are correlated within predictors.
    unit_effect = panel["anomaly"].str[1:].astype(int) % 7 * 0.004
    panel["ret"] += unit_effect * (1970 + panel["mo"] // 12 > panel["pub"])
    rows = s2.build_stack(panel, "publication", 24).rows
    cells = rows.groupby(["cohort", "mo"]).ngroup().to_numpy()
    units = rows.groupby(["cohort", "anomaly"]).ngroup().to_numpy()
    both = np.column_stack([pd.get_dummies(cells), pd.get_dummies(units)]).astype(float)
    data = rows[["treated_post", "ret"]].to_numpy(dtype=float)
    x, y = (data - both @ np.linalg.lstsq(both, data, rcond=None)[0]).T
    score = x * (y - x * (x @ y) / (x @ x))

    def variance(keys: list[str]) -> float:
        sums = pd.Series(score).groupby([rows[k].to_numpy() for k in keys]).sum()
        return float((sums**2).sum() * len(sums) / (len(sums) - 1) / (x @ x) ** 2)

    month, unit = variance(["mo"]), variance(["anomaly"])
    pair = variance(["mo", "anomaly"])
    one, _, _ = s2.fit_stack(rows, "month")
    two, _, _ = s2.fit_stack(rows, "two-way")
    assert one.se == pytest.approx(np.sqrt(month), rel=2e-3)
    assert two.se == pytest.approx(np.sqrt(month + unit - pair), rel=2e-3)
    assert two.se != pytest.approx(one.se, rel=0.01)


@pytest.mark.parametrize(("se_bps", "informative"), [(5.70, True), (5.72, False)])
def test_informative_flag_uses_the_plan_multiple(se_bps: float, informative: bool) -> None:
    script = _script()
    assert script.POWER_MULTIPLE == 2.80
    bench = {"in_sample_mean": 67.35, "main_23.7pct": 16.0, "larger_32pct": 21.6}
    effect = s2.Effect(0.0, se_bps / 1e4, 0.0, 1.0, -0.001, 0.001, 200.0, False)
    row = script._estimate_row(effect, "publication", 24, "main", "two-way", bench)
    assert row["informative_by_plan_3_5"] is informative


def test_stack_windows_and_control_status() -> None:
    panel = _panel()
    years = panel.groupby("anomaly")[["start", "end", "pub"]].first()
    for kind in s2.KINDS:
        stack = s2.build_stack(panel, kind, 36)
        rows = stack.rows.join(years, on="anomaly")
        year = 1970 + rows["mo"] // 12
        assert year.between(rows["cohort"] - 2, rows["cohort"] + 3).all()
        treated = rows["treated"]
        if kind == "publication":
            assert (year[treated] > rows.loc[treated, "end"]).all()
            assert (year[~treated] > rows.loc[~treated, "end"]).all()
            assert (year[~treated] <= rows.loc[~treated, "pub"]).all()
        else:
            assert (year[treated] <= rows.loc[treated, "pub"]).all()
            assert (year[~treated] >= rows.loc[~treated, "start"]).all()
            assert (year[~treated] <= rows.loc[~treated, "end"]).all()
        # Every kept cohort-month has both groups.
        assert (rows.groupby(["cohort", "mo"])["treated"].nunique() == 2).all()


def test_full_before_drops_short_gaps_and_counts_them() -> None:
    panel = _panel()
    strict = s2.build_stack(panel, "publication", 36)
    loose = s2.build_stack(panel, "publication", 36, full_before=False)
    short = strict.signals["status"] == "lost: too few post-sample years before publication"
    assert short.sum() > 0
    assert (loose.signals["status"] == "kept").sum() > (strict.signals["status"] == "kept").sum()
    assert set(strict.signals["anomaly"]) == set(panel["anomaly"])


def test_treated_only_restricts_treated_not_controls() -> None:
    panel = _panel()
    stack = s2.build_stack(panel, "publication", 24, treated_only=["s00", "s01"])
    assert set(stack.rows.loc[stack.rows["treated"], "anomaly"]) <= {"s00", "s01"}
    assert stack.rows.loc[~stack.rows["treated"], "anomaly"].nunique() > 2


def test_stack_rejects_bad_input() -> None:
    panel = _panel()
    with pytest.raises(StatsInputError):
        s2.build_stack(panel, "publication", 18)
    with pytest.raises(StatsInputError):
        s2.build_stack(panel.assign(start=panel["start"] + 5), "publication", 24)


def test_stack_matches_dummy_regression() -> None:
    panel = _panel(noise=0.02, n_units=18)
    rows = s2.build_stack(panel, "publication", 24).rows
    x = pd.get_dummies(
        pd.DataFrame(
            {
                "cm": rows["cohort"].astype(str) + "_" + rows["mo"].astype(str),
                "cu": rows["cohort"].astype(str) + "_" + rows["anomaly"],
            }
        ),
        dtype=float,
    )
    full = np.column_stack([rows["treated_post"].to_numpy(), x.to_numpy()])
    beta = np.linalg.lstsq(full, rows["ret"].to_numpy(), rcond=None)[0]
    assert s2.fit_stack(rows, "two-way")[0].estimate == pytest.approx(beta[0], abs=1e-10)


def test_negative_variance_takes_the_larger_one_way() -> None:
    def fit(var: float) -> ContrastFit:
        return ContrastFit(("x",), np.array([1.0]), np.array([[var]]), 9.0, 50, (10,), var, var > 0)

    out = s2.effects_from_fits(fit(-1.0), [fit(4.0), fit(9.0)], ["x"])["x"]
    assert out.fallback and out.se == pytest.approx(3.0)
    assert not s2.effects_from_fits(fit(4.0), [], ["x"])["x"].fallback


@pytest.mark.parametrize("kind", s2.KINDS)
def test_event_path_recovers_a_step(kind: s2.Kind) -> None:
    end_effect, pub_effect = (B_END, 0.0) if kind == "sample_end" else (0.0, B_PUB)
    path = s2.event_path(_panel(end_effect, pub_effect), kind).set_index("relative_year")
    after = path.index > 0
    step = end_effect + pub_effect
    np.testing.assert_allclose(path.loc[after, "coef"], step, atol=1e-10)
    np.testing.assert_allclose(path.loc[~after, "coef"], 0.0, atol=1e-10)
    assert path.loc[0, "reference"] and path.loc[-5, "reference"]


def test_relative_year_zero_is_the_event_year() -> None:
    mo = np.array([(2000 - 1970) * 12 + 11, (2001 - 1970) * 12, 0, (2030 - 1970) * 12])
    assert s2.relative_years(mo, np.full(4, 2000)).tolist() == [0, 1, -5, 10]


# Estimators ----------------------------------------------------------------------------------


def _design(n_units: int = 24, keep: float = 0.95) -> s2.Design:
    panel = _panel(n_units=n_units)
    return s2.make_design(panel.sample(frac=keep, random_state=3).sort_values(["anomaly", "mo"]))


def _weights(design: s2.Design) -> dict[str, np.ndarray]:
    return {
        "imputation": s2.Imputer(design).weights(),
        "dcdh_annual": s2.did_weights(design, annual=True, same_sample_end=True)[0],
        "dcdh_monthly": s2.did_weights(design, annual=False, same_sample_end=True)[0],
        "cs_annual": s2.did_weights(design, annual=True, same_sample_end=False)[0],
    }


def test_imputation_matches_brute_force() -> None:
    design = _design()
    y = np.random.default_rng(2).normal(size=design.n)
    imputer = s2.Imputer(design)
    v = imputer.weights()
    frame = pd.DataFrame({"u": design.unit.astype(str), "m": design.mo.astype(str)})
    z = pd.get_dummies(frame, dtype=float).to_numpy()
    coef = np.linalg.lstsq(z[~design.treated], y[~design.treated], rcond=None)[0]
    tau = y - z @ coef
    assert v @ y == pytest.approx(tau[imputer.supported].mean(), abs=1e-9)


@pytest.mark.parametrize("annual", [True, False])
@pytest.mark.parametrize("same", [True, False])
def test_long_differences_match_brute_force(annual: bool, same: bool) -> None:
    design = _design()
    y = np.random.default_rng(4).normal(size=design.n)
    v, _ = s2.did_weights(design, annual=annual, same_sample_end=same)
    frame = pd.DataFrame(
        {
            "g": design.unit,
            "t": 1970 + design.mo // 12 if annual else design.mo,
            "treated": design.treated,
            "end": design.end,
            "pub": design.pub,
            "y": y,
        }
    )
    cell = {
        key: (part["y"].mean(), len(part), bool(part["treated"].iloc[0]))
        for key, part in frame.groupby(["g", "t"])
    }
    units = frame.groupby("g")[["end", "pub"]].first()
    num = den = 0.0
    for pub in sorted(units["pub"].unique()):
        base = pub if annual else int(s2.dec_ordinal(pub))
        for h in range(1, 3 if annual else 25):
            t = base + h
            for end in sorted(units["end"].unique()) if same else [None]:

                def has(g: int, treated: bool, t: int = t, base: int = base) -> bool:
                    return (
                        (g, t) in cell
                        and (g, base) in cell
                        and cell[g, t][2] == treated
                        and not cell[g, base][2]
                    )

                group = units[units["end"] == end] if same else units
                new = [g for g in group.index[group["pub"] == pub] if has(g, True)]
                old = [g for g in group.index if has(g, False)]
                if not new or not old:
                    continue
                diffs = []
                for members in (new, old):
                    n = np.array([cell[g, t][1] for g in members], dtype=float)
                    d = np.array([cell[g, t][0] - cell[g, base][0] for g in members])
                    diffs.append(float(n @ d / n.sum()))
                size = sum(cell[g, t][1] for g in new)
                num += size * (diffs[0] - diffs[1])
                den += size
    assert v @ y == pytest.approx(num / den, abs=1e-10)


def test_known_effects_and_drift() -> None:
    # Balanced, because annual cell means only cancel month effects when no month is missing.
    design = _design(keep=1.0)
    weights = _weights(design)
    level = 0.01 * design.unit + np.random.default_rng(5).normal(size=600)[design.mo - 200]
    step = level - 20.0 * (design.mo > s2.dec_ordinal(design.end)) - 16.0 * design.treated
    for v in weights.values():
        assert v @ step == pytest.approx(-16.0, abs=1e-9)
        assert v[design.treated].sum() == pytest.approx(1.0)
    # A slow fall that differs by sample-end year: only same-cohort controls remove it.
    drift, _ = s2.case_means(design, s2.Case("zero", 96, "varying"))
    assert weights["dcdh_annual"] @ drift == pytest.approx(0.0, abs=1e-9)
    assert weights["dcdh_monthly"] @ drift == pytest.approx(0.0, abs=1e-9)
    assert abs(weights["cs_annual"] @ drift) > 0.1
    assert abs(weights["imputation"] @ drift) > 0.1


def test_case_means() -> None:
    design = _design()
    mean, pub = s2.case_means(design, s2.Case("growing", 1, "equal"))
    since = design.mo - s2.dec_ordinal(design.pub)
    np.testing.assert_allclose(pub[design.treated], -16.0 * since[design.treated] / 24)
    np.testing.assert_allclose(mean - pub, -20.0)
    ramped, _ = s2.case_means(design, s2.Case("zero", 48, "varying"))
    months = design.mo - s2.dec_ordinal(design.end)
    first = design.end == design.end.min()
    np.testing.assert_allclose(ramped[first], -10.0 * np.minimum(months[first] / 48, 1))


def test_variance_matches_loops() -> None:
    design = _design()
    imputer = s2.Imputer(design)
    v = s2.did_weights(design, annual=True, same_sample_end=True)[0]
    y = np.random.default_rng(6).normal(size=(design.n, 1))
    resid = imputer.residuals(y)
    e = resid[:, 0].copy()
    hit = design.treated & (v != 0)
    units = np.unique(design.unit[hit])
    v_i = np.array([v[hit & (design.unit == u)].sum() for u in units])
    inner = np.array([(v * e)[hit & (design.unit == u)].sum() for u in units])
    e[hit] -= (v_i * inner).sum() / (v_i**2).sum()
    used = v != 0
    total = 0.0
    for codes, sign in ((design.unit, 1), (design.mo, 1), (np.arange(design.n), -1)):
        groups = np.unique(codes[used])
        sums = np.array([(v * e)[used & (codes == g)].sum() for g in groups])
        total += sign * (sums**2).sum() * (len(groups) / (len(groups) - 1) if sign > 0 else 1)
    var, bad, _ = s2.two_way_variance(s2.scores(design, v, resid))
    assert not bad[0] and var[0] == pytest.approx(total, rel=1e-10)


def test_simulation_spread_and_size() -> None:
    design = _design(n_units=60)
    imputer = s2.Imputer(design)
    weights = {"imputation": imputer.weights()}
    cases = [s2.Case("zero", 1, "equal"), s2.Case("constant", 1, "equal")]
    out = s2.simulate(design, weights, imputer, cases, reps=1500, flips=499, seed=7)
    assert out["bias_bps"].abs().max() < 1e-8
    np.testing.assert_allclose(out["mc_sd_bps"], out["sd_bps"], rtol=0.08)
    assert 0.02 < out.loc[0, "rejects_zero"] < 0.12
    assert out.loc[1, "truth_bps"] == pytest.approx(-16.0)
    # The shortcut over cases must equal a direct computation.
    rng = np.random.default_rng(7)
    noise = s2.simulate_noise(design, 1500, rng, s2.SIM_SD, s2.SIM_CORR)
    y = noise + s2.case_means(design, cases[1])[0][:, None]
    v = weights["imputation"]
    var, _, df = s2.two_way_variance(s2.scores(design, v, imputer.residuals(y)))
    direct = np.mean(np.abs(v @ y) / np.sqrt(var) > s2.sps.t.ppf(0.975, df))
    assert out.loc[1, "rejects_zero"] == pytest.approx(direct)


def test_sign_flip_p() -> None:
    signs = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    p = s2.sign_flip_p(np.array([2.0]), np.array([[1.0], [1.0]]), signs)
    assert p[0] == pytest.approx((2 + 1) / 5)


def test_choice_order_and_failed_label() -> None:
    def rows(name: str, bias: float, size: float, rmse: float) -> dict[str, object]:
        return {
            "estimator": name,
            "publication_path": "zero",
            "rejects_zero": size,
            "bias_bps": bias,
            "rmse_bps": rmse,
        }

    table = pd.DataFrame(
        [rows("a", 0.5, 0.05, 9.0), rows("b", 0.2, 0.05, 12.0), rows("c", 3.0, 0.05, 1.0)]
    )
    support = {"a": 100, "b": 100, "c": 100}
    out = s2.choose(table, support, 190, ["a", "b", "c"])
    assert out.loc[out["selected"], "estimator"].tolist() == ["a"]
    assert not out["selection_failed_label"].any()
    worse = table.assign(rejects_zero=0.2)
    out = s2.choose(worse, support, 190, ["a", "b", "c"])
    assert out.loc[out["selected"], "estimator"].tolist() == ["b"]
    assert out.loc[out["selected"], "selection_failed_label"].all()


# The estimator on returns (Amendment 2), on synthetic returns -----------------------------------


def _script() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "revision2_stacks.py"
    spec = importlib.util.spec_from_file_location("revision2_stacks_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BENCH = {"main_23.7pct": 15.96, "larger_32pct": 21.55, "in_sample_mean": 67.35}


def test_apply_path_recovers_the_publication_effect() -> None:
    script = _script()
    panel = _panel(noise=1e-5)
    tables = script.apply_tables(panel, BENCH)
    rows = tables["staggered"]
    # Decimal returns come out in bps, with no leak from the fall at sample end.
    np.testing.assert_allclose(rows["estimate_bps"], B_PUB * 1e4, atol=0.2)
    assert list(rows["method"]) == ["dcdh_annual", "dcdh_monthly"] + ["stack_24m"] * 4
    own = rows[rows["predictors"] != "full_stack"]
    assert own["note"].str.startswith("Does not enter the decision rule.").all()
    assert (rows["ci_low_bps"] < rows["estimate_bps"]).all()
    cover = tables["staggered_coverage"]
    for _, part in cover.groupby("estimator"):
        assert part["treated_weight_share"].sum() == pytest.approx(1.0)
        assert part["control_weight_share"].sum() == pytest.approx(1.0)
        assert (part.loc[~part["supported"], "why_dropped"] != "").all()
        latest = part.groupby("sample_end_year")["publication_year"].transform("max")
        assert not part.loc[part["publication_year"] == latest, "supported"].any()
    assert tables["staggered_years"].groupby("estimator")[
        "treated_weight_share"
    ].sum().tolist() == (pytest.approx([1.0, 1.0]))


def test_estimate_weighted_matches_direct_computation() -> None:
    design = _design()
    imputer = s2.Imputer(design)
    v, found = s2.did_weights(design, annual=True, same_sample_end=True)
    y = np.random.default_rng(8).normal(size=design.n)
    effect, flip, _, _ = s2.estimate_weighted(
        design, v, imputer, y, flips=199, rng=np.random.default_rng(9)
    )
    var, _, _ = s2.two_way_variance(s2.scores(design, v, imputer.residuals(y[:, None])))
    assert effect.estimate == pytest.approx(v @ y)
    assert effect.se == pytest.approx(float(np.sqrt(var[0])))
    assert 0 < flip <= 1
    assert s2.control_weights(found).sum() == pytest.approx(1.0)
    with pytest.raises(StatsInputError):
        s2.estimate_weighted(design, v, imputer, y[:-1], flips=9, rng=np.random.default_rng(1))
