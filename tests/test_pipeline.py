"""The pipeline must pass the registered settings, not the estimator defaults."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from csa import pipeline
from csa.registered import REGISTERED


class Spy:
    def __init__(self, real: Any) -> None:
        self.real, self.kwargs = real, {}

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.real(*args, **kwargs)


def test_mean_tests_use_registered_settings(monkeypatch: pytest.MonkeyPatch, rng) -> None:
    spy = Spy(pipeline.newey_west_mean)
    monkeypatch.setattr(pipeline, "newey_west_mean", spy)
    r = pd.DataFrame(rng.normal(0.003, 0.03, (200, 5)))
    r.iloc[:50, 0] = np.nan
    out = pipeline.mean_tests(r)
    assert spy.kwargs["alternative"] == "greater"
    assert spy.kwargs["distribution"] == "t"
    assert spy.kwargs["periods_per_year"] == 12
    assert out.loc[0, "n_months"] == 150
    assert (out["survives"] == out["reject_by"]).all()


def test_romano_wolf_uses_registered_settings(monkeypatch: pytest.MonkeyPatch, rng) -> None:
    spy = Spy(pipeline.romano_wolf)
    monkeypatch.setattr(pipeline, "romano_wolf", spy)
    monkeypatch.setattr(pipeline, "REGISTERED", REGISTERED)
    r = pd.DataFrame(rng.normal(0, 0.03, (60, 3)))
    from dataclasses import replace

    pipeline.romano_wolf_family(r, spec=replace(REGISTERED, romano_wolf_n_boot=99))
    assert spy.kwargs["alternative"] == "greater"
    assert spy.kwargs["studentisation"] == "hac"
    assert spy.kwargs["rng"] == REGISTERED.seed
    assert spy.kwargs["n_boot"] == 99


def test_holdout_uses_registered_settings(monkeypatch: pytest.MonkeyPatch, rng) -> None:
    spy = Spy(pipeline.pooled_mean_bootstrap)
    monkeypatch.setattr(pipeline, "pooled_mean_bootstrap", spy)
    from dataclasses import replace

    pipeline.holdout_pooled_test(
        pd.Series(rng.normal(0, 0.02, 24)), spec=replace(REGISTERED, holdout_n_boot=99)
    )
    assert spy.kwargs["block_length"] == 3
    assert spy.kwargs["alternative"] == "greater"
    assert spy.kwargs["rng"] == REGISTERED.seed


def test_registered_defaults_are_the_documented_ones() -> None:
    assert REGISTERED.romano_wolf_n_boot == 10_000
    assert REGISTERED.holdout_n_boot == 10_000


def test_cost_decay_regression_recovers_planted_negative_slope(rng) -> None:
    spread = pd.Series(rng.uniform(5, 50, 150))
    decay = 40 - 0.8 * spread + rng.normal(0, 5, 150)
    out = pipeline.cost_decay_regression(decay, spread)
    assert out["slope"] == pytest.approx(-0.8, abs=0.1)
    assert out["p_less"] < 0.01
