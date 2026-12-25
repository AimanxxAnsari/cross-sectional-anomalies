"""Shared test settings. Every random draw in the tests comes from a seeded generator."""

import numpy as np
import pytest

SEED = 20261225


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(SEED)
