"""Independent OLS oracle for benchmark-relative statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.benchmark import alpha_beta
from tests.differential._oracles import require


def test_alpha_beta_matches_statsmodels_ols():
    sm = require("statsmodels.api")
    rng = np.random.default_rng(301)
    benchmark = pd.Series(rng.normal(0.0004, 0.01, size=120))
    strategy = pd.Series(0.0002 + 1.4 * benchmark + rng.normal(0.0, 0.002, size=120))
    periods_per_year = 252
    risk_free = 0.03
    daily_rf = (1.0 + risk_free) ** (1.0 / periods_per_year) - 1.0
    fitted = sm.OLS(
        strategy.to_numpy() - daily_rf,
        sm.add_constant(benchmark.to_numpy() - daily_rf),
    ).fit()
    actual_alpha, actual_beta = alpha_beta(
        strategy,
        benchmark,
        periods_per_year=periods_per_year,
        min_observations=10,
        risk_free=risk_free,
    )
    expected_alpha = (1.0 + fitted.params[0]) ** periods_per_year - 1.0
    assert actual_beta == pytest.approx(fitted.params[1], rel=1e-12)
    assert actual_alpha == pytest.approx(expected_alpha, rel=1e-12)
