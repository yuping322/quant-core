from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.ic import (
    cross_sectional_ic,
    ic_decay,
    ic_ir,
    ic_mean,
    ic_positive_ratio,
    ic_std,
    ic_summary,
)


def test_cross_sectional_ic_perfect_rank_correlation():
    dates = pd.bdate_range("2024-01-02", periods=1)
    factor = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0]}, index=dates)
    returns = pd.DataFrame({"A": [10.0], "B": [20.0], "C": [30.0], "D": [40.0]}, index=dates)
    result = cross_sectional_ic(factor, returns, min_observations=4)
    assert result.iloc[0] == pytest.approx(1.0)


def test_cross_sectional_ic_perfect_negative_correlation():
    dates = pd.bdate_range("2024-01-02", periods=1)
    factor = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0]}, index=dates)
    returns = pd.DataFrame({"A": [40.0], "B": [30.0], "C": [20.0], "D": [10.0]}, index=dates)
    result = cross_sectional_ic(factor, returns, min_observations=4)
    assert result.iloc[0] == pytest.approx(-1.0)


def test_cross_sectional_ic_requires_min_observations():
    dates = pd.bdate_range("2024-01-02", periods=1)
    factor = pd.DataFrame({"A": [1.0], "B": [2.0]}, index=dates)
    returns = pd.DataFrame({"A": [1.0], "B": [2.0]}, index=dates)
    with pytest.raises(TypeError):
        cross_sectional_ic(factor, returns)


def test_cross_sectional_ic_below_min_observations_is_nan():
    dates = pd.bdate_range("2024-01-02", periods=1)
    factor = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]}, index=dates)
    returns = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]}, index=dates)
    result = cross_sectional_ic(factor, returns, min_observations=5)
    assert pd.isna(result.iloc[0])


def test_cross_sectional_ic_no_overlap_returns_empty():
    factor = pd.DataFrame({"A": [1.0]}, index=pd.bdate_range("2024-01-02", periods=1))
    returns = pd.DataFrame({"A": [1.0]}, index=pd.bdate_range("2024-06-01", periods=1))
    result = cross_sectional_ic(factor, returns, min_observations=1)
    assert result.empty


def test_cross_sectional_ic_zero_variance_side_is_nan():
    dates = pd.bdate_range("2024-01-02", periods=1)
    factor = pd.DataFrame({"A": [1.0], "B": [1.0], "C": [1.0], "D": [1.0]}, index=dates)
    returns = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0]}, index=dates)
    result = cross_sectional_ic(factor, returns, min_observations=4)
    assert pd.isna(result.iloc[0])


def test_cross_sectional_ic_unknown_method_raises():
    dates = pd.bdate_range("2024-01-02", periods=1)
    factor = pd.DataFrame({"A": [1.0], "B": [2.0]}, index=dates)
    returns = pd.DataFrame({"A": [1.0], "B": [2.0]}, index=dates)
    with pytest.raises(ValueError):
        cross_sectional_ic(factor, returns, method="bogus", min_observations=1)


def test_ic_mean_std_ir_hand_computed():
    ic_series = pd.Series([0.1, 0.2, 0.3, -0.1])
    assert ic_mean(ic_series) == pytest.approx(0.125)
    assert ic_std(ic_series, ddof=1) == pytest.approx(ic_series.std())
    assert ic_ir(ic_series) == pytest.approx(ic_mean(ic_series) / ic_std(ic_series))


def test_ic_positive_ratio_hand_computed():
    ic_series = pd.Series([0.1, -0.2, 0.3, -0.1, 0.05])
    assert ic_positive_ratio(ic_series) == pytest.approx(3 / 5)


def test_ic_ir_zero_std_nonzero_mean_is_inf():
    ic_series = pd.Series([0.1, 0.1, 0.1])
    assert ic_ir(ic_series) == np.inf


def test_ic_ir_all_zero_is_zero():
    ic_series = pd.Series([0.0, 0.0])
    assert ic_ir(ic_series) == 0.0


def test_ic_decay_short_series_is_zero():
    assert ic_decay(pd.Series([0.1] * 5)) == 0.0


def test_ic_decay_returns_zero_with_at_most_ten_observations():
    assert ic_decay(pd.Series([0.1] * 10)) == 0.0


def test_ic_decay_computes_with_eleven_observations():
    ic_series = pd.Series(np.linspace(0.01, 0.11, 11))
    assert ic_decay(ic_series) == pytest.approx(1.0, abs=1e-6)


def test_ic_summary_bundles_fields():
    ic_series = pd.Series([0.1, 0.2, np.nan, 0.3])
    summary = ic_summary(ic_series)
    assert summary.n_periods == 3
    assert summary.mean == pytest.approx(ic_mean(ic_series))


def test_ic_functions_do_not_mutate_input(panel_factory):
    factor = panel_factory(20, 10, seed=1)
    returns = panel_factory(20, 10, seed=2)
    f_before, r_before = factor.copy(), returns.copy()
    cross_sectional_ic(factor, returns, min_observations=5)
    pd.testing.assert_frame_equal(factor, f_before)
    pd.testing.assert_frame_equal(returns, r_before)


def _spearman_pairwise(left: pd.Series, right: pd.Series) -> float:
    """Spearman as Pearson correlation of average ranks.

    Same definition as ``scipy.stats.spearmanr`` on pairwise-complete
    observations, including +/-inf. The unit-test job does not install
    scipy, and ``Series.corr(method="spearman")`` imports it.
    """
    paired = pd.concat([left.rename("a"), right.rename("b")], axis=1).dropna()
    return float(paired["a"].rank().corr(paired["b"].rank()))


def test_rank_ic_handles_mixed_nan_and_inf() -> None:
    """Rows mixing NaN with +/-inf (including tied +inf) match Spearman."""
    rng = np.random.default_rng(7)
    factor = pd.DataFrame(rng.normal(size=(3, 20)), columns=[f"A{i}" for i in range(20)])
    fwd = pd.DataFrame(rng.normal(size=(3, 20)), columns=[f"A{i}" for i in range(20)])
    factor.iloc[0, 0] = np.nan
    factor.iloc[0, 3] = np.inf
    factor.iloc[0, 4] = np.inf
    factor.iloc[0, 5] = -np.inf
    got = cross_sectional_ic(factor, fwd, method="rank", min_observations=3)
    for i in range(len(factor)):
        expected = _spearman_pairwise(factor.iloc[i], fwd.iloc[i])
        assert np.isclose(got.iloc[i], expected, atol=1e-12)
