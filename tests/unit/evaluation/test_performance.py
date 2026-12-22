from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.performance import (
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    cumulative_nav,
    drawdown_series,
    log_returns,
    max_consecutive_losses,
    max_drawdown,
    sharpe_ratio,
    simple_returns,
    sortino_ratio,
    turnover,
    win_rate,
)


def test_simple_returns_hand_computed():
    prices = pd.Series([100.0, 110.0, 121.0])
    result = simple_returns(prices)
    np.testing.assert_allclose(result.dropna().to_numpy(), [0.10, 0.10])


def test_log_returns_hand_computed():
    prices = pd.Series([100.0, 110.0])
    result = log_returns(prices)
    assert result.iloc[1] == pytest.approx(np.log(1.1))


def test_cumulative_nav_hand_computed():
    returns = pd.Series([0.10, -0.10, 0.0])
    nav = cumulative_nav(returns, initial=100.0)
    np.testing.assert_allclose(nav.to_numpy(), [110.0, 99.0, 99.0])


def test_cumulative_nav_interior_nan_poisons_tail():
    returns = pd.Series([0.01, np.nan, -0.02, 0.0])
    nav = cumulative_nav(returns, initial=1.0)
    assert nav.iloc[0] == pytest.approx(1.01)
    assert pd.isna(nav.iloc[1])
    assert pd.isna(nav.iloc[2])
    assert pd.isna(nav.iloc[3])


def test_cumulative_nav_leading_nan_allows_later_compounding():
    returns = pd.Series([np.nan, 0.01, 0.02])
    nav = cumulative_nav(returns, initial=100.0)
    assert pd.isna(nav.iloc[0])
    assert nav.iloc[1] == pytest.approx(101.0)
    assert nav.iloc[2] == pytest.approx(103.02)


def test_annualized_return_requires_method():
    returns = pd.Series([0.01, 0.02, -0.01])
    with pytest.raises(TypeError):
        annualized_return(returns, periods_per_year=252)


def test_annualized_return_arithmetic_vs_geometric_differ():
    returns = pd.Series([0.05, -0.03, 0.04, 0.02, -0.01] * 4)
    arith = annualized_return(returns, periods_per_year=252, method="arithmetic")
    geo = annualized_return(returns, periods_per_year=252, method="geometric")
    assert arith != pytest.approx(geo)


def test_annualized_return_short_series_is_zero():
    assert annualized_return(pd.Series([0.01]), periods_per_year=252, method="arithmetic") == 0.0


def test_annualized_return_unknown_method_raises():
    with pytest.raises(ValueError):
        annualized_return(pd.Series([0.01, 0.02]), periods_per_year=252, method="bogus")


def test_annualized_volatility_zero_for_constant_returns():
    returns = pd.Series([0.01] * 20)
    assert annualized_volatility(returns, periods_per_year=252) == pytest.approx(0.0, abs=1e-12)


def test_sharpe_ratio_zero_std_is_zero():
    returns = pd.Series([0.01] * 20)
    assert sharpe_ratio(returns, periods_per_year=252) == 0.0


def test_sharpe_ratio_positive_for_positive_trend(rng):
    returns = pd.Series(rng.normal(0.001, 0.01, size=100))
    result = sharpe_ratio(returns, periods_per_year=252, method="arithmetic")
    assert result > 0


def test_sharpe_ratio_unknown_method_raises():
    with pytest.raises(ValueError):
        sharpe_ratio(pd.Series([0.01, 0.02]), periods_per_year=252, method="bogus")


def test_sortino_ratio_no_downside_is_zero():
    returns = pd.Series([0.01] * 20)
    assert sortino_ratio(returns, periods_per_year=252) == 0.0


def test_max_drawdown_geometric_hand_computed():
    # nav goes 100 -> 110 -> 99 -> 108.9: drawdown at trough = 99/110 - 1
    returns = pd.Series([0.10, -0.10, 0.10])
    result = max_drawdown(returns, method="geometric")
    assert result == pytest.approx(99.0 / 110.0 - 1.0)


def test_max_drawdown_arithmetic_hand_computed():
    returns = pd.Series([0.10, -0.15, 0.02])
    result = max_drawdown(returns, method="arithmetic")
    # cumsum: 0.10, -0.05, -0.03; peak: 0.10, 0.10, 0.10; dd min = -0.05-0.10=-0.15 at t1
    assert result == pytest.approx(-0.15)


def test_max_drawdown_unknown_method_raises():
    with pytest.raises(ValueError):
        max_drawdown(pd.Series([0.01, 0.02]), method="bogus")


def test_max_drawdown_no_loss_is_zero():
    returns = pd.Series([0.01, 0.02, 0.03])
    assert max_drawdown(returns) == pytest.approx(0.0, abs=1e-12)


def test_drawdown_series_matches_max_drawdown():
    returns = pd.Series([0.10, -0.10, 0.10, 0.05])
    nav = cumulative_nav(returns, initial=100.0)
    result = drawdown_series(nav)
    expected_mdd = max_drawdown(returns, method="geometric")
    assert result.max_drawdown == pytest.approx(expected_mdd)


def test_drawdown_series_recovery_periods():
    nav = pd.Series([100.0, 90.0, 95.0, 101.0, 105.0])
    result = drawdown_series(nav)
    assert result.trough_index == 1
    assert result.recovery_periods == 2  # from index1 to index3


def test_drawdown_series_single_recovery_point():
    result = drawdown_series(pd.Series([100.0, 90.0, 100.0]))
    assert result.trough_index == 1
    assert result.recovery_periods == 1


def test_drawdown_series_no_recovery_is_none():
    nav = pd.Series([100.0, 90.0, 92.0])
    result = drawdown_series(nav)
    assert result.recovery_periods is None


def test_calmar_ratio_zero_drawdown_is_zero():
    returns = pd.Series([0.01, 0.02, 0.03])
    assert calmar_ratio(returns, periods_per_year=252) == 0.0


def test_win_rate_hand_computed():
    returns = pd.Series([0.01, -0.01, 0.02, 0.0, -0.03])
    assert win_rate(returns) == pytest.approx(2 / 5)


def test_max_consecutive_losses_hand_computed():
    returns = pd.Series([0.01, -0.01, -0.02, -0.01, 0.01, -0.01])
    assert max_consecutive_losses(returns) == 3


def test_max_consecutive_losses_no_losses_is_zero():
    assert max_consecutive_losses(pd.Series([0.01, 0.02])) == 0


def test_turnover_hand_computed():
    weights = pd.DataFrame({"A": [0.5, 0.3, 0.3], "B": [0.5, 0.7, 0.3]})
    result = turnover(weights)
    # t0->t1: |0.2|+|0.2| /2 = 0.2 ; t1->t2: |0|+|0.4|/2=0.2 ; mean=0.2
    assert result == pytest.approx(0.2)


def test_turnover_empty_is_zero():
    assert turnover(pd.DataFrame()) == 0.0


def test_turnover_single_row_is_zero():
    assert turnover(pd.DataFrame({"A": [1.0]})) == 0.0


def test_performance_functions_do_not_mutate_input(series_factory):
    prices = series_factory(60, seed=1)
    before = prices.copy()
    simple_returns(prices)
    log_returns(prices)
    returns = simple_returns(prices).dropna()
    returns_before = returns.copy()
    annualized_return(returns, periods_per_year=252, method="geometric")
    max_drawdown(returns)
    pd.testing.assert_series_equal(prices, before)
    pd.testing.assert_series_equal(returns, returns_before)
