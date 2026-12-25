from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.benchmark import (
    alpha_beta,
    capture_ratios,
    downside_deviation,
    information_ratio,
    recovery_time,
    relative_drawdown,
    rolling_beta,
    tail_ratio,
    treynor_ratio,
    ulcer_index,
)


def _rng():
    return np.random.default_rng(7)


def _return_series(n, *, seed=7, scale=0.01):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    return pd.Series(rng.normal(0.0005, scale, size=n), index=dates)


def test_alpha_beta_perfect_tracking_gives_unit_beta_and_zero_alpha():
    dates = pd.bdate_range("2024-01-02", periods=60)
    bench = pd.Series(_rng().normal(0.0, 0.01, size=60), index=dates)
    strat = bench.copy()
    alpha, beta = alpha_beta(
        strat, bench, periods_per_year=252, min_observations=10, risk_free=0.03
    )
    assert beta == pytest.approx(1.0)
    assert alpha == pytest.approx(0.0, abs=1e-12)


def test_alpha_beta_scaled_strategy_gives_matching_beta():
    dates = pd.bdate_range("2024-01-02", periods=60)
    bench = pd.Series(_rng().normal(0.0, 0.01, size=60), index=dates)
    strat = 2.0 * bench
    _alpha, beta = alpha_beta(
        strat, bench, periods_per_year=252, min_observations=10, risk_free=0.03
    )
    assert beta == pytest.approx(2.0)


def test_alpha_beta_below_min_observations_is_zero():
    strat = _return_series(5)
    bench = _return_series(5, seed=8)
    assert alpha_beta(strat, bench, periods_per_year=252, min_observations=10, risk_free=0.03) == (
        0.0,
        0.0,
    )


def test_capture_ratios_preserve_downside_protection_sign():
    strategy = pd.Series([0.02, 0.01, -0.01])
    benchmark = pd.Series([-0.02, -0.01, 0.03])
    _up_capture, down_capture = capture_ratios(strategy, benchmark)
    assert down_capture == pytest.approx(-1.0)


def test_alpha_beta_exactly_zero_variance_benchmark_gives_zero_beta():
    # np.var(x_excess) must be *exactly* 0.0 (not just floating-point-tiny)
    # for the source's ``> 0`` guard to trip -- x_excess = x - daily_rf on
    # a float64-representable constant satisfies that here.
    dates = pd.bdate_range("2024-01-02", periods=30)
    bench = pd.Series(np.full(30, 0.5), index=dates)
    strat = _return_series(30)
    strat.index = dates
    _, beta = alpha_beta(strat, bench, periods_per_year=252, min_observations=10, risk_free=0.0)
    assert beta == 0.0


def test_alpha_beta_converts_price_level_benchmark():
    dates = pd.bdate_range("2024-01-02", periods=30)
    bench_prices = pd.Series(
        4000.0 * np.exp(np.cumsum(_rng().normal(0.0, 0.005, size=30))), index=dates
    )
    strat = _return_series(30)
    strat.index = dates
    alpha_p, beta_p = alpha_beta(
        strat, bench_prices, periods_per_year=252, min_observations=10, risk_free=0.03
    )
    bench_returns = bench_prices.pct_change().dropna()
    alpha_r, beta_r = alpha_beta(
        strat, bench_returns, periods_per_year=252, min_observations=10, risk_free=0.03
    )
    assert alpha_p == pytest.approx(alpha_r)
    assert beta_p == pytest.approx(beta_r)


def test_information_ratio_zero_tracking_error_is_zero():
    strat = _return_series(30)
    ir, te = information_ratio(strat, strat, periods_per_year=252)
    assert te == pytest.approx(0.0, abs=1e-12)
    assert ir == 0.0


def test_information_ratio_positive_excess_gives_positive_ir():
    dates = pd.bdate_range("2024-01-02", periods=40)
    bench = pd.Series(_rng().normal(0.0, 0.01, size=40), index=dates)
    strat = bench + 0.002
    ir, te = information_ratio(strat, bench, periods_per_year=252)
    assert te > 0
    assert ir > 0


def test_capture_ratios_hand_computed():
    dates = pd.bdate_range("2024-01-02", periods=4)
    bench = pd.Series([0.02, -0.01, 0.03, -0.02], index=dates)
    strat = pd.Series([0.01, -0.02, 0.06, -0.01], index=dates)
    up_cap, down_cap = capture_ratios(strat, bench)
    assert up_cap == pytest.approx((0.01 + 0.06) / (0.02 + 0.03))
    assert down_cap == pytest.approx((0.02 + 0.01) / (0.01 + 0.02))


def test_capture_ratios_no_up_days_is_zero():
    dates = pd.bdate_range("2024-01-02", periods=3)
    bench = pd.Series([-0.01, -0.02, -0.03], index=dates)
    strat = pd.Series([0.01, 0.02, 0.03], index=dates)
    up_cap, _ = capture_ratios(strat, bench)
    assert up_cap == 0.0


def test_treynor_ratio_zero_when_beta_non_positive():
    dates = pd.bdate_range("2024-01-02", periods=30)
    bench = pd.Series(np.full(30, 0.001), index=dates)
    strat = _return_series(30)
    strat.index = dates
    assert (
        treynor_ratio(strat, bench, periods_per_year=252, min_observations=10, risk_free=0.03)
        == 0.0
    )


def test_treynor_ratio_matches_hand_formula():
    dates = pd.bdate_range("2024-01-02", periods=60)
    bench = pd.Series(_rng().normal(0.0005, 0.01, size=60), index=dates)
    strat = bench.copy()
    result = treynor_ratio(strat, bench, periods_per_year=252, min_observations=10, risk_free=0.03)
    annual_return = float((1.0 + strat).prod() ** (252 / 60) - 1.0)
    beta = 1.0
    assert result == pytest.approx((annual_return - 0.03) / beta)


def test_rolling_beta_too_short_returns_empty_series():
    strat = _return_series(10)
    bench = _return_series(10, seed=9)
    result = rolling_beta(strat, bench, window=60)
    assert result.empty


def test_rolling_beta_constant_series_gives_zero_variance_nan():
    dates = pd.bdate_range("2024-01-02", periods=80)
    bench = pd.Series(np.full(80, 0.001), index=dates)
    strat = _return_series(80)
    strat.index = dates
    result = rolling_beta(strat, bench, window=20)
    assert result.dropna().empty


def test_relative_drawdown_identical_series_is_zero():
    strat = _return_series(30)
    assert relative_drawdown(strat, strat) == pytest.approx(0.0, abs=1e-12)


def test_relative_drawdown_wealth_ratio_numeric_proof():
    strat = pd.Series([0.5, 0.0])
    bench = pd.Series([0.0, 0.5])
    assert relative_drawdown(strat, bench) == pytest.approx(1.0 / 3.0, rel=1e-12)


def test_relative_drawdown_underperformance_is_positive():
    dates = pd.bdate_range("2024-01-02", periods=5)
    bench = pd.Series([0.01, 0.01, 0.01, 0.01, 0.01], index=dates)
    strat = pd.Series([0.0, -0.02, 0.0, 0.0, 0.0], index=dates)
    assert relative_drawdown(strat, bench) > 0


def test_ulcer_index_flat_series_is_zero():
    prices = pd.Series(np.full(30, 100.0), index=pd.bdate_range("2024-01-02", periods=30))
    assert ulcer_index(prices, window=14) == pytest.approx(0.0, abs=1e-12)


def test_ulcer_index_monotonic_uptrend_is_zero():
    prices = pd.Series(np.linspace(100, 200, 30), index=pd.bdate_range("2024-01-02", periods=30))
    assert ulcer_index(prices) == pytest.approx(0.0, abs=1e-12)


def test_ulcer_index_drawdown_is_positive():
    prices = pd.Series([100, 110, 90, 95, 100] * 4, index=pd.bdate_range("2024-01-02", periods=20))
    assert ulcer_index(prices, window=5) > 0


def test_recovery_time_empty_series():
    result = recovery_time(pd.Series(dtype=float))
    assert result == {"max_recovery_days": 0, "current_recovery_days": 0, "in_drawdown": False}


def test_recovery_time_monotonic_uptrend_not_in_drawdown():
    prices = pd.Series(np.linspace(100, 200, 10), index=pd.bdate_range("2024-01-02", periods=10))
    result = recovery_time(prices)
    assert result["in_drawdown"] is False
    assert result["current_recovery_days"] == 0


def test_recovery_time_detects_full_recovery():
    dates = pd.bdate_range("2024-01-02", periods=5)
    prices = pd.Series([100.0, 90.0, 95.0, 101.0, 105.0], index=dates)
    result = recovery_time(prices)
    assert result["in_drawdown"] is False
    assert result["max_recovery_days"] > 0


def test_tail_ratio_short_series_returns_one():
    returns = pd.Series(np.full(5, 0.01))
    assert tail_ratio(returns) == 1.0


def test_tail_ratio_symmetric_returns_close_to_one():
    dates = pd.bdate_range("2024-01-02", periods=200)
    returns = pd.Series(_rng().normal(0.0, 0.01, size=200), index=dates)
    result = tail_ratio(returns)
    assert result == pytest.approx(1.0, abs=0.5)


def test_tail_ratio_fat_upside_tail_exceeds_one():
    dates = pd.bdate_range("2024-01-02", periods=100)
    values = np.full(100, -0.001)
    values[::10] = 0.05
    returns = pd.Series(values, index=dates)
    assert tail_ratio(returns) > 1.0


def test_downside_deviation_all_above_threshold_is_zero():
    returns = pd.Series(np.full(30, 0.01))
    assert downside_deviation(returns, periods_per_year=252) == 0.0


def test_downside_deviation_hand_computed():
    returns = pd.Series([0.01, -0.02, 0.03, -0.04, 0.01])
    result = downside_deviation(returns, periods_per_year=252, threshold=0.0)
    downside = returns[returns < 0.0]
    expected = float(downside.std() * np.sqrt(252))
    assert result == pytest.approx(expected)


def test_downside_deviation_short_series_is_zero():
    assert downside_deviation(pd.Series([0.01]), periods_per_year=252) == 0.0
