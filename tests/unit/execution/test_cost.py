from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.execution.cost import (
    almgren_chriss_impact,
    estimate_capacity,
    participation_impact,
    participation_impact_series,
    tiered_slippage,
    turnover_cost,
)


def test_participation_impact_hand_computed():
    result = participation_impact(
        trade_value=100_000, adv=1_000_000, annualized_volatility=0.25, periods_per_year=252
    )
    daily_vol = 0.25 / np.sqrt(252)
    expected = daily_vol * np.sqrt(0.1)
    assert result == pytest.approx(expected)


def test_participation_impact_full_participation_clipped_at_1():
    result = participation_impact(
        trade_value=2_000_000, adv=1_000_000, annualized_volatility=0.25, periods_per_year=252
    )
    daily_vol = 0.25 / np.sqrt(252)
    assert result == pytest.approx(daily_vol)


def test_participation_impact_non_positive_adv_or_trade_value_is_zero():
    assert (
        participation_impact(
            trade_value=100, adv=0, annualized_volatility=0.2, periods_per_year=252
        )
        == 0.0
    )
    assert (
        participation_impact(
            trade_value=0, adv=100, annualized_volatility=0.2, periods_per_year=252
        )
        == 0.0
    )
    assert (
        participation_impact(
            trade_value=-1, adv=100, annualized_volatility=0.2, periods_per_year=252
        )
        == 0.0
    )


def test_participation_impact_series_matches_scalar_elementwise():
    trade_values = pd.Series([100_000.0, 50_000.0])
    adv = pd.Series([1_000_000.0, 500_000.0])
    vol = pd.Series([0.25, 0.30])
    result = participation_impact_series(trade_values, adv, vol, periods_per_year=252)
    for i in range(2):
        expected = participation_impact(
            trade_values.iloc[i], adv.iloc[i], vol.iloc[i], periods_per_year=252
        )
        assert result.iloc[i] == pytest.approx(expected)


def test_participation_impact_series_zero_adv_is_nan():
    trade_values = pd.Series([100.0])
    adv = pd.Series([0.0])
    vol = pd.Series([0.2])
    result = participation_impact_series(trade_values, adv, vol, periods_per_year=252)
    assert np.isnan(result.iloc[0])


def test_almgren_chriss_impact_hand_computed():
    result = almgren_chriss_impact(trade_value=100_000, adv_20d=1_000_000, daily_volatility=0.02)
    participation = 0.1
    temp = 0.142 * 0.02 * np.sqrt(participation)
    perm = 2.5e-6 * participation
    expected = (temp + perm) * 10000.0
    assert result == pytest.approx(expected)


def test_almgren_chriss_impact_non_positive_is_zero():
    assert almgren_chriss_impact(trade_value=100, adv_20d=0, daily_volatility=0.02) == 0.0
    assert almgren_chriss_impact(trade_value=0, adv_20d=100, daily_volatility=0.02) == 0.0


def test_almgren_chriss_impact_larger_participation_larger_impact():
    small = almgren_chriss_impact(trade_value=10_000, adv_20d=1_000_000, daily_volatility=0.02)
    large = almgren_chriss_impact(trade_value=500_000, adv_20d=1_000_000, daily_volatility=0.02)
    assert large > small


def test_turnover_cost_no_change_is_zero():
    w = pd.Series({"a": 0.5, "b": 0.5})
    prices = pd.Series({"a": 10.0, "b": 20.0})
    adv = pd.Series({"a": 1_000_000.0, "b": 1_000_000.0})
    vol = pd.Series({"a": 0.02, "b": 0.02})
    result = turnover_cost(w, w, prices, adv, vol, aum=1_000_000)
    assert result == 0.0


def test_turnover_cost_hand_computed_fixed_cost_only_when_adv_missing():
    w_before = pd.Series({"a": 0.0})
    w_after = pd.Series({"a": 0.1})
    prices = pd.Series({"a": 10.0})
    adv = pd.Series({"a": 0.0})
    vol = pd.Series({"a": 0.02})
    aum = 1_000_000.0
    result = turnover_cost(
        w_before, w_after, prices, adv, vol, aum, commission_bps=3.0, stamp_duty_bps=5.0
    )
    trade_value = 0.1 * aum
    fixed_cost = 3.0 / 10000.0  # buy: commission only, no stamp duty
    expected = trade_value / aum * 10000 * fixed_cost
    assert result == pytest.approx(expected)


def test_turnover_cost_includes_almgren_chriss_when_adv_present():
    w_before = pd.Series({"a": 0.0})
    w_after = pd.Series({"a": 0.1})
    prices = pd.Series({"a": 10.0})
    adv = pd.Series({"a": 1_000_000.0})
    vol = pd.Series({"a": 0.02})
    aum = 1_000_000.0
    with_adv = turnover_cost(w_before, w_after, prices, adv, vol, aum)
    without_adv = turnover_cost(w_before, w_after, prices, pd.Series({"a": 0.0}), vol, aum)
    assert with_adv > without_adv


def test_turnover_cost_symbol_only_in_one_side():
    w_before = pd.Series({"a": 0.5})
    w_after = pd.Series({"b": 0.5})
    prices = pd.Series({"a": 10.0, "b": 10.0})
    adv = pd.Series({"a": 1_000_000.0, "b": 1_000_000.0})
    vol = pd.Series({"a": 0.02, "b": 0.02})
    result = turnover_cost(w_before, w_after, prices, adv, vol, aum=1_000_000)
    assert result > 0


def test_tiered_slippage_hand_computed():
    tiers = [(0.9, 15.0), (0.7, 25.0), (0.5, 35.0), (0.3, 50.0)]
    percentiles = np.array([0.95, 0.75, 0.55, 0.35, 0.1])
    result = tiered_slippage(percentiles, tiers=tiers, default_bps=80.0)
    np.testing.assert_allclose(result, [15.0, 25.0, 35.0, 50.0, 80.0])


def test_tiered_slippage_order_independent():
    tiers_sorted = [(0.3, 50.0), (0.5, 35.0), (0.7, 25.0), (0.9, 15.0)]
    tiers_shuffled = [(0.9, 15.0), (0.3, 50.0), (0.7, 25.0), (0.5, 35.0)]
    percentiles = np.array([0.95, 0.6, 0.2])
    a = tiered_slippage(percentiles, tiers=tiers_sorted, default_bps=80.0)
    b = tiered_slippage(percentiles, tiers=tiers_shuffled, default_bps=80.0)
    np.testing.assert_allclose(a, b)


def test_tiered_slippage_exact_threshold_boundary_included():
    result = tiered_slippage(np.array([0.9]), tiers=[(0.9, 15.0)], default_bps=80.0)
    np.testing.assert_allclose(result, [15.0])


def test_estimate_capacity_first_scenario_already_below_threshold():
    result = estimate_capacity(
        baseline_sharpe=1.0, aum_scenarios=[1e6, 2e6], sharpe_decay=[0.5, 0.3], max_decay_pct=0.3
    )
    assert result == pytest.approx(1e6)


def test_estimate_capacity_interpolates():
    result = estimate_capacity(
        baseline_sharpe=1.0, aum_scenarios=[1e6, 2e6], sharpe_decay=[1.0, 0.5], max_decay_pct=0.3
    )
    # threshold = 0.7; interpolate between (1e6, 1.0) and (2e6, 0.5)
    threshold = 0.7
    ratio = (threshold - 0.5) / (1.0 - 0.5)
    expected = 1e6 + ratio * (2e6 - 1e6)
    assert result == pytest.approx(expected)


def test_estimate_capacity_no_breach_returns_none():
    result = estimate_capacity(
        baseline_sharpe=1.0, aum_scenarios=[1e6, 2e6], sharpe_decay=[0.9, 0.85], max_decay_pct=0.3
    )
    assert result is None
