from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.timeseries.universe import (
    adjust_for_dividends,
    adjust_for_splits,
    delisting_return,
    dynamic_universe_mask,
)


def test_dynamic_universe_mask_hand_computed():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    memberships = [("A", "2024-01-01", "2024-01-03"), ("B", "2024-01-03", None)]
    mask = dynamic_universe_mask(memberships, dates)
    assert list(mask["A"]) == [True, True, True, False, False]
    assert list(mask["B"]) == [False, False, True, True, True]


def test_dynamic_universe_mask_reentry():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    memberships = [("A", "2024-01-01", "2024-01-01"), ("A", "2024-01-04", "2024-01-05")]
    mask = dynamic_universe_mask(memberships, dates)
    assert list(mask["A"]) == [True, False, False, True, True]


def test_adjust_for_splits_hand_computed():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    prices = pd.Series([100.0, 102.0, 52.0, 53.0], index=idx)  # split 2:1 on day 3 (index[2])
    adjusted = adjust_for_splits(prices, {idx[2]: 2.0})
    # prices before the ex-date are divided by 2
    np.testing.assert_allclose(adjusted, [50.0, 51.0, 52.0, 53.0])


def test_adjust_for_splits_no_splits_is_passthrough():
    prices = pd.Series([1.0, 2.0])
    result = adjust_for_splits(prices, {})
    pd.testing.assert_series_equal(result, prices)


def test_adjust_for_splits_rejects_zero_ratio():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    prices = pd.Series([100.0, 50.0], index=idx)
    with pytest.raises(ValueError):
        adjust_for_splits(prices, {idx[1]: 0.0})


def test_adjust_for_splits_rejects_negative_ratio():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    prices = pd.Series([100.0, 50.0], index=idx)
    with pytest.raises(ValueError):
        adjust_for_splits(prices, {idx[1]: -2.0})


def test_adjust_for_splits_multiple_splits_compound():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.Series([100.0, 25.0, 12.5], index=idx)
    adjusted = adjust_for_splits(prices, {idx[1]: 2.0, idx[2]: 2.0})
    # day0 before both splits -> /4; day1 before second split only -> /2; day2 unadjusted
    np.testing.assert_allclose(adjusted, [25.0, 12.5, 12.5])


def test_adjust_for_dividends_hand_computed():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.Series([100.0, 99.0, 100.0], index=idx)  # $1 dividend ex-date on day2
    adjusted = adjust_for_dividends(prices, {idx[2]: 1.0})
    # factor = 1 - 1/99 applied to days before ex-date (days 0,1)
    factor = 1.0 - 1.0 / 99.0
    np.testing.assert_allclose(adjusted, [100.0 * factor, 99.0 * factor, 100.0])


def test_adjust_for_dividends_no_dividends_is_passthrough():
    prices = pd.Series([1.0, 2.0])
    result = adjust_for_dividends(prices, {})
    pd.testing.assert_series_equal(result, prices)


def test_adjust_for_dividends_rejects_dividend_gte_reference_price():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.Series([100.0, 99.0, 98.0], index=idx)
    with pytest.raises(ValueError, match="dividend"):
        adjust_for_dividends(prices, {idx[2]: 99.0})


def test_delisting_return_hand_computed():
    assert delisting_return(recovery_rate=0.0) == -1.0
    assert delisting_return(recovery_rate=0.3) == pytest.approx(-0.7)
    assert delisting_return(recovery_rate=1.0) == pytest.approx(0.0)


def test_delisting_return_rejects_negative_recovery():
    with pytest.raises(ValueError):
        delisting_return(recovery_rate=-0.1)
