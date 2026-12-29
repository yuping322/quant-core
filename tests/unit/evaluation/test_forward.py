import pandas as pd
import pytest

from quant_core.evaluation import forward_returns


def test_forward_returns_defaults_to_next_observation() -> None:
    prices = pd.Series([100.0, 120.0, 90.0, 99.0], index=[1, 3, 4, 8])
    expected = pd.Series([90 / 120 - 1, 99 / 90 - 1, None, None], index=prices.index)

    pd.testing.assert_series_equal(forward_returns(prices, periods=1), expected)
    pd.testing.assert_series_equal(forward_returns(prices, periods=1, entry_shift=1), expected)


def test_forward_returns_entry_shift_zero_uses_same_bar_entry() -> None:
    prices = pd.Series([100.0, 110.0, 121.0], index=pd.RangeIndex(3))
    result = forward_returns(prices, periods=1, entry_shift=0)
    assert result.iloc[0] == pytest.approx(0.1)
    assert result.iloc[1] == pytest.approx(0.1)
    assert pd.isna(result.iloc[-1])


def test_forward_returns_two_periods_after_delayed_entry() -> None:
    prices = pd.Series([100.0, 110.0, 120.0, 90.0, 96.0, 135.0])
    result = forward_returns(prices, periods=2, entry_shift=2)
    expected = pd.Series([96 / 120 - 1, 135 / 90 - 1, None, None, None, None])
    pd.testing.assert_series_equal(result, expected)


def test_forward_returns_supports_wide_panels() -> None:
    prices = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [2.0, 2.0, 1.0]})
    result = forward_returns(prices, periods=1, entry_shift=0)
    assert result.loc[0, "a"] == pytest.approx(1.0)
    assert result.loc[0, "b"] == pytest.approx(0.0)


def test_forward_returns_rejects_invalid_horizon() -> None:
    with pytest.raises(ValueError):
        forward_returns(pd.Series([1.0, 2.0]), periods=0)


@pytest.mark.parametrize("periods", [-1, 1.5, float("nan")])
def test_forward_returns_rejects_non_positive_integer_periods(periods) -> None:
    with pytest.raises((ValueError, TypeError)):
        forward_returns(pd.Series([1.0, 2.0, 3.0]), periods=periods)


@pytest.mark.parametrize("bad_shift", [-1, 1.5, True])
def test_forward_returns_rejects_invalid_entry_shift(bad_shift) -> None:
    with pytest.raises((ValueError, TypeError)):
        forward_returns(pd.Series([1.0, 2.0, 3.0]), periods=1, entry_shift=bad_shift)


@pytest.mark.parametrize("price", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_forward_returns_rejects_invalid_prices(price: float) -> None:
    with pytest.raises(ValueError, match="forward_returns: prices"):
        forward_returns(pd.Series([100.0, price, 110.0]), periods=1)
