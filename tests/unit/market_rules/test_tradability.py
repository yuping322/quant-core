from __future__ import annotations

import numpy as np

from quant_core.market_rules.tradability import is_buyable, is_sellable, tradable_mask


def test_is_buyable_blocked_at_limit_up():
    result = is_buyable(np.array([10.0, 9.98]), up_limit=np.array([10.0, 10.0]))
    assert list(result) == [False, True]


def test_is_buyable_tolerance_band():
    # 10.0 * (1 - 0.001) = 9.99 -> 9.995 is within tolerance of the limit, still blocked
    result = is_buyable(np.array([9.995, 9.9]), up_limit=np.array([10.0, 10.0]), tolerance=0.001)
    assert list(result) == [False, True]


def test_is_buyable_blocked_when_suspended():
    result = is_buyable(np.array([10.0, 10.0]), volume=np.array([0.0, 100.0]))
    assert list(result) == [False, True]


def test_is_buyable_missing_up_limit_does_not_block():
    result = is_buyable(np.array([10.0]), up_limit=None)
    assert list(result) == [True]


def test_is_buyable_nan_up_limit_does_not_block_that_row():
    result = is_buyable(np.array([10.0, 10.0]), up_limit=np.array([np.nan, 10.0]))
    assert list(result) == [True, False]


def test_is_buyable_block_flags_disable_checks():
    result = is_buyable(np.array([10.0]), up_limit=np.array([10.0]), block_limit_up=False)
    assert list(result) == [True]


def test_is_buyable_nan_close_is_not_buyable():
    result = is_buyable(np.array([np.nan]))
    assert list(result) == [False]


def test_is_buyable_accepts_explicit_price_keyword():
    assert list(is_buyable(price=np.array([10.0]), up_limit=np.array([20.0]))) == [True]


def test_is_sellable_blocked_at_limit_down():
    result = is_sellable(np.array([5.0, 5.02]), down_limit=np.array([5.0, 5.0]))
    assert list(result) == [False, True]


def test_is_buyable_and_is_sellable_asymmetric_at_price_limits():
    close = np.array([10.0, 5.0])
    buyable = is_buyable(close, up_limit=np.array([10.0, 20.0]))
    sellable = is_sellable(close, down_limit=np.array([1.0, 5.0]))
    assert list(buyable) == [False, True]
    assert list(sellable) == [True, False]


def test_is_sellable_blocked_when_suspended():
    result = is_sellable(np.array([5.0, 5.0]), volume=np.array([0.0, 10.0]))
    assert list(result) == [False, True]


def test_tradable_mask_dispatches_by_side():
    close = np.array([10.0])
    long_result = tradable_mask(close, side="long", up_limit=np.array([10.0]))
    short_result = tradable_mask(close, side="short", down_limit=np.array([10.0]))
    assert list(long_result) == [False]  # at up_limit -> not buyable
    assert list(short_result) == [False]  # at down_limit -> not sellable


def test_tradable_mask_case_insensitive_side():
    close = np.array([10.0])
    result = tradable_mask(close, side="LONG", up_limit=np.array([20.0]))
    assert list(result) == [True]


def test_tradable_mask_rejects_unknown_side():
    import pytest

    with pytest.raises(ValueError):
        tradable_mask(np.array([1.0]), side="sideways")
