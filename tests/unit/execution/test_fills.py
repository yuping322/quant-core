from __future__ import annotations

import pytest

from quant_core.execution.fills import fill_at_price, participation_fill


def test_fill_at_price_unlimited_liquidity_fills_fully():
    result = fill_at_price(10.0, 5.0)
    assert result.filled_quantity == pytest.approx(10.0)
    assert result.notional == pytest.approx(50.0)


def test_fill_at_price_clamped_by_available_quantity():
    result = fill_at_price(10.0, 5.0, available_quantity=4.0)
    assert result.filled_quantity == pytest.approx(4.0)
    assert result.notional == pytest.approx(20.0)


def test_fill_at_price_sell_side_preserves_sign():
    result = fill_at_price(-10.0, 5.0, available_quantity=4.0)
    assert result.filled_quantity == pytest.approx(-4.0)
    assert result.notional == pytest.approx(-20.0)


def test_fill_at_price_available_quantity_larger_than_order_fills_fully():
    result = fill_at_price(3.0, 5.0, available_quantity=100.0)
    assert result.filled_quantity == pytest.approx(3.0)


def test_fill_at_price_zero_quantity():
    result = fill_at_price(0.0, 5.0, available_quantity=10.0)
    assert result.filled_quantity == pytest.approx(0.0)
    assert result.notional == pytest.approx(0.0)


def test_fill_at_price_rejects_non_positive_price():
    with pytest.raises(ValueError):
        fill_at_price(1.0, 0.0)
    with pytest.raises(ValueError):
        fill_at_price(1.0, -5.0)


def test_fill_at_price_rejects_negative_available_quantity():
    with pytest.raises(ValueError):
        fill_at_price(1.0, 5.0, available_quantity=-1.0)


def test_participation_fill_clamped_by_rate():
    result = participation_fill(1000.0, bar_volume=10_000.0, participation_rate=0.1)
    assert result == pytest.approx(1000.0)  # exactly at the limit


def test_participation_fill_exceeds_limit():
    result = participation_fill(2000.0, bar_volume=10_000.0, participation_rate=0.1)
    assert result == pytest.approx(1000.0)


def test_participation_fill_sell_side_preserves_sign():
    result = participation_fill(-2000.0, bar_volume=10_000.0, participation_rate=0.1)
    assert result == pytest.approx(-1000.0)


def test_participation_fill_rejects_negative_volume():
    with pytest.raises(ValueError):
        participation_fill(1.0, bar_volume=-1.0, participation_rate=0.1)


def test_participation_fill_rejects_bad_rate():
    with pytest.raises(ValueError):
        participation_fill(1.0, bar_volume=100.0, participation_rate=0.0)
    with pytest.raises(ValueError):
        participation_fill(1.0, bar_volume=100.0, participation_rate=1.5)


def test_fill_at_price_rejects_nan_price():
    with pytest.raises(ValueError):
        fill_at_price(10.0, float("nan"))


def test_fill_at_price_rejects_nan_available_quantity():
    with pytest.raises(ValueError):
        fill_at_price(10.0, 100.0, available_quantity=float("nan"))


def test_participation_fill_rejects_nan_or_inf_volume():
    with pytest.raises(ValueError):
        participation_fill(10.0, bar_volume=float("nan"), participation_rate=0.1)
    with pytest.raises(ValueError):
        participation_fill(10.0, bar_volume=float("inf"), participation_rate=0.1)
