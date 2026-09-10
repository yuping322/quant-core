from __future__ import annotations

import numpy as np
import pytest

from quant_core.execution.sizing import (
    filter_minimum_notional,
    round_lots,
    target_quantities,
    trade_deltas,
)


def test_target_quantities_hand_computed():
    weights = np.array([0.5, 0.5])
    prices = np.array([10.0, 20.0])
    result = target_quantities(weights, 1000.0, prices)
    np.testing.assert_allclose(result, [50.0, 25.0])


def test_target_quantities_with_multipliers():
    weights = np.array([1.0])
    prices = np.array([100.0])
    multipliers = np.array([10.0])  # e.g. a futures contract multiplier
    result = target_quantities(weights, 10000.0, prices, multipliers=multipliers)
    np.testing.assert_allclose(result, [10.0])


def test_target_quantities_default_multiplier_is_one():
    weights = np.array([1.0])
    prices = np.array([50.0])
    with_default = target_quantities(weights, 500.0, prices)
    with_explicit = target_quantities(weights, 500.0, prices, multipliers=np.array([1.0]))
    np.testing.assert_allclose(with_default, with_explicit)


def test_target_quantities_rejects_non_positive_price():
    with pytest.raises(ValueError):
        target_quantities(np.array([1.0]), 100.0, np.array([0.0]))
    with pytest.raises(ValueError):
        target_quantities(np.array([1.0]), 100.0, np.array([-5.0]))


def test_target_quantities_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        target_quantities(np.array([0.5, 0.5]), 100.0, np.array([10.0]))
    with pytest.raises(ValueError):
        target_quantities(np.array([0.5]), 100.0, np.array([10.0]), multipliers=np.array([1.0, 2.0]))


def test_trade_deltas_hand_computed():
    current = np.array([10.0, -5.0])
    target = np.array([15.0, 0.0])
    np.testing.assert_allclose(trade_deltas(current, target), [5.0, 5.0])


def test_trade_deltas_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        trade_deltas(np.array([1.0]), np.array([1.0, 2.0]))


def test_round_lots_toward_zero_default_never_increases_magnitude():
    quantities = np.array([105.0, -105.0, 99.0, -99.0])
    result = round_lots(quantities, 100.0)
    np.testing.assert_allclose(result, [100.0, -100.0, 0.0, 0.0])
    assert np.all(np.abs(result) <= np.abs(quantities))


def test_round_lots_nearest():
    result = round_lots(np.array([149.0, 151.0]), 100.0, method="nearest")
    np.testing.assert_allclose(result, [100.0, 200.0])


def test_round_lots_away_from_zero():
    result = round_lots(np.array([1.0, -1.0]), 100.0, method="away_from_zero")
    np.testing.assert_allclose(result, [100.0, -100.0])


def test_round_lots_scalar_lot_size_broadcasts():
    result = round_lots(np.array([250.0, 340.0]), 100.0)
    np.testing.assert_allclose(result, [200.0, 300.0])


def test_round_lots_array_lot_sizes():
    result = round_lots(np.array([250.0, 34.0]), np.array([100.0, 10.0]))
    np.testing.assert_allclose(result, [200.0, 30.0])


def test_round_lots_rejects_non_positive_lot_size():
    with pytest.raises(ValueError):
        round_lots(np.array([100.0]), 0.0)


def test_round_lots_rejects_unknown_method():
    with pytest.raises(ValueError):
        round_lots(np.array([100.0]), 10.0, method="bogus")


def test_filter_minimum_notional_hand_computed():
    trades = np.array([1.0, 100.0, -1.0])
    prices = np.array([5.0, 5.0, 5.0])
    result = filter_minimum_notional(trades, prices, minimum=10.0)
    np.testing.assert_allclose(result, [0.0, 100.0, 0.0])


def test_filter_minimum_notional_boundary_is_exclusive():
    trades = np.array([2.0])
    prices = np.array([5.0])  # notional exactly 10.0
    result = filter_minimum_notional(trades, prices, minimum=10.0)
    np.testing.assert_allclose(result, [2.0])  # not < minimum, so kept


def test_filter_minimum_notional_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        filter_minimum_notional(np.array([1.0, 2.0]), np.array([1.0]), minimum=1.0)


def test_target_quantities_rejects_nan_equity():
    with pytest.raises(ValueError):
        target_quantities(np.array([0.5, 0.5]), float("nan"), np.array([100.0, 50.0]))


def test_round_lots_rejects_nan_lot_size():
    with pytest.raises(ValueError):
        round_lots(np.array([100.0]), float("nan"))


def test_filter_minimum_notional_rejects_negative_minimum():
    with pytest.raises(ValueError):
        filter_minimum_notional(np.array([10.0]), np.array([5.0]), minimum=-1.0)
