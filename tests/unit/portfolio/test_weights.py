from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.weights import equal_weight, inverse_volatility_weights


def test_equal_weight_hand_computed():
    w = equal_weight(4)
    np.testing.assert_allclose(w, [0.25, 0.25, 0.25, 0.25])


def test_equal_weight_sums_to_one():
    for n in (1, 2, 5, 100):
        assert equal_weight(n).sum() == pytest.approx(1.0)


def test_equal_weight_rejects_non_positive():
    with pytest.raises(ValueError):
        equal_weight(0)
    with pytest.raises(ValueError):
        equal_weight(-3)


def test_inverse_volatility_weights_hand_computed():
    vols = np.array([1.0, 2.0, 4.0])
    w = inverse_volatility_weights(vols)
    inv = np.array([1.0, 0.5, 0.25])
    expected = inv / inv.sum()
    np.testing.assert_allclose(w, expected)


def test_inverse_volatility_weights_sums_to_one():
    vols = np.array([0.1, 0.2, 0.3, 0.5])
    assert inverse_volatility_weights(vols).sum() == pytest.approx(1.0)


def test_inverse_volatility_weights_equal_vols_gives_equal_weight():
    vols = np.full(5, 0.2)
    w = inverse_volatility_weights(vols)
    np.testing.assert_allclose(w, equal_weight(5))


def test_inverse_volatility_weights_lower_vol_gets_higher_weight():
    vols = np.array([1.0, 10.0])
    w = inverse_volatility_weights(vols)
    assert w[0] > w[1]


def test_inverse_volatility_weights_non_positive_vol_treated_as_one():
    vols = np.array([0.0, -1.0, 1.0])
    w = inverse_volatility_weights(vols)
    np.testing.assert_allclose(w[0], w[2])
    np.testing.assert_allclose(w[1], w[2])


def test_inverse_volatility_weights_nan_vol_raises():
    with pytest.raises(ValueError, match="finite"):
        inverse_volatility_weights(np.array([1.0, np.nan]))
