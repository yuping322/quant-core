from __future__ import annotations

import numpy as np
import pytest

from quant_core.portfolio.scaling import volatility_target_weights


def test_volatility_target_weights_hand_computed():
    weights = np.array([1.0, 0.0])
    sigma = np.array([[0.04, 0.0], [0.0, 0.09]])  # current vol = 0.2
    result = volatility_target_weights(weights, sigma, target_volatility=0.1)
    np.testing.assert_allclose(result, [0.5, 0.0])
    new_vol = np.sqrt(result @ sigma @ result)
    assert new_vol == pytest.approx(0.1)


def test_volatility_target_weights_scales_up():
    weights = np.array([0.5, 0.5])
    sigma = np.eye(2) * 0.01  # vol = sqrt(0.5^2*0.01 + 0.5^2*0.01) = 0.0707..
    result = volatility_target_weights(weights, sigma, target_volatility=0.2)
    new_vol = np.sqrt(result @ sigma @ result)
    assert new_vol == pytest.approx(0.2)


def test_volatility_target_weights_respects_max_leverage():
    weights = np.array([1.0])
    sigma = np.array([[0.0001]])  # tiny vol -> huge scale needed
    result = volatility_target_weights(weights, sigma, target_volatility=1.0, max_leverage=2.0)
    np.testing.assert_allclose(result, [2.0])


def test_volatility_target_weights_rejects_non_positive_target():
    with pytest.raises(ValueError):
        volatility_target_weights(np.array([1.0]), np.array([[1.0]]), target_volatility=0.0)


def test_volatility_target_weights_rejects_zero_current_volatility():
    weights = np.array([0.0, 0.0])
    sigma = np.eye(2)
    with pytest.raises(ValueError):
        volatility_target_weights(weights, sigma, target_volatility=0.1)


def test_volatility_target_weights_rejects_negative_max_leverage():
    # A negative max_leverage must never flip the sign of every weight
    # (min(positive_scale, negative_cap) would otherwise silently turn a
    # long portfolio short).
    weights = np.array([1.0, 0.0])
    sigma = np.array([[0.04, 0.0], [0.0, 0.09]])
    with pytest.raises(ValueError):
        volatility_target_weights(weights, sigma, target_volatility=0.1, max_leverage=-2.0)


def test_volatility_target_weights_rejects_zero_max_leverage():
    weights = np.array([1.0, 0.0])
    sigma = np.array([[0.04, 0.0], [0.0, 0.09]])
    with pytest.raises(ValueError):
        volatility_target_weights(weights, sigma, target_volatility=0.1, max_leverage=0.0)


def test_volatility_target_weights_rejects_nan_covariance():
    weights = np.array([0.5, 0.5])
    sigma = np.array([[np.nan, 0.0], [0.0, 0.01]])
    with pytest.raises(ValueError):
        volatility_target_weights(weights, sigma, target_volatility=0.1)
