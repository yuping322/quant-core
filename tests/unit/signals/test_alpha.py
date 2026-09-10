from __future__ import annotations

import pytest

from quant_core._results import AlphaOutput
from quant_core.signals.alpha import combine_alpha_outputs


def _alpha(score, direction, confidence):
    return AlphaOutput(
        score=score,
        direction=direction,
        horizon=5,
        confidence=confidence,
        known_at=0,
        valid_until=5,
    )


def test_combine_alpha_outputs_hand_computed():
    outputs = [_alpha(1.0, 1, 0.5), _alpha(2.0, -1, 0.5)]
    # (0.5*1*1 + 0.5*2*-1) / (0.5+0.5) = (0.5 - 1.0) / 1.0 = -0.5
    assert combine_alpha_outputs(outputs) == pytest.approx(-0.5)


def test_combine_alpha_outputs_zero_confidence_excluded():
    outputs = [_alpha(100.0, 1, 0.0), _alpha(1.0, 1, 1.0)]
    assert combine_alpha_outputs(outputs) == pytest.approx(1.0)


def test_combine_alpha_outputs_empty_is_zero():
    assert combine_alpha_outputs([]) == 0.0


def test_combine_alpha_outputs_all_zero_confidence_is_zero():
    outputs = [_alpha(5.0, 1, 0.0)]
    assert combine_alpha_outputs(outputs) == 0.0


def test_combine_alpha_outputs_rejects_bad_confidence():
    with pytest.raises(ValueError):
        combine_alpha_outputs([_alpha(1.0, 1, 1.5)])
    with pytest.raises(ValueError):
        combine_alpha_outputs([_alpha(1.0, 1, -0.1)])


def test_alpha_output_is_exported_from_signals_package():
    from quant_core.signals import AlphaOutput as PublicAlphaOutput

    assert PublicAlphaOutput is AlphaOutput


def test_alpha_output_rejects_bad_direction():
    with pytest.raises(ValueError):
        AlphaOutput(score=1.0, direction=2, horizon=5, confidence=0.5, known_at=0, valid_until=5)


def test_alpha_output_rejects_negative_horizon():
    with pytest.raises(ValueError):
        AlphaOutput(score=1.0, direction=1, horizon=-1, confidence=0.5, known_at=0, valid_until=5)


def test_alpha_output_rejects_bad_confidence():
    with pytest.raises(ValueError):
        AlphaOutput(score=1.0, direction=1, horizon=5, confidence=1.5, known_at=0, valid_until=5)


def test_alpha_output_rejects_valid_until_before_known_at():
    with pytest.raises(ValueError):
        AlphaOutput(score=1.0, direction=1, horizon=5, confidence=0.5, known_at=10, valid_until=5)


def test_alpha_output_rejects_fractional_horizon():
    with pytest.raises(ValueError):
        AlphaOutput(score=1.0, direction=1, horizon=1.5, confidence=0.5, known_at=0, valid_until=5)


def test_alpha_output_rejects_nan_horizon():
    with pytest.raises(ValueError):
        AlphaOutput(
            score=1.0, direction=1, horizon=float("nan"), confidence=0.5, known_at=0, valid_until=5
        )


def test_alpha_output_accepts_valid_until_equal_to_known_at():
    output = AlphaOutput(
        score=1.0, direction=1, horizon=0, confidence=0.5, known_at=5, valid_until=5
    )
    assert output.valid_until == output.known_at
