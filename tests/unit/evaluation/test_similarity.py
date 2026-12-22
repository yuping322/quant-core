from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.similarity import (
    effective_dimension,
    effective_number_of_bets,
    greedy_correlation_dedup,
    redundant_pairs,
)


def test_effective_dimension_identity_matrix_is_full_rank():
    corr = np.eye(5)
    assert effective_dimension(corr) == pytest.approx(5.0)


def test_effective_dimension_all_ones_is_one():
    corr = np.ones((4, 4))
    assert effective_dimension(corr) == pytest.approx(1.0, abs=1e-6)


def test_effective_dimension_between_bounds_for_partial_correlation():
    corr = np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    result = effective_dimension(corr)
    assert 1.0 < result < 3.0


def test_effective_dimension_rejects_non_square():
    with pytest.raises(ValueError):
        effective_dimension(np.ones((3, 4)))


def test_effective_dimension_rejects_non_2d():
    with pytest.raises(ValueError):
        effective_dimension(np.ones(4))


def test_effective_dimension_rejects_nan():
    corr = np.eye(3)
    corr[0, 1] = np.nan
    with pytest.raises(ValueError):
        effective_dimension(corr)


def test_effective_number_of_bets_identity_matrix_is_full_rank():
    corr = np.eye(4)
    assert effective_number_of_bets(corr) == pytest.approx(4.0, abs=1e-6)


def test_effective_number_of_bets_all_ones_is_one():
    corr = np.ones((4, 4))
    assert effective_number_of_bets(corr) == pytest.approx(1.0, abs=1e-6)


def test_effective_number_of_bets_rejects_non_square():
    with pytest.raises(ValueError):
        effective_number_of_bets(np.ones((2, 3)))


def test_effective_number_of_bets_rejects_nan():
    corr = np.eye(3)
    corr[1, 0] = np.nan
    with pytest.raises(ValueError):
        effective_number_of_bets(corr)


def test_effective_dimension_and_effective_number_of_bets_differ_on_partial_correlation():
    corr = np.array([[1.0, 0.3, 0.6], [0.3, 1.0, 0.2], [0.6, 0.2, 1.0]])
    a = effective_dimension(corr)
    b = effective_number_of_bets(corr)
    assert a != pytest.approx(b, rel=1e-6)


def test_redundant_pairs_hand_computed():
    corr = np.array(
        [
            [1.0, 0.9, 0.1],
            [0.9, 1.0, 0.85],
            [0.1, 0.85, 1.0],
        ]
    )
    labels = ["a", "b", "c"]
    result = redundant_pairs(corr, labels, threshold=0.8)
    assert result == [("a", "b", 0.9), ("b", "c", 0.85)]


def test_redundant_pairs_negative_correlation_flagged_by_absolute_value():
    corr = np.array([[1.0, -0.95], [-0.95, 1.0]])
    result = redundant_pairs(corr, ["x", "y"], threshold=0.8)
    assert result == [("x", "y", -0.95)]


def test_redundant_pairs_empty_below_threshold():
    corr = np.eye(3)
    assert redundant_pairs(corr, ["a", "b", "c"], threshold=0.5) == []


def test_redundant_pairs_skips_nan():
    corr = np.array([[1.0, np.nan], [np.nan, 1.0]])
    assert redundant_pairs(corr, ["a", "b"], threshold=0.5) == []


def _series(values, seed=0):
    dates = pd.bdate_range("2024-01-02", periods=len(values))
    return pd.Series(values, index=dates)


def test_greedy_correlation_dedup_keeps_uncorrelated_series():
    rng = np.random.default_rng(1)
    series = {
        "a": _series(rng.normal(size=50)),
        "b": _series(rng.normal(size=50)),
    }
    selected, redundant = greedy_correlation_dedup(
        ["a", "b"], series, threshold=0.9, min_observations=10
    )
    assert selected == ["a", "b"]
    assert redundant == {}


def test_greedy_correlation_dedup_drops_highly_correlated_series():
    base = np.linspace(0, 1, 50)
    series = {
        "a": _series(base),
        "b": _series(base + 1e-6),
    }
    selected, redundant = greedy_correlation_dedup(
        ["a", "b"], series, threshold=0.9, min_observations=10
    )
    assert selected == ["a"]
    assert redundant["b"]["correlated_with"] == "a"
    assert redundant["b"]["correlation"] == pytest.approx(1.0, abs=1e-3)


def test_greedy_correlation_dedup_negative_correlation_not_flagged():
    base = np.linspace(0, 1, 50)
    series = {"a": _series(base), "b": _series(-base)}
    selected, redundant = greedy_correlation_dedup(
        ["a", "b"], series, threshold=0.9, min_observations=10
    )
    assert selected == ["a", "b"]
    assert redundant == {}


def test_greedy_correlation_dedup_missing_series_kept():
    series = {"a": _series(np.linspace(0, 1, 30))}
    selected, redundant = greedy_correlation_dedup(
        ["a", "b"], series, threshold=0.9, min_observations=10
    )
    assert selected == ["a", "b"]
    assert redundant == {}


def test_greedy_correlation_dedup_below_min_observations_kept():
    series = {"a": _series(np.linspace(0, 1, 5)), "b": _series(np.linspace(0, 1, 5))}
    selected, redundant = greedy_correlation_dedup(
        ["a", "b"], series, threshold=0.5, min_observations=10
    )
    assert selected == ["a", "b"]
    assert redundant == {}


def test_greedy_correlation_dedup_preserves_relative_order():
    base = np.linspace(0, 1, 50)
    series = {"a": _series(base), "b": _series(base * 2), "c": _series(-base)}
    selected, _ = greedy_correlation_dedup(
        ["a", "b", "c"], series, threshold=0.9, min_observations=10
    )
    assert selected == ["a", "c"]
