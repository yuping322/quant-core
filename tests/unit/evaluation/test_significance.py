from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.significance import (
    benjamini_hochberg,
    deflated_sharpe_ratio,
    ic_significance,
    newey_west_tstat,
    probability_of_backtest_overfitting,
    split_bootstrap_overfit_probability,
)


def test_ic_significance_short_series_returns_default():
    assert ic_significance(pd.Series([0.1])) == (0.0, 1.0)


def test_ic_significance_strongly_positive_is_significant(rng):
    ic_series = pd.Series(rng.normal(0.1, 0.02, size=100))
    t_stat, p_value = ic_significance(ic_series)
    assert t_stat > 0
    assert p_value < 0.01


def test_ic_significance_zero_mean_is_not_significant(rng):
    ic_series = pd.Series(rng.normal(0.0, 0.1, size=200))
    _t_stat, p_value = ic_significance(ic_series)
    assert p_value > 0.05  # not guaranteed but overwhelmingly likely at this n/effect size


def test_newey_west_matches_plain_ttest_when_no_autocorrelation(rng):
    ic_series = pd.Series(rng.normal(0.05, 0.1, size=300))
    t_plain, _p_plain = ic_significance(ic_series)
    t_nw, _p_nw = newey_west_tstat(ic_series)
    # HAC correction should be close to the plain test absent autocorrelation
    assert t_nw == pytest.approx(t_plain, rel=0.3)


def test_newey_west_short_series_returns_default():
    assert newey_west_tstat(pd.Series([0.1])) == (0.0, 1.0)


def test_deflated_sharpe_rejects_short_series():
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(np.array([0.1, 0.2]), n_trials=1)


def test_deflated_sharpe_more_trials_deflates_significance(rng):
    values = rng.normal(0.001, 0.01, size=200)
    z_1, _ = deflated_sharpe_ratio(values, n_trials=1)
    z_many, _ = deflated_sharpe_ratio(values, n_trials=1000)
    assert z_many < z_1


def test_deflated_sharpe_probability_matches_reported_z(rng):
    from quant_core.evaluation._stats import normal_cdf

    z_score, probability = deflated_sharpe_ratio(
        rng.standard_t(df=5, size=500) * 0.01 + 0.001,
        n_trials=20,
    )
    assert probability == pytest.approx(normal_cdf(z_score))


def test_pbo_rejects_single_strategy():
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(pd.DataFrame({"only": np.arange(8.0)}), n_partitions=4)


def test_pbo_bounded_0_1(rng):
    performance = pd.DataFrame(rng.normal(0.02, 0.05, size=(80, 5)))
    result = probability_of_backtest_overfitting(performance, n_partitions=8)
    assert 0.0 <= result["pbo"] <= 1.0
    assert result["n_combinations"] == 70
    assert len(result["logits"]) == 70


def test_pbo_stable_winner_has_zero_overfit_probability():
    performance = pd.DataFrame({"stable": np.ones(8), "inferior": np.zeros(8)})
    result = probability_of_backtest_overfitting(performance, n_partitions=4, metric="mean")
    assert result["pbo"] == 0.0
    assert (result["selected_strategy_positions"] == 0).all()


def test_pbo_identical_strategy_columns_is_degenerate_pbo_one():
    """See probability_of_backtest_overfitting docstring Notes: tied ranks -> logit <= 0."""
    col = np.linspace(0.01, 0.08, 8)
    performance = pd.DataFrame({"a": col, "b": col})
    result = probability_of_backtest_overfitting(performance, n_partitions=4, metric="mean")
    assert result["pbo"] == 1.0


def test_ic_significance_matches_t_cdf_two_sided_convention():
    """Cross-check: same (t_stat, p_value) contract documented on ic_significance."""
    ic_series = pd.Series([0.1, 0.12, 0.11, 0.09, 0.10, 0.11])
    t_stat, p_value = ic_significance(ic_series)
    from quant_core.evaluation._stats import t_cdf

    n = len(ic_series)
    assert p_value == pytest.approx(float(2.0 * (1.0 - t_cdf(abs(t_stat), df=n - 1))))


def test_legacy_split_bootstrap_is_explicitly_named(rng):
    series = pd.Series(rng.normal(0.02, 0.05, size=100))
    result = split_bootstrap_overfit_probability(series, n_bootstrap=50, rng=rng)
    assert 0.0 <= result["probability"] <= 1.0


def test_split_bootstrap_returns_half_probability_when_too_few_values():
    result = split_bootstrap_overfit_probability(
        pd.Series([0.1] * 10), n_bootstrap=10, rng=np.random.default_rng(0)
    )
    assert result["probability"] == 0.5
    assert "error" in result


def test_split_bootstrap_returns_half_when_split_segments_too_small(rng):
    series = pd.Series(np.concatenate([np.full(3, 0.05), np.full(27, 0.01)]))
    result = split_bootstrap_overfit_probability(
        series, n_bootstrap=20, rng=rng, oos_ratio=0.9
    )
    assert result["probability"] == 0.5
    assert "split too small" in result["error"]


def test_split_bootstrap_requires_rng():
    with pytest.raises(TypeError):
        split_bootstrap_overfit_probability(pd.Series([0.1] * 40))


def test_benjamini_hochberg_all_significant():
    result = benjamini_hochberg(np.array([0.001, 0.002, 0.003]), alpha=0.1)
    assert result["n_significant"] == 3
    assert result["rejected"].all()


def test_benjamini_hochberg_none_significant():
    result = benjamini_hochberg(np.array([0.5, 0.6, 0.9]), alpha=0.1)
    assert result["n_significant"] == 0


def test_benjamini_hochberg_empty_input():
    result = benjamini_hochberg(np.array([]))
    assert result["n_significant"] == 0


def test_benjamini_hochberg_adjusted_p_values_are_monotone():
    p = np.array([0.01, 0.04, 0.041])
    result = benjamini_hochberg(p, alpha=0.1)
    order = np.argsort(p)
    adjusted_sorted = result["adjusted_p_values"][order]
    np.testing.assert_allclose(adjusted_sorted, [0.03, 0.041, 0.041])
    assert np.all(np.diff(adjusted_sorted) >= 0)
