from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.backtest.vectorized import backtest_weights, rebalance_backtest


def test_backtest_weights_lag_1_no_lookahead():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    weights = pd.DataFrame({"A": [1.0, 1.0, 0.0, 0.0], "B": [0.0, 0.0, 1.0, 1.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, 0.2, 0.3, 0.4], "B": [0.5, 0.6, 0.7, 0.8]}, index=idx)
    result = backtest_weights(weights, returns, lag=1)
    # period 0: no prior weight -> shifted is 0 -> gross return 0
    assert result.gross_returns.iloc[0] == pytest.approx(0.0)
    # period 1: uses period-0 weight (A=1) applied to period-1 return (A=0.2)
    assert result.gross_returns.iloc[1] == pytest.approx(0.2)
    # period 2: uses period-1 weight (A=1) applied to period-2 return (A=0.3)
    assert result.gross_returns.iloc[2] == pytest.approx(0.3)
    # period 3: uses period-2 weight (B=1) applied to period-3 return (B=0.8)
    assert result.gross_returns.iloc[3] == pytest.approx(0.8)


def test_backtest_weights_lag_0_is_immediate():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    weights = pd.DataFrame({"A": [1.0, 0.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, 0.2]}, index=idx)
    result = backtest_weights(weights, returns, lag=0)
    assert result.gross_returns.iloc[0] == pytest.approx(0.1)
    assert result.gross_returns.iloc[1] == pytest.approx(0.0)


def test_backtest_weights_turnover_hand_computed():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    weights = pd.DataFrame({"A": [1.0, 0.5, 0.5], "B": [0.0, 0.5, 0.5]}, index=idx)
    returns = pd.DataFrame({"A": [0.0, 0.0, 0.0], "B": [0.0, 0.0, 0.0]}, index=idx)
    result = backtest_weights(weights, returns, lag=0)
    # period 0: no prior period to diff against (matches
    # evaluation.performance.turnover's own convention of dropping the
    # first, undefined row rather than diffing from an assumed zero).
    assert result.turnover.iloc[0] == pytest.approx(0.0)
    # period 1: diff [0.5-1, 0.5-0] = [-0.5, 0.5] -> abs sum 1.0 / 2 = 0.5
    assert result.turnover.iloc[1] == pytest.approx(0.5)
    # period 2: no change -> turnover 0
    assert result.turnover.iloc[2] == pytest.approx(0.0)


def test_backtest_weights_applies_cost_model():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    weights = pd.DataFrame({"A": [1.0, 1.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, 0.1]}, index=idx)

    def flat_cost(turnover):
        return turnover * 0.01

    result = backtest_weights(weights, returns, lag=0, cost_model=flat_cost)
    expected_costs = result.turnover * 0.01
    pd.testing.assert_series_equal(
        result.net_returns, result.gross_returns - expected_costs, check_names=False
    )


def test_backtest_weights_nav_is_cumulative_nav_of_net_returns():
    from quant_core.evaluation.performance import cumulative_nav

    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    weights = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, -0.05, 0.02]}, index=idx)
    result = backtest_weights(weights, returns, lag=0)
    pd.testing.assert_series_equal(
        result.nav, cumulative_nav(result.net_returns), check_names=False
    )


def test_backtest_weights_rejects_mismatched_index():
    weights = pd.DataFrame({"A": [1.0]}, index=pd.date_range("2024-01-01", periods=1))
    returns = pd.DataFrame({"A": [0.1]}, index=pd.date_range("2024-01-02", periods=1))
    with pytest.raises(ValueError):
        backtest_weights(weights, returns)


def test_backtest_weights_rejects_mismatched_columns():
    idx = pd.date_range("2024-01-01", periods=1)
    weights = pd.DataFrame({"A": [1.0]}, index=idx)
    returns = pd.DataFrame({"B": [0.1]}, index=idx)
    with pytest.raises(ValueError):
        backtest_weights(weights, returns)


def test_rebalance_backtest_applies_cost_model_on_turnover_days():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0]}, index=idx)
    target_weights = pd.DataFrame({"A": [1.0, 0.5]}, index=[idx[0], idx[2]])

    def flat_cost(turnover):
        return turnover * 0.02

    result = rebalance_backtest(prices, target_weights, frequency="D", cost_model=flat_cost)
    assert result.turnover.iloc[2] > 0
    pd.testing.assert_series_equal(
        result.net_returns,
        result.gross_returns - result.turnover * 0.02,
        check_names=False,
    )


def test_rebalance_backtest_holds_between_rebalances():
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    prices = pd.DataFrame(
        {"A": [10, 11, 12, 13, 14, 15], "B": [10, 10, 10, 10, 10, 10]}, index=idx, dtype=float
    )
    target_weights = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=[idx[0]])
    result = rebalance_backtest(prices, target_weights, frequency="6D")
    returns_a = prices["A"].pct_change().fillna(0.0)
    pd.testing.assert_series_equal(result.gross_returns, returns_a, check_names=False)


def test_rebalance_backtest_weekend_month_end_label_still_takes_effect():
    # A resampled "ME" label lands on the calendar month-end (2024-08-31,
    # a Saturday), which is not a trading day. Before B21 this silently
    # dropped the new target on reindex to prices.index, leaving the OLD
    # target in effect straight through the next trading day -- missing
    # the very rally the new target was meant to capture. See
    # CHANGELOG.md's B21 entry.
    idx = pd.bdate_range("2024-07-25", "2024-09-10")
    prices = pd.DataFrame({"A": 100.0, "B": 100.0}, index=idx)
    prices.loc[pd.Timestamp("2024-09-02"), "B"] = (
        110.0  # B rallies 10% the next trading day after the label
    )

    target_weights = pd.DataFrame(
        {"A": [1.0, 0.0], "B": [0.0, 1.0]},
        index=[pd.Timestamp("2024-07-25"), pd.Timestamp("2024-08-30")],
    )
    result = rebalance_backtest(prices, target_weights, frequency="ME")
    assert result.gross_returns.loc["2024-09-02"] == pytest.approx(0.10)


def test_rebalance_backtest_actually_drifts_between_rebalances():
    # "Held with drift" means the realized weight moves away from the
    # target as prices move -- NOT the same constant target weight
    # re-applied every day (which is daily rebalancing, not drift).
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {"A": [100.0, 110.0, 121.0, 133.1], "B": [100.0, 100.0, 100.0, 100.0]}, index=idx
    )
    target_weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[idx[0]])
    result = rebalance_backtest(prices, target_weights, frequency="10D")
    # Day 1: still at the freshly-set target -> return = 0.5*0.10 = 0.05.
    assert result.gross_returns.iloc[1] == pytest.approx(0.05)
    # Day 2: A has outgrown B, so its drifted weight is now > 0.5 -- the
    # realized return must exceed a constant-0.5-weight return of 0.05.
    assert result.gross_returns.iloc[2] > 0.05


def test_rebalance_backtest_turnover_only_on_rebalance_days():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {"A": [100.0, 110.0, 121.0, 133.1], "B": [100.0, 100.0, 100.0, 100.0]}, index=idx
    )
    target_weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[idx[0]])
    result = rebalance_backtest(prices, target_weights, frequency="10D")
    # Only one rebalance (day 0); no trading happens on days 1-3 even
    # though the weight drifts -- drift is not turnover.
    assert list(result.turnover.iloc[1:]) == [0.0, 0.0, 0.0]


def test_backtest_weights_rejects_negative_lag():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    weights = pd.DataFrame({"A": [1.0, 1.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, 0.1]}, index=idx)
    with pytest.raises(ValueError):
        backtest_weights(weights, returns, lag=-1)


def test_backtest_weights_rejects_empty_inputs():
    empty = pd.DataFrame(columns=["A"])
    with pytest.raises(ValueError):
        backtest_weights(empty, empty)


def test_backtest_weights_rejects_nan_weight():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    weights = pd.DataFrame({"A": [1.0, np.nan]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, 0.1]}, index=idx)
    with pytest.raises(ValueError):
        backtest_weights(weights, returns, lag=0)


def test_backtest_weights_rejects_nan_return_for_held_asset():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    weights = pd.DataFrame({"A": [1.0, 1.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, np.nan]}, index=idx)
    with pytest.raises(ValueError):
        backtest_weights(weights, returns, lag=0)


def test_backtest_weights_allows_nan_return_for_unheld_asset():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    weights = pd.DataFrame({"A": [1.0, 1.0], "B": [0.0, 0.0]}, index=idx)
    returns = pd.DataFrame({"A": [0.1, 0.1], "B": [np.nan, np.nan]}, index=idx)
    result = backtest_weights(weights, returns, lag=0)
    assert list(result.gross_returns) == pytest.approx([0.1, 0.1])


def test_backtest_weights_rejects_bad_cost_model_output():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    weights = pd.DataFrame({"A": [1.0, 0.5]}, index=idx)  # nonzero turnover on day 2
    returns = pd.DataFrame({"A": [0.1, 0.1]}, index=idx)
    with pytest.raises(ValueError):
        backtest_weights(weights, returns, lag=0, cost_model=lambda t: t * -1.0)
    with pytest.raises(ValueError):
        backtest_weights(weights, returns, lag=0, cost_model=lambda t: t * np.nan)
    with pytest.raises(TypeError):
        backtest_weights(weights, returns, lag=0, cost_model=lambda t: t.to_numpy())


def test_rebalance_backtest_rejects_target_weight_column_not_in_prices():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [100.0, 101.0, 102.0]}, index=idx)
    target_weights = pd.DataFrame({"A": [0.5], "TYPO": [0.5]}, index=[idx[0]])
    with pytest.raises(ValueError):
        rebalance_backtest(prices, target_weights, frequency="D")


def test_rebalance_backtest_rejects_missing_price():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    prices = pd.DataFrame({"A": [100.0, np.nan]}, index=idx)
    target_weights = pd.DataFrame({"A": [1.0]}, index=idx[:1])
    with pytest.raises(ValueError):
        rebalance_backtest(prices, target_weights, frequency="D")


def test_rebalance_backtest_rejects_empty_inputs():
    empty = pd.DataFrame(columns=["A"])
    with pytest.raises(ValueError):
        rebalance_backtest(empty, empty, frequency="D")


def test_rebalance_backtest_market_neutral_book_matches_daily_rebalance():
    # Cash must be included in the NAV base: a dollar-neutral (50% long,
    # -50% short) book has ~0 *net* exposure, but its NAV is still ~1
    # (the uninvested/borrowed remainder is cash earning a flat 0%). Using
    # the invested legs' own net dollar value as the value base (the pre-
    # fix behavior) makes that denominator pass through 0 and silently
    # collapses every realized return to 0.
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {"A": [100.0, 101.0, 99.0, 102.0], "B": [100.0, 99.0, 101.0, 98.0]}, index=idx
    )
    # A target row on every day (not just the first) so frequency="D"
    # actually rebalances daily back to 50/-50 -- otherwise the position
    # only rebalances once and then drifts, which this test isn't about.
    target_weights = pd.DataFrame({"A": [0.5] * 4, "B": [-0.5] * 4}, index=idx)
    result = rebalance_backtest(prices, target_weights, frequency="D")
    rA = prices["A"].pct_change()
    rB = prices["B"].pct_change()
    expected = (0.5 * rA - 0.5 * rB).fillna(0.0)
    pd.testing.assert_series_equal(result.gross_returns, expected, check_names=False)


def test_rebalance_backtest_turnover_uses_drifted_weight_not_stale_target():
    # If prices have moved since the last rebalance, the real trade at the
    # next rebalance is (new target - drifted weight), which can differ
    # from (new target - old target) whenever the old position drifted.
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [100.0, 150.0, 150.0], "B": [100.0, 100.0, 100.0]}, index=idx)
    target_weights = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=[idx[0], idx[2]])
    result = rebalance_backtest(prices, target_weights, frequency="D")
    # By day 2, A's rally has drifted the weight to 0.6/0.4 (150/(150+100)).
    # Re-asserting the *same* 0.5/0.5 target is therefore a real trade
    # (turnover 0.1), not a no-op, even though the target value repeats.
    assert result.turnover.iloc[2] == pytest.approx(0.1)
