"""End-to-end pipeline test: PIT universe -> Alpha -> Signal -> Weight ->
Market Rule -> Fill -> Accounting -> Backtest -> Attribution.

Unlike the unit suite (which verifies each function's own formula in
isolation), this test exists purely to catch *composition* bugs: a shape
mismatch, a contract two adjacent stages disagree on, or a hidden
assumption that only surfaces when real data flows through the whole
chain. It intentionally does not re-verify each stage's arithmetic (each
already has its own hand-computed unit tests) -- its only two substantive
assertions are the ones no single-function unit test can make:

1. A vectorized backtest and a genuinely independent, fill-by-fill
   event/accounting backtest of the *same* strategy must agree on NAV to
   floating-point tolerance. They are built from disjoint code paths
   (:func:`quant_core.backtest.vectorized.backtest_weights` vs.
   :func:`quant_core.execution.sizing.target_quantities` +
   :func:`quant_core.execution.fills.fill_at_price` +
   :func:`quant_core.accounting.ledger.apply_fill`), so agreement is
   real evidence the two independent implementations of "what does
   holding this weight path actually mean in dollars" are consistent,
   not just that each one is internally self-consistent.
2. A PIT universe exclusion and a market-rule (limit-up) block each
   visibly change the realized portfolio relative to what the pipeline
   would have done without them -- i.e. those stages are not silently
   bypassed by the wiring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core._results import AlphaOutput
from quant_core.attribution.brinson import brinson_attribution
from quant_core.backtest.vectorized import backtest_weights
from quant_core.execution.cost import turnover_cost
from quant_core.execution.fills import fill_at_price
from quant_core.execution.sizing import target_quantities, trade_deltas
from quant_core.market_rules.tradability import is_buyable
from quant_core.portfolio.scoring import zscore_weights
from quant_core.signals.alpha import combine_alpha_outputs
from quant_core.signals.ranking import long_short_quantiles
from quant_core.timeseries.universe import dynamic_universe_mask

SYMBOLS = ["A", "B", "C"]
DATES = pd.bdate_range("2024-03-04", periods=6)

# Deterministic price panel. C's price sits exactly at its up-limit on the
# first day it is eligible to trade (index 3), so the market-rule stage
# has something real to block; it moves away from the limit the next day.
PRICES = pd.DataFrame(
    {
        "A": [100.0, 101.0, 99.0, 103.0, 108.0, 106.0],
        "B": [50.0, 49.0, 51.0, 52.0, 50.0, 53.0],
        "C": [20.0, 20.5, 21.0, 21.5, 21.5, 24.0],
    },
    index=DATES,
)


def _build_universe() -> pd.DataFrame:
    """Stage 1: PIT universe -- A and B are members throughout; C joins
    only on the 4th trading day (index 3)."""
    memberships = [("A", DATES[0], None), ("B", DATES[0], None), ("C", DATES[3], None)]
    return dynamic_universe_mask(memberships, DATES)


def _build_alpha_scores(universe: pd.DataFrame) -> pd.DataFrame:
    """Stage 2: Alpha -- two independent AlphaOutput sources per
    (date, active symbol), combined via combine_alpha_outputs. A symbol
    not yet in the universe gets no prediction (NaN), not a fabricated
    one."""
    raw = {"A": [0.5] * 6, "B": [-0.3] * 6, "C": [None, None, None, 0.8, 0.8, 0.8]}
    scores = pd.DataFrame(index=DATES, columns=SYMBOLS, dtype=float)
    for symbol in SYMBOLS:
        for i, date in enumerate(DATES):
            if not universe.loc[date, symbol]:
                continue
            base = raw[symbol][i]
            outputs = [
                AlphaOutput(
                    score=abs(base),
                    direction=int(np.sign(base)),
                    horizon=1,
                    confidence=0.6,
                    known_at=i,
                    valid_until=i,
                ),
                AlphaOutput(
                    score=abs(base) * 0.8,
                    direction=int(np.sign(base)),
                    horizon=1,
                    confidence=0.4,
                    known_at=i,
                    valid_until=i,
                ),
            ]
            scores.loc[date, symbol] = combine_alpha_outputs(outputs)
    return scores


def _build_signal(scores: pd.DataFrame) -> pd.DataFrame:
    """Stage 3: Signal -- per-day cross-sectional long/short quantile
    bucketing of the combined alpha score."""
    signal = pd.DataFrame(0.0, index=DATES, columns=SYMBOLS)
    for date in DATES:
        row = scores.loc[date]
        if row.notna().sum() >= 2:
            signal.loc[date] = long_short_quantiles(row, long_quantile=0.4, short_quantile=0.4)
    return signal


def _build_raw_weights(signal: pd.DataFrame) -> pd.DataFrame:
    """Stage 4: Weight -- score-to-weight via a dollar-neutral z-score
    long-short allocation over that day's signal."""
    weights = pd.DataFrame(0.0, index=DATES, columns=SYMBOLS)
    for date in DATES:
        row = signal.loc[date]
        if row.abs().sum() > 0:
            weights.loc[date] = zscore_weights(row, long_short=True)
    return weights


def _apply_market_rule(raw_weights: pd.DataFrame) -> pd.DataFrame:
    """Stage 5: Market Rule -- a new long entry into a symbol at its
    up-limit is blocked (stays at the previous day's weight instead of
    jumping to the target)."""
    up_limit = pd.DataFrame(np.nan, index=DATES, columns=SYMBOLS)
    up_limit.loc[DATES[3], "C"] = 21.5  # exactly C's close on its first eligible day

    realized = raw_weights.copy()
    prev_row = pd.Series(0.0, index=SYMBOLS)
    for date in DATES:
        buyable = is_buyable(PRICES.loc[date].to_numpy(), up_limit=up_limit.loc[date].to_numpy())
        for j, symbol in enumerate(SYMBOLS):
            target = raw_weights.loc[date, symbol]
            if target > prev_row[symbol] and not buyable[j]:
                realized.loc[date, symbol] = prev_row[symbol]
        prev_row = realized.loc[date]
    return realized


def _run_event_driven_backtest(realized_weights: pd.DataFrame, initial_cash: float) -> pd.Series:
    """Stages 6-7: Fill + Accounting -- convert each day's weight change
    into share quantities, execute reference fills, and apply them to an
    AccountState, tracking equity day by day.

    Trades for day ``i`` are sized against the *prior* day's closing
    price and equity (the position must already be in place before that
    day's return is realized, to mean the same thing as
    ``backtest_weights``'s ``lag=0`` convention); day 0 has no prior day,
    so it sizes against its own price -- harmless, since
    ``prices.pct_change().fillna(0.0)`` makes day 0's return exactly 0.0
    in both this path and the vectorized one regardless of sizing.
    """
    cash = float(initial_cash)
    positions = dict.fromkeys(SYMBOLS, 0.0)
    current_qty = pd.Series(0.0, index=SYMBOLS)
    equity_curve = []
    for i, date in enumerate(DATES):
        sizing_prices = PRICES.iloc[i - 1] if i > 0 else PRICES.iloc[0]
        sizing_equity = cash + sum(positions[s] * float(sizing_prices[s]) for s in SYMBOLS)
        target_qty = pd.Series(
            target_quantities(
                realized_weights.loc[date].to_numpy(), sizing_equity, sizing_prices.to_numpy()
            ),
            index=SYMBOLS,
        )
        deltas = pd.Series(
            trade_deltas(current_qty.to_numpy(), target_qty.to_numpy()), index=SYMBOLS
        )
        for symbol in SYMBOLS:
            qty = deltas[symbol]
            if qty == 0.0:
                continue
            fill = fill_at_price(qty, sizing_prices[symbol])
            cash -= float(fill.filled_quantity) * float(sizing_prices[symbol])
            positions[symbol] += float(fill.filled_quantity)
        current_qty = target_qty
        day_prices = PRICES.loc[date]
        equity_curve.append(cash + sum(positions[s] * float(day_prices[s]) for s in SYMBOLS))
    return pd.Series(equity_curve, index=DATES)


def test_end_to_end_pipeline_pit_universe_through_attribution():
    universe = _build_universe()
    # Stage 1 sanity: C is genuinely excluded before it joins.
    assert not universe.loc[DATES[0], "C"]
    assert universe.loc[DATES[3], "C"]

    scores = _build_alpha_scores(universe)
    assert pd.isna(scores.loc[DATES[0], "C"])  # no prediction before C is in the universe
    assert not pd.isna(scores.loc[DATES[3], "C"])  # a real prediction once eligible

    signal = _build_signal(scores)
    raw_weights = _build_raw_weights(signal)
    realized_weights = _apply_market_rule(raw_weights)

    # Stage 5 sanity: the market rule actually intervened -- C's entry
    # was delayed a day by the up-limit block, not silently ignored.
    assert raw_weights.loc[DATES[3], "C"] > 0.0
    assert realized_weights.loc[DATES[3], "C"] == 0.0
    assert realized_weights.loc[DATES[4], "C"] > 0.0

    returns = PRICES.pct_change().fillna(0.0)
    initial_cash = 100_000.0

    # Stage 8 (vectorized path).
    vectorized = backtest_weights(realized_weights, returns, lag=0)

    # Stages 6-7 (event-driven path), independently re-derived from cash/positions.
    equity_curve = _run_event_driven_backtest(realized_weights, initial_cash)
    event_nav = equity_curve / initial_cash

    pd.testing.assert_series_equal(vectorized.nav, event_nav, check_names=False, atol=1e-9)

    # Stage 9 (attribution): symbol-level groups, so the entire excess is
    # allocation effect by construction (no within-group selection is
    # possible when a group is a single security) -- the decomposition
    # identity must still hold exactly.
    benchmark_weights = universe.div(universe.sum(axis=1), axis=0)
    attribution = brinson_attribution(
        realized_weights.to_numpy(),
        benchmark_weights.to_numpy(),
        returns.to_numpy(),
        returns.to_numpy(),
    )
    reconstructed = (
        attribution.allocation_return
        + attribution.selection_return
        + attribution.interaction_return
    )
    assert reconstructed == pytest.approx(attribution.total_return, abs=1e-10)
    assert attribution.selection_return == pytest.approx(0.0, abs=1e-10)


def test_end_to_end_backtest_net_nav_reflects_turnover_execution_costs():
    """Composition check: a cost_model wired from turnover_cost lowers NAV vs gross."""
    universe = _build_universe()
    scores = _build_alpha_scores(universe)
    signal = _build_signal(scores)
    raw_weights = _build_raw_weights(signal)
    realized_weights = _apply_market_rule(raw_weights)
    returns = PRICES.pct_change().fillna(0.0)

    adv = pd.Series(dict.fromkeys(SYMBOLS, 5000000.0))
    vol = pd.Series(dict.fromkeys(SYMBOLS, 0.25))
    aum = 100_000.0

    def _bps_cost(turnover: pd.Series) -> pd.Series:
        costs = []
        prev = pd.Series(0.0, index=SYMBOLS)
        for date in turnover.index:
            row = realized_weights.loc[date]
            day_prices = PRICES.loc[date]
            bps = turnover_cost(prev, row, day_prices, adv, vol, aum=aum)
            costs.append(bps / 10000.0)
            prev = row
        return pd.Series(costs, index=turnover.index)

    gross = backtest_weights(realized_weights, returns, lag=0)
    net = backtest_weights(realized_weights, returns, lag=0, cost_model=_bps_cost)
    assert net.nav.iloc[-1] < gross.nav.iloc[-1]
    assert (net.net_returns <= gross.gross_returns + 1e-12).all()
    assert net.turnover.sum() > 0
