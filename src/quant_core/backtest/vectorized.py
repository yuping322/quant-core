"""Vectorized reference backtests: combine weights, returns, and an
optional cost model into a return/NAV/turnover path -- a thin composition
over :mod:`quant_core.evaluation.performance`, not a new execution engine
(docs/domains/10-backtest.md: "本模块是薄组合层...删除它不应影响其他算法
模块").
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from quant_core._results import BacktestResult
from quant_core._validate import require_finite, require_non_empty, require_non_negative
from quant_core.evaluation.performance import cumulative_nav


def _validate_cost_model_output(costs: object, turnover_series: pd.Series, *, fn_name: str) -> pd.Series:
    """A ``cost_model`` is caller-supplied code; validate its output the
    same way any other public boundary validates an input, rather than
    trusting it to have the right shape, index, sign, and finiteness.
    An unvalidated cost series can otherwise silently inflate returns
    (a negative "cost"), inject NaN into every downstream NAV point, or
    misalign against ``turnover_series`` via a mismatched/reordered index.
    """
    if not isinstance(costs, pd.Series):
        raise TypeError(
            f"{fn_name}: cost_model must return a pandas Series, got {type(costs).__name__}"
        )
    if not costs.index.equals(turnover_series.index):
        raise ValueError(f"{fn_name}: cost_model output must share turnover's index")
    require_finite(costs.to_numpy(), name=f"{fn_name}: cost_model output")
    require_non_negative(costs.to_numpy(), name=f"{fn_name}: cost_model output")
    return costs


def backtest_weights(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    lag: int = 1,
    cost_model: Callable[[pd.Series], pd.Series] | None = None,
) -> BacktestResult:
    """Portfolio return path from a weights matrix and a returns matrix.

    ``weights`` is shifted forward by ``lag`` periods before being applied
    to ``returns`` (default ``1``: a weight decided using data known at
    period ``t`` is not realized until period ``t+1``'s return -- no
    look-ahead). ``lag=0`` means the weight already represents what is
    held *during* the period it is dated (e.g. after
    :func:`rebalance_backtest`'s own forward-fill), not a same-period
    decision. ``lag`` must be non-negative -- a negative lag would apply a
    *future* weight to today's return, which is look-ahead leakage, not a
    valid convention.

    ``weights`` may not contain NaN or inf: a NaN weight is a data-quality
    problem (bad signal, stale feed) and silently treating it as 0 (no
    position/cash) would mask that rather than surface it. The only NaN
    this function introduces itself is the *structural* leading NaN
    produced by shifting ``weights`` by ``lag`` (no prior weight exists
    yet for the first ``lag`` periods) -- that, and only that, is filled
    with 0.0 (no position before the series starts). ``returns`` may not
    contain inf anywhere, and may not contain NaN for any asset actually
    held that period (nonzero shifted weight) -- a NaN return would
    otherwise be silently summed as if it were a real zero return. A NaN
    return for an asset with zero weight that period (e.g. outside the
    traded universe) is harmless and does not raise.

    ``cost_model``, if given, is called with the per-period one-way
    turnover series and must return a per-period cost series (same
    convention as a return -- a positive cost subtracts from
    ``gross_returns``); ``None`` means no costs. Its output is validated:
    it must be a ``pd.Series`` sharing the turnover series's index, with
    finite, non-negative values -- a cost model is caller-supplied code,
    and an unvalidated result (NaN, a mismatched index, a negative
    "cost") would otherwise silently corrupt every downstream return.

    Raises
    ------
    ValueError
        If ``weights`` or ``returns`` is empty, do not share the same
        index and columns, contain NaN, or if ``lag`` is negative.
    """
    require_non_empty(weights, name="backtest_weights: weights")
    require_non_empty(returns, name="backtest_weights: returns")
    if lag < 0:
        raise ValueError(f"backtest_weights: lag must be non-negative, got {lag}")
    if not weights.index.equals(returns.index):
        raise ValueError("backtest_weights: weights and returns must share the same index")
    if not weights.columns.equals(returns.columns):
        raise ValueError("backtest_weights: weights and returns must share the same columns")
    require_finite(weights.to_numpy(), name="backtest_weights: weights")
    if np.isinf(returns.to_numpy()).any():
        raise ValueError("backtest_weights: returns must not contain inf")

    shifted = weights.shift(lag).fillna(0.0) if lag != 0 else weights
    # A NaN return is only a problem for an asset actually held that
    # period (shifted weight != 0): silently letting it flow into the
    # weighted sum would misreport a data gap as a real zero return. An
    # asset with NaN return but zero weight (e.g. outside the traded
    # universe that day) is economically irrelevant and does not raise.
    unresolved_nan = returns.isna() & (shifted != 0.0)
    if unresolved_nan.to_numpy().any():
        raise ValueError(
            "backtest_weights: returns contains NaN for an asset with nonzero "
            "weight (a held position with unknown return would be silently "
            "treated as a zero return)"
        )
    # skipna=True (pandas' default): any remaining NaN is guaranteed above
    # to sit only at a zero-weight cell, so it contributes nothing real
    # either way -- skipping it (rather than propagating) is exact, not
    # an approximation.
    gross_returns = (shifted * returns).sum(axis=1, skipna=True)
    # The first period has no prior period to diff against; treated as
    # 0 turnover (not a diff from an assumed all-cash start), matching
    # evaluation.performance.turnover's own convention.
    turnover_series = shifted.diff().abs().sum(axis=1).fillna(0.0) / 2.0

    if cost_model is not None:
        costs = _validate_cost_model_output(
            cost_model(turnover_series), turnover_series, fn_name="backtest_weights"
        )
        net_returns = gross_returns - costs
    else:
        net_returns = gross_returns

    nav = cumulative_nav(net_returns)
    return BacktestResult(
        gross_returns=gross_returns, net_returns=net_returns, nav=nav, turnover=turnover_series
    )


def rebalance_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    frequency: str,
    cost_model: Callable[[pd.Series], pd.Series] | None = None,
) -> BacktestResult:
    """Backtest where ``target_weights`` gives target weights at whatever
    dates it is defined; those are resampled to ``frequency`` (a pandas
    offset alias, e.g. ``"ME"`` or ``"W"`` -- the last available target
    within each period is the one used), then genuinely *held with drift*
    until the next rebalance point: between rebalances, each asset's
    dollar value moves with its own price, so the realized weight drifts
    away from the target (e.g. the winners' weight rises) rather than
    being silently re-targeted every day -- a prior version of this
    function fed the same constant target weight into
    :func:`backtest_weights` every day of the holding period, which is
    daily rebalancing to that target, not drift (see CHANGELOG.md's B21
    entry).

    A resampled label (e.g. a calendar month-end from ``"ME"``) may not
    itself be a trading day present in ``prices.index`` -- reindexing
    straight onto ``prices.index`` would then silently drop that target
    entirely, leaving the *previous* target in effect until the next
    label that happens to land on a trading day (also fixed in B21: the
    label is folded into the union of both indices before forward-filling,
    so it still carries onto the next actual trading day instead of being
    lost).

    Per-period returns come from ``prices.pct_change()``, so ``prices``
    must be a price panel (not already a returns panel) sharing
    ``target_weights``' columns -- every column of ``target_weights`` must
    exist in ``prices`` (a typo'd or delisted symbol is a caller error to
    surface, not a target to silently drop, which would understate the
    portfolio's intended exposure); a column of ``prices`` absent from
    ``target_weights`` is fine and is simply never targeted.

    ``sum(target_weights, axis=1)`` need not equal 1: the remainder,
    ``1 - sum(target_weights)``, is treated as cash earning a flat zero
    return and is included in the portfolio's value base -- this is what
    makes a partially-invested (e.g. 50% long, 50% cash) or dollar-neutral
    long/short (e.g. 50% long, -50% short, net exposure 0) target behave
    correctly: the drifted weight and realized return are computed
    relative to *total* portfolio value (invested legs plus cash), never
    against the invested legs' own net or gross dollar value alone, which
    would spuriously blow up (or silently zero out via the near-zero-
    denominator guard) for any book whose net exposure passes through
    zero.

    Turnover is reported only on an actual rebalance day (target vs. the
    drifted weight the prior segment ended at); the drift between
    rebalances is a passive value change, not a trade, so it never
    appears as turnover. A rebalance day is identified by *which scheduled
    target* is in effect, not by whether its weight values happen to
    differ from the previous day's -- a periodic schedule that reasserts
    numerically the same target (e.g. "rebalance monthly back to 60/40")
    is still a real trade if the position has since drifted away from it,
    not a no-op.

    Raises
    ------
    ValueError
        If ``prices`` or ``target_weights`` is empty, if ``target_weights``
        has a column not present in ``prices``, if ``target_weights``
        contains NaN or inf, or if a segment's portfolio value (invested
        legs plus cash) drops to zero or below -- a total wipeout has no
        meaningful weight to drift from and is a caller-visible failure,
        not a silently-zeroed continuation.
    """
    require_non_empty(prices, name="rebalance_backtest: prices")
    require_non_empty(target_weights, name="rebalance_backtest: target_weights")
    unknown_columns = target_weights.columns.difference(prices.columns)
    if len(unknown_columns) > 0:
        raise ValueError(
            f"rebalance_backtest: target_weights has columns not present in prices: "
            f"{list(unknown_columns)}"
        )
    require_finite(target_weights.to_numpy(), name="rebalance_backtest: target_weights")

    returns = prices.pct_change().fillna(0.0)

    rebalance_points = target_weights.resample(frequency).last().dropna(how="all")
    # An id per scheduled rebalance (not the weight values themselves) is
    # what identifies a rebalance day -- two consecutive schedule entries
    # can legitimately have identical target weights.
    rebalance_ids = pd.Series(
        range(len(rebalance_points)), index=rebalance_points.index, dtype=float
    )
    combined_index = prices.index.union(rebalance_points.index)
    aligned_ids = rebalance_ids.reindex(combined_index).ffill().reindex(prices.index).fillna(-1.0)
    aligned_targets = (
        rebalance_points.reindex(combined_index)
        .ffill()
        .reindex(prices.index)
        .reindex(columns=prices.columns)
        .fillna(0.0)
    )

    is_rebalance_day = aligned_ids.ne(aligned_ids.shift(1))
    is_rebalance_day.iloc[0] = True
    segment_id = is_rebalance_day.cumsum()

    growth = 1.0 + returns
    cum_growth = growth.groupby(segment_id).cumprod()
    # The weight actually held going into each day's return: the fresh
    # target on a rebalance day (cum_growth_prev == 1 there), or the
    # drifted continuation of the segment's target otherwise -- feeding
    # *this* (not the constant target) into backtest_weights is what
    # implements drift rather than daily re-rebalancing.
    cum_growth_prev = cum_growth.groupby(segment_id).shift(1).fillna(1.0)
    segment_target = aligned_targets.groupby(segment_id).transform("first")
    # The uninvested remainder (positive for an under-invested/long-only
    # book, negative for a levered one) is cash: assumed to earn a flat
    # zero return, so its growth factor is always 1.0. Including it in
    # the value base (rather than using the invested legs' own dollar
    # value alone) is what keeps a market-neutral or partially-invested
    # target's NAV correctly anchored near 1.0 instead of near the legs'
    # *net* exposure, which passes through zero for e.g. a 50%/-50%
    # dollar-neutral target and would otherwise blow up (or, via the
    # near-zero-denominator guard, silently collapse every drifted weight
    # to 0 and every realized return to 0 right along with it).
    cash_weight = 1.0 - segment_target.sum(axis=1)
    portfolio_value_prev = (segment_target * cum_growth_prev).sum(axis=1) + cash_weight
    if (portfolio_value_prev <= 0).any():
        raise ValueError(
            "rebalance_backtest: portfolio value (invested legs plus cash) dropped to "
            "zero or below within a segment -- no meaningful weight to drift from"
        )
    drifted_weights = segment_target.mul(cum_growth_prev).div(portfolio_value_prev, axis=0)

    gross_returns = (drifted_weights * returns).sum(axis=1)

    # Turnover only at an actual rebalance: compare the new target against
    # the weight the *previous* segment drifted to by its last day, not a
    # naive day-over-day diff of drifted_weights (which would wrongly
    # count every day's passive drift as a trade).
    segment_end_growth = cum_growth.groupby(segment_id).transform("last")
    segment_end_value = (segment_target * segment_end_growth).sum(axis=1) + cash_weight
    if (segment_end_value <= 0).any():
        raise ValueError(
            "rebalance_backtest: portfolio value (invested legs plus cash) dropped to "
            "zero or below within a segment -- no meaningful weight to drift from"
        )
    segment_end_weight = segment_end_growth.mul(segment_target).div(segment_end_value, axis=0)
    prev_segment_end_weight = segment_end_weight.shift(1)
    turnover_at_rebalance = (aligned_targets - prev_segment_end_weight).abs().sum(axis=1) / 2.0
    turnover_series = turnover_at_rebalance.where(is_rebalance_day, 0.0)
    # The very first period has no prior position to diff against,
    # matching backtest_weights'/evaluation.performance.turnover's own
    # convention of treating it as 0 rather than a diff from an assumed
    # all-cash start.
    turnover_series.iloc[0] = 0.0

    if cost_model is not None:
        costs = _validate_cost_model_output(
            cost_model(turnover_series), turnover_series, fn_name="rebalance_backtest"
        )
        net_returns = gross_returns - costs
    else:
        net_returns = gross_returns
    nav = cumulative_nav(net_returns)

    return BacktestResult(
        gross_returns=gross_returns, net_returns=net_returns, nav=nav, turnover=turnover_series
    )
