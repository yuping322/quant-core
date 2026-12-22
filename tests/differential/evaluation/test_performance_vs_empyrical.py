"""Differential tests against empyrical (Quantopian's original performance-
statistics library; this repo installs the maintained empyrical-reloaded
fork under the same import name). docs/references.md and
docs/migration/technical-spec.md's oracle extra have named it as a
candidate oracle since early on; this wires it up for real.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.benchmark import capture_ratios, treynor_ratio
from quant_core.evaluation.performance import (
    cumulative_nav,
    drawdown_series,
    log_returns,
    max_consecutive_losses,
    simple_returns,
)
from tests.differential._oracles import require

RTOL = 1e-9
ATOL = 1e-11


@pytest.fixture
def empyrical():
    return require("empyrical")


def _prices(seed: int, n: int = 200) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    return pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, size=n))), index=dates)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_simple_returns_matches_empyrical_once_the_leading_row_is_aligned(empyrical, seed):
    """The per-bar *values* match empyrical exactly, but the two functions
    disagree on shape: empyrical's simple_returns drops the leading
    (necessarily NaN, no prior price) row entirely
    (`prices.pct_change().iloc[1:]`, length n-1); quant_core's keeps it as
    an explicit NaN (length n, same index as the input prices). Neither is
    wrong -- a caller who assumes either library's shape convention for
    the other will misalign every downstream index by one row.
    """
    prices = _prices(seed)
    ours = simple_returns(prices)
    theirs = empyrical.simple_returns(prices)

    assert len(ours) == len(prices)
    assert len(theirs) == len(prices) - 1
    assert np.isnan(ours.iloc[0])

    np.testing.assert_allclose(
        ours.iloc[1:].to_numpy(), theirs.to_numpy(), rtol=RTOL, atol=ATOL, equal_nan=True
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cumulative_nav_matches_empyrical_cum_returns(empyrical, seed):
    prices = _prices(seed)
    returns = prices.pct_change(fill_method=None).dropna()
    ours = cumulative_nav(returns, initial=1.0)
    # empyrical's own default (starting_value=0) gives a *return-relative-
    # to-start* series ending the same place a NAV series does modulo the
    # +1 offset; starting_value=1.0 makes it a NAV series directly,
    # matching quant_core's own "initial" parameter one-for-one.
    theirs = empyrical.cum_returns(returns, starting_value=1.0)
    np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(), rtol=RTOL, atol=ATOL)


def test_cumulative_nav_with_interior_nan_poisons_nav_tail():
    """NaN returns are allowed (no inf); each interior NaN poisons the NAV tail."""
    returns = pd.Series([0.01, np.nan, 0.02, 0.03], index=pd.bdate_range("2024-01-02", periods=4))
    ours = cumulative_nav(returns, initial=100.0)
    expected = np.array([101.0, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(ours.to_numpy(), expected, equal_nan=True)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_drawdown_series_max_matches_empyrical_max_drawdown(empyrical, seed):
    prices = _prices(seed)
    returns = prices.pct_change(fill_method=None).dropna()
    nav = cumulative_nav(returns, initial=1.0)
    ours = drawdown_series(nav)
    theirs = empyrical.max_drawdown(returns)
    # empyrical.max_drawdown works from a *returns* series and its own
    # internal cum_returns (starting_value=100, per its source) -- a
    # different NAV base than quant_core's `nav` input, but drawdown is
    # scale-invariant (it's a ratio to the running peak), so the two
    # scalars must still agree exactly regardless of the base.
    np.testing.assert_allclose(ours.max_drawdown, theirs, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_log_returns_matches_manual_formula(seed):
    """No library computes "log_returns" under that exact contract
    (empyrical's entire API is simple-return-based), so this is a hand-
    derived (`manual`) reference: np.log(P_t / P_{t-1}) computed via
    np.diff(np.log(P)) -- algebraically identical but a different
    computational path than quant_core's own np.log(prices/shifted).
    """
    prices = _prices(seed)
    ours = log_returns(prices)
    log_p = np.log(prices.to_numpy())
    ref = np.empty(len(prices))
    ref[0] = np.nan
    ref[1:] = np.diff(log_p)
    np.testing.assert_allclose(ours.to_numpy(), ref, rtol=RTOL, atol=ATOL, equal_nan=True)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_capture_ratios_diverges_from_empyrical_aggregation_method(empyrical, seed):
    """ "Capture ratio" turns out to name two genuinely different
    aggregation methods, not a shared formula with a convention tweak:

    - quant_core.capture_ratios: sum(strategy returns on masked days) /
      sum(benchmark returns on masked days) -- a simple arithmetic-sum
      ratio over however many up/down days occurred.
    - empyrical.up_capture/down_capture: annual_return(strategy subset) /
      annual_return(benchmark subset), where annual_return geometrically
      compounds the masked subset and then annualizes by a fixed
      252-periods/year assumption regardless of how many rows are in that
      subset (empyrical.stats.up/down/capture, confirmed by reading its
      source rather than assumed).

    These are not related by a constant factor in general -- confirmed
    below by checking they actually differ outside of noise, not just
    that a naive check happens to fail.
    """
    rng = np.random.default_rng(seed)
    n = 150
    bench = pd.Series(rng.normal(0.0005, 0.01, size=n))
    strat = pd.Series(0.6 * bench + rng.normal(0.0, 0.004, size=n))

    up, down = capture_ratios(strat, bench)
    theirs_up = empyrical.up_capture(strat, bench)
    theirs_down = empyrical.down_capture(strat, bench)

    assert abs(up - theirs_up) > 0.05
    assert abs(down - theirs_down) > 0.05


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_treynor_ratio_matches_independent_empyrical_composition(empyrical, seed):
    """No library exposes "Treynor ratio" under that name (empyrical
    included), so this composes two independently-verifiable empyrical
    building blocks -- annual_return and beta -- into the same textbook
    formula quant_core's own docstring states: (annualized return -
    risk-free) / beta.
    """
    rng = np.random.default_rng(seed)
    n = 400
    bench = pd.Series(
        rng.normal(0.0004, 0.01, size=n), index=pd.bdate_range("2022-01-03", periods=n)
    )
    strat = pd.Series(0.8 * bench.to_numpy() + rng.normal(0.0, 0.003, size=n), index=bench.index)
    risk_free = 0.02

    ours = treynor_ratio(
        strat, bench, periods_per_year=252, min_observations=30, risk_free=risk_free
    )
    ann_return = empyrical.annual_return(strat, period="daily", annualization=252)
    beta = empyrical.beta(strat, bench)
    ref = (ann_return - risk_free) / beta
    np.testing.assert_allclose(ours, ref, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_max_consecutive_losses_matches_manual_formula(seed):
    rng = np.random.default_rng(seed)
    returns = pd.Series(rng.normal(0.0, 0.01, size=200))
    ours = max_consecutive_losses(returns)

    is_loss = (returns < 0).to_numpy()
    best = 0
    run = 0
    for flag in is_loss:
        run = run + 1 if flag else 0
        best = max(best, run)
    assert ours == best
