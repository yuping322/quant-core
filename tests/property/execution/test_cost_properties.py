"""Property tests for quant_core.execution.cost."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.execution.cost import (
    almgren_chriss_impact,
    participation_impact,
    tiered_slippage,
    turnover_cost,
)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_participation_impact_nonnegative_and_bounded(seed):
    rng = np.random.default_rng(seed)
    trade_value = float(rng.uniform(0, 1e7))
    adv = float(rng.uniform(1, 1e7))
    vol = float(rng.uniform(0.01, 1.0))
    result = participation_impact(trade_value, adv, vol, periods_per_year=252)
    assert result >= 0.0
    assert result <= vol / np.sqrt(252)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_almgren_chriss_impact_nonnegative(seed):
    rng = np.random.default_rng(seed)
    trade_value = float(rng.uniform(0, 1e7))
    adv = float(rng.uniform(1, 1e7))
    vol = float(rng.uniform(0.001, 0.1))
    assert almgren_chriss_impact(trade_value, adv, vol) >= 0.0


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_almgren_chriss_impact_monotonic_in_participation(seed):
    rng = np.random.default_rng(seed)
    adv = float(rng.uniform(1e5, 1e7))
    vol = float(rng.uniform(0.001, 0.1))
    values = [almgren_chriss_impact(tv, adv, vol) for tv in sorted(rng.uniform(1, adv, size=5))]
    assert values == sorted(values)


@pytest.mark.parametrize("seed", range(10))
def test_tiered_slippage_always_in_table_range(seed):
    rng = np.random.default_rng(seed)
    tiers = [(0.9, 15.0), (0.7, 25.0), (0.5, 35.0), (0.3, 50.0)]
    default_bps = 80.0
    percentiles = rng.uniform(0.0, 1.0, size=20)
    result = tiered_slippage(percentiles, tiers=tiers, default_bps=default_bps)
    possible = {b for _, b in tiers} | {default_bps}
    assert set(result.tolist()) <= possible


@pytest.mark.parametrize("seed", range(10))
def test_tiered_slippage_monotonic_nonincreasing_in_percentile(seed):
    tiers = [(0.9, 15.0), (0.7, 25.0), (0.5, 35.0), (0.3, 50.0)]
    percentiles = np.sort(np.random.default_rng(seed).uniform(0.0, 1.0, size=10))
    result = tiered_slippage(percentiles, tiers=tiers, default_bps=80.0)
    # Higher percentile (more liquid) should never get a *higher* bps than
    # a lower percentile.
    assert all(result[i] >= result[i + 1] for i in range(len(result) - 1))


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_turnover_cost_nonnegative_and_zero_when_weights_unchanged(seed):
    rng = np.random.default_rng(seed)
    symbols = ["a", "b", "c"]
    w = pd.Series(rng.dirichlet(np.ones(3)), index=symbols)
    prices = pd.Series(rng.uniform(5.0, 50.0, size=3), index=symbols)
    adv = pd.Series(rng.uniform(1e5, 1e7, size=3), index=symbols)
    vol = pd.Series(rng.uniform(0.01, 0.3, size=3), index=symbols)
    aum = float(rng.uniform(1e5, 1e7))
    assert turnover_cost(w, w, prices, adv, vol, aum=aum) == 0.0
    w2 = pd.Series({"a": 0.5, "b": 0.3, "c": 0.2})
    w_before = pd.Series({"a": 0.2, "b": 0.5, "c": 0.3})
    cost = turnover_cost(w_before, w2, prices, adv, vol, aum=aum)
    assert cost >= 0.0
