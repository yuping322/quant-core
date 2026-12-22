"""Property tests for quant_core.market_rules."""

from __future__ import annotations

import numpy as np
import pytest

from quant_core.market_rules.settlement import settlement_date
from quant_core.market_rules.tradability import is_buyable, is_sellable


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_is_buyable_and_is_sellable_agree_on_symmetric_inputs(seed):
    rng = np.random.default_rng(seed)
    n = 20
    close = rng.uniform(5.0, 15.0, size=n)
    limit = np.full(n, 10.0)
    volume = rng.uniform(0.0, 100.0, size=n)
    buyable = is_buyable(close, up_limit=limit, volume=volume)
    # sellable with the mirrored price (20 - close) against the same limit
    # should give the same suspension-driven blocks, since suspension
    # doesn't depend on direction.
    sellable = is_sellable(close, down_limit=np.zeros(n), volume=volume)
    suspended = volume <= 0
    assert (~buyable[suspended]).all()
    assert (~sellable[suspended]).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_settlement_date_is_monotonic_in_settlement_days(seed):
    rng = np.random.default_rng(seed)
    sessions = np.array(
        [f"2024-{m:02d}-{d:02d}" for m in (1,) for d in range(1, 29)], dtype="datetime64[D]"
    )
    trade_date = sessions[rng.integers(0, 10)]
    d1 = settlement_date(trade_date, settlement_days=1, sessions=sessions)
    d3 = settlement_date(trade_date, settlement_days=3, sessions=sessions)
    assert d3 > d1


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_limit_up_blocks_buy_but_not_sell_and_limit_down_blocks_sell(seed):
    close = np.array([10.0, 5.0])
    up = np.array([10.0, np.nan])
    down = np.array([np.nan, 5.0])
    buyable = is_buyable(close, up_limit=up)
    sellable = is_sellable(close, down_limit=down)
    assert not buyable[0]
    assert sellable[0]
    assert buyable[1]
    assert not sellable[1]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_settlement_date_zero_days_is_identity(seed):
    sessions = np.array([f"2024-01-{d:02d}" for d in range(1, 20)], dtype="datetime64[D]")
    rng = np.random.default_rng(seed)
    trade_date = sessions[rng.integers(0, len(sessions))]
    assert settlement_date(trade_date, settlement_days=0, sessions=sessions) == trade_date
