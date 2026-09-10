from __future__ import annotations

import numpy as np
import pytest

from quant_core.market_rules.settlement import sellable_quantity, settlement_date

SESSIONS = np.array(
    ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"],
    dtype="datetime64[D]",
)


def test_settlement_date_t_plus_1():
    result = settlement_date(np.datetime64("2024-01-02"), settlement_days=1, sessions=SESSIONS)
    assert result == np.datetime64("2024-01-03")


def test_settlement_date_skips_weekend_gap_in_sessions():
    # 2024-01-05 (Fri) + T+1 -> 2024-01-08 (Mon), the weekend is just absent from `sessions`.
    result = settlement_date(np.datetime64("2024-01-05"), settlement_days=1, sessions=SESSIONS)
    assert result == np.datetime64("2024-01-08")


def test_settlement_date_array_input():
    dates = np.array(["2024-01-02", "2024-01-03"], dtype="datetime64[D]")
    result = settlement_date(dates, settlement_days=2, sessions=SESSIONS)
    np.testing.assert_array_equal(result, np.array(["2024-01-04", "2024-01-05"], dtype="datetime64[D]"))


def test_settlement_date_rejects_non_session_trade_date():
    with pytest.raises(ValueError):
        settlement_date(np.datetime64("2024-01-06"), settlement_days=1, sessions=SESSIONS)  # a Saturday


def test_settlement_date_rejects_out_of_range():
    with pytest.raises(ValueError):
        settlement_date(np.datetime64("2024-01-09"), settlement_days=1, sessions=SESSIONS)


def test_settlement_date_rejects_negative_settlement_days():
    with pytest.raises(ValueError):
        settlement_date(np.datetime64("2024-01-02"), settlement_days=-1, sessions=SESSIONS)


def test_sellable_quantity_hand_computed():
    lots = [
        (np.datetime64("2024-01-02"), 100.0),
        (np.datetime64("2024-01-04"), 50.0),
    ]
    # settlement (T+1): 01-02 -> 01-03 (settled by 01-03); 01-04 -> 01-05 (not yet by 01-03)
    result = sellable_quantity(lots, as_of=np.datetime64("2024-01-03"), settlement_days=1, sessions=SESSIONS)
    assert result == 100.0


def test_sellable_quantity_all_settled():
    lots = [(np.datetime64("2024-01-02"), 100.0), (np.datetime64("2024-01-03"), 50.0)]
    result = sellable_quantity(lots, as_of=np.datetime64("2024-01-08"), settlement_days=1, sessions=SESSIONS)
    assert result == 150.0


def test_sellable_quantity_empty_lots():
    assert sellable_quantity([], as_of=np.datetime64("2024-01-03"), settlement_days=1, sessions=SESSIONS) == 0.0
