from __future__ import annotations

import pytest

from quant_core.accounting.ledger import apply_dividend, apply_fill, apply_split, realized_pnl
from quant_core.accounting.types import AccountState, Dividend, Fill, Position, Split


def _account(cash=10_000.0, positions=None):
    return AccountState(cash=cash, positions=positions or {})


def test_apply_fill_opens_new_long_position():
    account = _account()
    new_account, entry = apply_fill(account, Fill("AAA", 100.0, 10.0), fee=1.0)
    assert new_account.positions["AAA"] == Position(100.0, 10.0)
    assert entry.cash_delta == pytest.approx(-1001.0)
    assert entry.realized_pnl == 0.0
    assert new_account.cash == pytest.approx(10_000.0 - 1001.0)


def test_apply_fill_adds_to_position_averages_cost():
    account = _account(positions={"AAA": Position(100.0, 10.0)})
    new_account, entry = apply_fill(account, Fill("AAA", 100.0, 20.0), fee=0.0)
    # (100*10 + 100*20) / 200 = 15
    assert new_account.positions["AAA"].quantity == pytest.approx(200.0)
    assert new_account.positions["AAA"].avg_cost == pytest.approx(15.0)
    assert entry.realized_pnl == 0.0


def test_apply_fill_partial_close_realizes_pnl_keeps_avg_cost():
    account = _account(positions={"AAA": Position(100.0, 10.0)})
    new_account, entry = apply_fill(account, Fill("AAA", -40.0, 15.0), fee=0.0)
    assert new_account.positions["AAA"].quantity == pytest.approx(60.0)
    assert new_account.positions["AAA"].avg_cost == pytest.approx(10.0)
    assert entry.realized_pnl == pytest.approx(40.0 * (15.0 - 10.0))


def test_apply_fill_exact_close_removes_position():
    account = _account(positions={"AAA": Position(100.0, 10.0)})
    new_account, entry = apply_fill(account, Fill("AAA", -100.0, 12.0), fee=0.0)
    assert "AAA" not in new_account.positions
    assert entry.realized_pnl == pytest.approx(100.0 * (12.0 - 10.0))


def test_apply_fill_flip_realizes_on_old_and_opens_new_at_fill_price():
    account = _account(positions={"AAA": Position(100.0, 10.0)})
    new_account, entry = apply_fill(account, Fill("AAA", -150.0, 12.0), fee=0.0)
    assert new_account.positions["AAA"].quantity == pytest.approx(-50.0)
    assert new_account.positions["AAA"].avg_cost == pytest.approx(12.0)
    assert entry.realized_pnl == pytest.approx(100.0 * (12.0 - 10.0))


def test_apply_fill_short_position_realizes_correctly_on_cover():
    account = _account(positions={"AAA": Position(-100.0, 10.0)})
    new_account, entry = apply_fill(account, Fill("AAA", 40.0, 8.0), fee=0.0)
    # covering below cost -> profit for a short
    assert entry.realized_pnl == pytest.approx(40.0 * (10.0 - 8.0))
    assert new_account.positions["AAA"].quantity == pytest.approx(-60.0)


def test_apply_fill_cash_identity_holds():
    account = _account(cash=5000.0, positions={"AAA": Position(50.0, 9.0)})
    new_account, entry = apply_fill(account, Fill("AAA", -20.0, 11.0), fee=2.5)
    assert new_account.cash == pytest.approx(account.cash + entry.cash_delta)


def test_apply_fill_fee_always_subtracted_regardless_of_side():
    account = _account()
    _, buy_entry = apply_fill(account, Fill("AAA", 10.0, 5.0), fee=1.0)
    _, sell_entry = apply_fill(
        _account(positions={"AAA": Position(10.0, 5.0)}), Fill("AAA", -10.0, 5.0), fee=1.0
    )
    assert buy_entry.cash_delta == pytest.approx(-51.0)
    assert sell_entry.cash_delta == pytest.approx(49.0)


def test_realized_pnl_standalone_matches_apply_fill():
    position = Position(100.0, 10.0)
    fill = Fill("AAA", -30.0, 14.0)
    assert realized_pnl(position, fill) == pytest.approx(30.0 * (14.0 - 10.0))


def test_apply_dividend_long_position_receives_cash():
    account = _account(positions={"AAA": Position(100.0, 10.0)})
    new_account, entry = apply_dividend(account, Dividend("AAA", 0.5))
    assert entry.cash_delta == pytest.approx(50.0)
    assert new_account.cash == pytest.approx(account.cash + 50.0)
    assert new_account.positions["AAA"] == account.positions["AAA"]  # unchanged


def test_apply_dividend_short_position_pays_cash():
    account = _account(positions={"AAA": Position(-100.0, 10.0)})
    _, entry = apply_dividend(account, Dividend("AAA", 0.5))
    assert entry.cash_delta == pytest.approx(-50.0)


def test_apply_dividend_no_position_is_noop():
    account = _account()
    new_account, entry = apply_dividend(account, Dividend("AAA", 1.0))
    assert entry.cash_delta == 0.0
    assert new_account.cash == account.cash


def test_apply_split_conserves_position_value():
    account = _account(positions={"AAA": Position(100.0, 10.0)})
    new_account, entry = apply_split(account, Split("AAA", 2.0))
    new_position = new_account.positions["AAA"]
    assert new_position.quantity == pytest.approx(200.0)
    assert new_position.avg_cost == pytest.approx(5.0)
    assert new_position.quantity * new_position.avg_cost == pytest.approx(
        account.positions["AAA"].quantity * account.positions["AAA"].avg_cost
    )
    assert entry.cash_delta == 0.0
    assert new_account.cash == account.cash


def test_apply_split_reverse_split():
    account = _account(positions={"AAA": Position(100.0, 10.0)})
    new_account, _ = apply_split(account, Split("AAA", 0.5))
    assert new_account.positions["AAA"] == Position(50.0, 20.0)


def test_apply_split_rejects_non_positive_ratio():
    account = _account(positions={"AAA": Position(100.0, 10.0)})
    with pytest.raises(ValueError):
        apply_split(account, Split("AAA", 0.0))
    with pytest.raises(ValueError):
        apply_split(account, Split("AAA", -1.0))


def test_apply_split_no_position_is_noop():
    account = _account()
    new_account, entry = apply_split(account, Split("AAA", 2.0))
    assert "AAA" not in new_account.positions
    assert entry.cash_delta == 0.0


def test_account_state_positions_are_immutable():
    account = _account(positions={"AAA": Position(1.0, 1.0)})
    with pytest.raises(TypeError):
        account.positions["AAA"] = Position(2.0, 2.0)


def test_apply_fill_does_not_mutate_original_account():
    account = _account(positions={"AAA": Position(100.0, 10.0)})
    apply_fill(account, Fill("AAA", 50.0, 20.0), fee=0.0)
    assert account.positions["AAA"] == Position(100.0, 10.0)
    assert account.cash == 10_000.0


def test_fill_rejects_non_positive_price():
    with pytest.raises(ValueError):
        Fill("AAA", 1.0, -10.0)
    with pytest.raises(ValueError):
        Fill("AAA", 1.0, 0.0)


def test_apply_fill_rejects_negative_fee():
    account = _account(cash=100.0)
    with pytest.raises(ValueError):
        apply_fill(account, Fill("AAA", 1.0, 10.0), fee=-5.0)


def test_fill_rejects_nan_quantity():
    with pytest.raises(ValueError):
        Fill("AAA", float("nan"), 10.0)


def test_fill_rejects_inf_price():
    with pytest.raises(ValueError):
        Fill("AAA", 1.0, float("inf"))


def test_apply_fill_rejects_nan_fee():
    account = _account(cash=100.0)
    with pytest.raises(ValueError):
        apply_fill(account, Fill("AAA", 1.0, 10.0), fee=float("nan"))


def test_dividend_rejects_nan_amount():
    with pytest.raises(ValueError):
        Dividend("AAA", float("nan"))


def test_split_rejects_nan_or_inf_ratio():
    with pytest.raises(ValueError):
        Split("AAA", float("nan"))
    with pytest.raises(ValueError):
        Split("AAA", float("inf"))


def test_position_rejects_nan():
    with pytest.raises(ValueError):
        Position(float("nan"), 10.0)


def test_account_state_rejects_nan_cash():
    with pytest.raises(ValueError):
        AccountState(cash=float("nan"), positions={})
