"""Pure state transitions: apply one event to an :class:`AccountState`,
get back a new state and a :class:`LedgerEntry` describing the change.

Cash identity (docs/domains/09-accounting.md's "会计恒等式"):
``cash_delta = -fill_notional - fee`` for a fill, ``+amount`` for a
dividend, ``0`` for a split -- every function here satisfies
``new_state.cash == old_state.cash + entry.cash_delta`` exactly.
"""

from __future__ import annotations

import math
from types import MappingProxyType

from quant_core.accounting.types import AccountState, Dividend, Fill, LedgerEntry, Position, Split


def _with_position(account: AccountState, symbol: str, position: Position) -> dict:
    positions = dict(account.positions)
    if position.quantity == 0.0:
        positions.pop(symbol, None)
    else:
        positions[symbol] = position
    return positions


def realized_pnl(position: Position, fill: Fill) -> float:
    """Realized P&L from applying ``fill`` against the existing
    ``position``, using average-cost costing (see
    :mod:`quant_core.accounting.types`'s module docstring).

    ``0.0`` when the fill opens a new position or adds to an existing one
    in the same direction (nothing closed yet). Otherwise: the portion of
    ``fill`` that closes existing quantity realizes
    ``closed_quantity * (fill.price - position.avg_cost) * sign(position.quantity)``
    -- positive for a long position sold above cost, or a short position
    covered below cost.
    """
    if position.quantity == 0.0 or (position.quantity > 0) == (fill.quantity > 0):
        return 0.0
    closed_quantity = min(abs(fill.quantity), abs(position.quantity))
    direction = 1.0 if position.quantity > 0 else -1.0
    return closed_quantity * (fill.price - position.avg_cost) * direction


def apply_fill(account: AccountState, fill: Fill, fee: float) -> tuple[AccountState, LedgerEntry]:
    """Apply a trade fill: update cash, update (or open, reduce, close, or
    flip) the position, and realize P&L on whatever portion of an
    opposite-direction existing position the fill closes.

    ``fee`` is always a cost (subtracted from cash), regardless of
    ``fill.quantity``'s sign.

    Raises
    ------
    ValueError
        If ``fee`` is NaN, inf, or negative -- a negative fee would be a
        rebate, which this function does not model; a real rebate is its
        own explicit event, not a sign flip on this parameter.
    """
    if not math.isfinite(fee):
        raise ValueError(f"apply_fill: fee must be finite, got {fee!r}")
    if fee < 0:
        raise ValueError(f"apply_fill: fee must be non-negative, got {fee!r}")
    existing = account.positions.get(fill.symbol, Position(0.0, 0.0))
    pnl = realized_pnl(existing, fill)
    new_quantity = existing.quantity + fill.quantity

    if existing.quantity == 0.0 or (existing.quantity > 0) == (fill.quantity > 0):
        # Opening or adding in the same direction: weighted-average the cost basis.
        new_avg_cost = (
            (existing.quantity * existing.avg_cost + fill.quantity * fill.price) / new_quantity
            if new_quantity != 0.0
            else 0.0
        )
    elif abs(fill.quantity) <= abs(existing.quantity):
        # Reducing or exactly closing: remaining quantity keeps its original basis.
        new_avg_cost = existing.avg_cost
    else:
        # Flipping through zero: the new (opposite-direction) position opens at the fill price.
        new_avg_cost = fill.price

    cash_delta = -fill.quantity * fill.price - fee
    new_positions = _with_position(account, fill.symbol, Position(new_quantity, new_avg_cost))
    new_account = AccountState(
        cash=account.cash + cash_delta, positions=MappingProxyType(new_positions)
    )
    return new_account, LedgerEntry(cash_delta=cash_delta, realized_pnl=pnl)


def apply_dividend(account: AccountState, dividend: Dividend) -> tuple[AccountState, LedgerEntry]:
    """Apply a per-share cash dividend: cash changes by
    ``position.quantity * dividend.amount_per_share`` (negative for a
    short position, which owes the dividend rather than receiving it).
    Does not change the position itself.
    """
    position = account.positions.get(dividend.symbol, Position(0.0, 0.0))
    cash_delta = position.quantity * dividend.amount_per_share
    new_account = AccountState(cash=account.cash + cash_delta, positions=account.positions)
    return new_account, LedgerEntry(cash_delta=cash_delta, realized_pnl=cash_delta)


def apply_split(account: AccountState, split: Split) -> tuple[AccountState, LedgerEntry]:
    """Apply a stock split: ``quantity *= ratio``, ``avg_cost /= ratio``
    -- conserves ``quantity * avg_cost`` (the position's total cost basis)
    exactly. No cash impact, no realized P&L.

    Raises
    ------
    ValueError
        If ``split.ratio`` is not strictly positive.
    """
    if split.ratio <= 0:
        raise ValueError(f"split ratio must be positive, got {split.ratio}")
    existing = account.positions.get(split.symbol, Position(0.0, 0.0))
    new_position = Position(existing.quantity * split.ratio, existing.avg_cost / split.ratio)
    new_positions = _with_position(account, split.symbol, new_position)
    new_account = AccountState(cash=account.cash, positions=MappingProxyType(new_positions))
    return new_account, LedgerEntry(cash_delta=0.0, realized_pnl=0.0)
