"""Reference fill models: clamping a desired signed trade quantity to
available liquidity, at a single reference price or against a bar's
traded volume.

docs/domains/08-execution.md's own preamble warns that order type, side,
bid/ask/OHLC, trading sessions, and partial fills all change the answer,
and its reference signatures (``fill_at_price(order, price, *,
available_quantity=None)``, ``participation_fill(order, bar,
participation_rate)``) are not fully specified for that reason. To stay
admissible as Tier 1 (ADR-0006) without guessing at that unresolved
business shape, both functions here take plain signed floats instead of
an ``Order``/``bar`` object, and neither reads an OHLC field to infer
"the" price -- ``participation_fill`` takes the bar's volume directly,
never a price, so it carries no OHLC-field ambiguity at all. These are
pure liquidity clamps: no spread, slippage, or partial-fill-over-time
logic (that is :mod:`quant_core.execution.cost`'s and a future business-
layer concern), which is why price does not affect the filled quantity
in :func:`fill_at_price` -- it is used only to report the fill's notional
value.
"""

from __future__ import annotations

from quant_core._results import FillResult
from quant_core._validate import require_finite, require_non_negative


def fill_at_price(
    quantity: float, price: float, *, available_quantity: float | None = None
) -> FillResult:
    """Fill ``quantity`` (positive = buy, negative = sell) at ``price``,
    clamped in magnitude to ``available_quantity`` if given (``None``
    means unlimited liquidity -- fully filled).

    Returns a :class:`~quant_core._results.FillResult` with the signed
    filled quantity and its notional value (``filled_quantity * price``).

    Raises
    ------
    ValueError
        If ``quantity``, ``price``, or ``available_quantity`` (when given)
        is NaN or inf, if ``price`` is not positive, or if
        ``available_quantity`` is negative. NaN is rejected explicitly
        rather than left to a bare ``<= 0``/``< 0`` comparison: a NaN
        always compares ``False`` there, so it would otherwise silently
        pass through and be interpreted as "fully filled" (Python's
        ``min`` keeps its first argument when compared against NaN).
    """
    require_finite(quantity, name="fill_at_price: quantity")
    require_finite(price, name="fill_at_price: price")
    if price <= 0:
        raise ValueError(f"price must be positive, got {price}")
    if available_quantity is None:
        filled = float(quantity)
    else:
        require_finite(available_quantity, name="fill_at_price: available_quantity")
        if available_quantity < 0:
            raise ValueError(f"available_quantity must be non-negative, got {available_quantity}")
        sign = 0.0 if quantity == 0 else (1.0 if quantity > 0 else -1.0)
        filled = sign * min(abs(quantity), available_quantity)
    return FillResult(filled_quantity=float(filled), notional=float(filled) * price)


def participation_fill(quantity: float, bar_volume: float, *, participation_rate: float) -> float:
    """Fill ``quantity`` (positive = buy, negative = sell) clamped in
    magnitude to ``participation_rate * bar_volume``.

    Returns the signed filled quantity. No price is involved -- see the
    module docstring for why ``bar_volume`` is taken directly rather than
    an OHLCV bar object.

    Raises
    ------
    ValueError
        If ``quantity`` or ``bar_volume`` is NaN or inf, if ``bar_volume``
        is negative, or if ``participation_rate`` is not in ``(0, 1]``.
    """
    require_finite(quantity, name="participation_fill: quantity")
    require_non_negative(bar_volume, name="participation_fill: bar_volume")
    if not 0.0 < participation_rate <= 1.0:
        raise ValueError(f"participation_rate must be in (0, 1], got {participation_rate}")
    limit = participation_rate * bar_volume
    sign = 0.0 if quantity == 0 else (1.0 if quantity > 0 else -1.0)
    return float(sign * min(abs(quantity), limit))
