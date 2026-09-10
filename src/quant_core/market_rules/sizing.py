"""Order-quantity regularization against exchange-defined units: lot
rounding and minimum-order-value filtering.

``round_to_lot`` is a re-export of
:func:`quant_core.execution.sizing.round_lots` (same rounding math), not a
separate implementation -- docs/domains/11-market-rules.md notes the two
functions differ only in *where the size parameter comes from*
("此处的规整依据是交易所允许的最小单位, execution 的规整依据是策略自身的
下单粒度... 实现可共享"), so this module names the exchange-facing use
case without duplicating the arithmetic.
"""

from __future__ import annotations

import numpy as np

from quant_core._validate import require_finite, require_non_negative
from quant_core.execution.sizing import round_lots as round_to_lot

__all__ = ["meets_minimum", "round_to_lot"]


def meets_minimum(quantities: np.ndarray, prices: np.ndarray, *, minimum_value: float) -> np.ndarray:
    """Whether each trade's notional value (``abs(quantity) * price``)
    meets ``minimum_value`` -- a boolean judgment, unlike
    :func:`quant_core.execution.sizing.filter_minimum_notional`'s filtered
    array: this module answers "can this order be placed at all", the
    caller decides what to do about a ``False``.

    Raises
    ------
    ValueError
        If the shapes disagree, if ``quantities``/``prices`` contain
        NaN/inf, or if ``minimum_value`` is negative or non-finite.
    """
    q = np.asarray(quantities, dtype=float)
    p = np.asarray(prices, dtype=float)
    if q.shape != p.shape:
        raise ValueError(f"quantities shape {q.shape} does not match prices shape {p.shape}")
    require_finite(q, name="meets_minimum: quantities")
    require_finite(p, name="meets_minimum: prices")
    require_non_negative(minimum_value, name="meets_minimum: minimum_value")
    return np.abs(q) * p >= minimum_value
