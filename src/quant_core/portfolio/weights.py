"""Simple heuristic portfolio weight allocations.

``equal_weight`` and ``inverse_volatility_weights`` are Lift extractions
of the diversified-baseline formulas analysis_v2 uses to seed its
solver-based optimizers -- e.g. ``inverse_volatility_weights`` matches the
``x0`` initial-guess formula in
analysis_v2/backtesting/optimization.py::risk_parity_optimization
(``inv_vols = np.where(vols > 0, 1.0 / vols, 1.0); x0 = inv_vols /
inv_vols.sum()``) exactly. See docs/migration/inventory.md section 3, B6.

Solver-based allocations (``minimum_variance_weights``, ``mean_variance_weights``,
``risk_budget_weights``) were deliberately not ported in this batch -- see
CHANGELOG.md's B6 scope note -- and now live in
:mod:`quant_core.portfolio.optimization` (Batch 17).
"""

from __future__ import annotations

import numpy as np

from quant_core._validate import require_finite


def equal_weight(n: int) -> np.ndarray:
    """``n`` equal weights summing to 1.0 (``1/n`` each).

    Raises
    ------
    ValueError
        If ``n <= 0``.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    return np.full(n, 1.0 / n)


def inverse_volatility_weights(vols: np.ndarray) -> np.ndarray:
    """Weights inversely proportional to each asset's volatility,
    normalized to sum to 1.0.

    An asset with non-positive volatility is treated as if it had
    volatility 1.0 (matching the source's ``np.where(vols > 0, 1.0/vols,
    1.0)`` fallback) rather than raising or producing an infinite weight
    -- this only matters for degenerate/placeholder inputs, since a real
    volatility estimate is never exactly zero or negative. NaN volatilities
    raise rather than silently receiving unit weight.
    """
    require_finite(vols, name="inverse_volatility_weights: vols")
    with np.errstate(divide="ignore"):
        inv_vols = np.where(vols > 0, 1.0 / vols, 1.0)
    return inv_vols / inv_vols.sum()
