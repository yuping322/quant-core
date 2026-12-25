"""Shared conversions between annualized and per-period rates."""

from __future__ import annotations

from quant_core._validate import require_finite, require_positive


def annual_risk_free_to_period_rate(risk_free: float, *, periods_per_year: float) -> float:
    """Convert an annualized risk-free rate to an equivalent per-period rate.

    Uses geometric compounding: ``(1 + risk_free) ** (1 / periods_per_year) - 1``.
    """
    require_finite(risk_free, "annual_risk_free_to_period_rate: risk_free")
    require_positive(periods_per_year, "annual_risk_free_to_period_rate: periods_per_year")
    return (1.0 + risk_free) ** (1.0 / periods_per_year) - 1.0
