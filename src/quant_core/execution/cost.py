"""Trading cost and market-impact formulas: participation-based impact,
Almgren-Chriss impact, turnover cost, ADV-tiered slippage, and capacity
estimation.

Ports analysis_v2/backtesting/market_impact.py (``estimate_market_impact``,
``estimate_market_impact_series``, ``almgren_chriss_impact_bps``,
``compute_turnover_cost``, ``estimate_capacity``) and the pure-formula half
of analysis_v2/backtesting/cost_model.py's ``_adv_tier_slippage_bps``. See
docs/migration/inventory.md section 3, B14 and section 4's split
principle: "拆分原则：公式归确定型，口径归语义型" (formulas are
deterministic and belong in core; which table to use is a business
convention and stays in the consuming repository).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def participation_impact(
    trade_value: float, adv: float, annualized_volatility: float, *, periods_per_year: float
) -> float:
    """Simple participation-based market impact, as a fraction of trade value:
    ``daily_vol * sqrt(min(trade_value / adv, 1.0))``, where
    ``daily_vol = annualized_volatility / sqrt(periods_per_year)``.

    ``0.0`` if ``adv`` or ``trade_value`` is non-positive. Matches
    market_impact.py::estimate_market_impact, generalized from the
    source's hardcoded ``sqrt(252)`` to a required ``periods_per_year`` --
    the same treatment given to every other annualization site in
    quant_core (docs/versioning.md section 7; the source itself hardcoded
    252 across nine call sites in indicators.py alone, per
    docs/migration/technical-spec.md section 3.2). Pass
    ``periods_per_year=252`` to reproduce the source exactly.
    """
    if adv <= 0 or trade_value <= 0:
        return 0.0
    daily_vol = annualized_volatility / np.sqrt(periods_per_year)
    participation = trade_value / adv
    return float(daily_vol * np.sqrt(min(participation, 1.0)))


def participation_impact_series(
    trade_values: pd.Series,
    adv_series: pd.Series,
    vol_series: pd.Series,
    *,
    periods_per_year: float,
) -> pd.Series:
    """Vectorized :func:`participation_impact` across a symbol-indexed panel.

    ``adv_series`` entries of exactly 0 are treated as missing (impact is
    NaN for that symbol, not a division-by-zero error) -- unlike the
    scalar :func:`participation_impact`, which returns 0.0 for
    non-positive ``adv``. This mirrors market_impact.py::
    estimate_market_impact_series exactly: the scalar and series forms
    disagree on this edge case in the source itself, not a divergence
    introduced by this port. Pass ``periods_per_year=252`` to reproduce
    the source exactly (see :func:`participation_impact`'s docstring for
    why this parameter has no default).
    """
    daily_vol = vol_series / np.sqrt(periods_per_year)
    participation = trade_values / adv_series.replace(0, np.nan)
    participation = participation.clip(upper=1.0)
    return daily_vol * np.sqrt(participation)


def almgren_chriss_impact(
    trade_value: float,
    adv_20d: float,
    daily_volatility: float,
    *,
    eta: float = 0.142,
    gamma: float = 2.5e-6,
) -> float:
    """Almgren-Chriss temporary + permanent market impact, in bps.

    ``temporary = eta * daily_volatility * sqrt(participation)``,
    ``permanent = gamma * participation``, ``participation = trade_value /
    adv_20d``. ``0.0`` if ``adv_20d`` or ``trade_value`` is non-positive.
    ``eta``/``gamma`` default to the source's A-share calibration; matches
    market_impact.py::almgren_chriss_impact_bps exactly.
    """
    if adv_20d <= 0 or trade_value <= 0:
        return 0.0
    participation = trade_value / adv_20d
    temp_impact = eta * daily_volatility * np.sqrt(participation)
    perm_impact = gamma * participation
    return float((temp_impact + perm_impact) * 10000.0)


def turnover_cost(
    weights_before: pd.Series,
    weights_after: pd.Series,
    prices: pd.Series,
    adv_20d: pd.Series,
    volatility: pd.Series,
    aum: float,
    *,
    commission_bps: float = 3.0,
    stamp_duty_bps: float = 5.0,
) -> float:
    """Total rebalance transaction cost (fixed costs + Almgren-Chriss
    market impact), in bps of AUM.

    For every symbol whose weight changes by at least ``1e-10``: a fixed
    cost of ``commission_bps`` on every leg plus ``stamp_duty_bps`` on sell
    legs only (``weights_after < weights_before``) applied to the traded
    value's share of AUM, plus :func:`almgren_chriss_impact` on the traded
    value (skipped if that symbol's ``adv_20d`` is non-positive or
    missing; a missing ``volatility`` entry falls back to ``0.02``).
    Matches market_impact.py::compute_turnover_cost exactly, including
    its signature: ``prices`` is accepted but never read in the source
    either -- it is kept here rather than dropped, per extraction
    discipline (fixing/cleaning up the source mid-port is a separate,
    reviewable decision, not something to slip in silently while
    porting).
    """
    all_symbols = set(weights_before.index) | set(weights_after.index)
    total_cost_bps = 0.0

    for sym in all_symbols:
        w_before = weights_before.get(sym, 0.0)
        w_after = weights_after.get(sym, 0.0)
        if abs(w_after - w_before) < 1e-10:
            continue

        trade_value = abs(w_after - w_before) * aum

        stamp_bps = stamp_duty_bps if w_after < w_before else 0.0
        fixed_cost = (commission_bps + stamp_bps) / 10000.0
        total_cost_bps += trade_value / aum * 10000 * fixed_cost

        adv = adv_20d.get(sym, 0.0)
        vol = volatility.get(sym, 0.02)
        if adv > 0:
            impact = almgren_chriss_impact(trade_value, adv, vol)
            total_cost_bps += impact * (trade_value / aum)

    return total_cost_bps


def tiered_slippage(
    adv_percentile: np.ndarray,
    *,
    tiers: Sequence[tuple[float, float]],
    default_bps: float,
) -> np.ndarray:
    """ADV-percentile-tiered slippage lookup, in bps.

    ``tiers`` is a sequence of ``(threshold, bps)`` pairs; the returned
    bps for each element is the ``bps`` of the highest ``threshold`` that
    element's percentile meets or exceeds, or ``default_bps`` if it meets
    none. ``tiers`` need not be pre-sorted -- thresholds are applied from
    lowest to highest so the highest matching threshold always wins,
    regardless of input order.

    ``tiers`` and ``default_bps`` never have defaults: the source
    hardcoded a specific five-tier A-share table (``>=0.9->15,
    >=0.7->25, >=0.5->35, >=0.3->50, else->80``) that is a business
    convention, not a universal formula -- per docs/migration/
    inventory.md section 4's split principle, the *lookup mechanism* is
    deterministic and belongs here, but *which table* is semantics-
    determined and stays with the caller. Matches the lookup logic of
    cost_model.py::_adv_tier_slippage_bps exactly, generalized from its
    hardcoded table to an explicit parameter.
    """
    bps = np.full_like(adv_percentile, default_bps, dtype=float)
    for threshold, value in sorted(tiers, key=lambda t: t[0]):
        bps = np.where(adv_percentile >= threshold, value, bps)
    return bps


def estimate_capacity(
    baseline_sharpe: float,
    aum_scenarios: Sequence[float],
    sharpe_decay: Sequence[float],
    *,
    max_decay_pct: float = 0.30,
) -> float | None:
    """Estimate strategy capacity: the AUM at which Sharpe first decays
    below ``baseline_sharpe * (1 - max_decay_pct)``.

    ``aum_scenarios``/``sharpe_decay`` must be aligned, ascending-AUM
    scenario points. Returns the first scenario's AUM directly if it
    already breaches the threshold; otherwise linearly interpolates
    between the last passing and first failing scenario. Returns ``None``
    if no scenario breaches the threshold. Matches
    market_impact.py::estimate_capacity exactly.
    """
    threshold = baseline_sharpe * (1 - max_decay_pct)
    for i, aum in enumerate(aum_scenarios):
        if sharpe_decay[i] < threshold:
            if i == 0:
                return aum
            prev_aum = aum_scenarios[i - 1]
            prev_sharpe = sharpe_decay[i - 1]
            curr_sharpe = sharpe_decay[i]
            ratio = (
                (threshold - curr_sharpe) / (prev_sharpe - curr_sharpe)
                if prev_sharpe != curr_sharpe
                else 0.5
            )
            return prev_aum + ratio * (aum - prev_aum)
    return None
