"""Time-series factor-return attribution: OLS regression of portfolio
excess returns on a set of factor return series.

Ports the deterministic core of analysis_v2/backtesting/attribution.py::
factor_attribution -- ``R_p - R_f = alpha + sum(beta_i * F_i) + epsilon``
is ordinary least squares, a closed-form linear-algebra computation, not
a business convention. Solved here via ``np.linalg.lstsq`` rather than a
statsmodels dependency and differential-tested against statsmodels' OLS
as an independent oracle -- the same treatment already given to
:func:`quant_core.evaluation.benchmark.alpha_beta`. The source's
``_MIN_OBS_FOR_REGRESSION = 20`` business-convention threshold and its
"return zeros on failure" fallback are not reproduced (docs/versioning.md
section 7's "no silent business default"; a numerically-underdetermined
regression raises here instead of silently reporting all-zero results).
"""

from __future__ import annotations

import numpy as np

from quant_core._results import FactorAttributionResult
from quant_core._validate import require_finite, require_positive
from quant_core.evaluation._rates import annual_risk_free_to_period_rate


def factor_return_attribution(
    portfolio_returns: np.ndarray,
    factor_returns: np.ndarray,
    *,
    periods_per_year: float,
    risk_free_rate: float = 0.0,
) -> FactorAttributionResult:
    """OLS factor-return attribution: ``portfolio_returns - rf_daily =
    alpha + factor_returns @ beta + residual``.

    ``factor_returns`` is an ``(n_periods, n_factors)`` matrix (or a
    length-``n_periods`` 1D array for a single factor);
    ``portfolio_returns`` is length ``n_periods``. ``alpha_annualized`` is
    ``alpha_daily * periods_per_year``; ``factor_loadings`` are the raw
    per-factor betas; ``factor_contributions[i] = factor_loadings[i] *
    mean(factor_returns[:, i]) * periods_per_year`` -- each factor's
    annualized mean contribution to portfolio return at its estimated
    loading.

    ``risk_free_rate`` is annualized and converted to a per-period rate
    via ``(1 + risk_free_rate) ** (1 / periods_per_year) - 1`` before
    subtracting from ``portfolio_returns`` (matches
    analysis_v2/backtesting/attribution.py::factor_attribution's
    compounding convention, generalized from its hardcoded 252 to a
    required ``periods_per_year`` -- see docs/versioning.md section 7).
    ``risk_free_rate`` itself keeps a ``0.0`` numeraire default (like
    :func:`quant_core.portfolio.optimization.maximum_sharpe_weights`'s
    ``risk_free``), not the source's ``0.03`` -- unlike
    ``periods_per_year``, a risk-free rate assumption is not something
    this port treats as needing to be forced explicit everywhere else in
    quant_core.

    Raises
    ------
    ValueError
        If ``portfolio_returns`` and ``factor_returns`` have mismatched
        lengths, or if there are fewer than ``n_factors + 2`` observations
        (the minimum for the regression to have any residual degrees of
        freedom left).
    """
    y = np.asarray(portfolio_returns, dtype=float)
    x = np.asarray(factor_returns, dtype=float)
    require_finite(y, name="factor_return_attribution: portfolio_returns")
    require_finite(x, name="factor_return_attribution: factor_returns")
    require_positive(periods_per_year, name="factor_return_attribution: periods_per_year")
    require_finite(risk_free_rate, name="factor_return_attribution: risk_free_rate")
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if y.shape[0] != x.shape[0]:
        raise ValueError(
            f"portfolio_returns length {y.shape[0]} does not match factor_returns rows {x.shape[0]}"
        )
    n_obs, n_factors = x.shape
    if n_obs < n_factors + 2:
        raise ValueError(
            f"need at least {n_factors + 2} observations for {n_factors} factors, got {n_obs}"
        )

    daily_rf = annual_risk_free_to_period_rate(risk_free_rate, periods_per_year=periods_per_year)
    y_excess = y - daily_rf

    design = np.column_stack([np.ones(n_obs), x])
    coeffs, _, _, _ = np.linalg.lstsq(design, y_excess, rcond=None)
    alpha_daily = float(coeffs[0])
    betas = coeffs[1:]

    residuals = y_excess - design @ coeffs
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_excess - y_excess.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    factor_contributions = betas * x.mean(axis=0) * periods_per_year
    residual_volatility = float(np.std(residuals, ddof=1)) * np.sqrt(periods_per_year)

    return FactorAttributionResult(
        alpha_annualized=alpha_daily * periods_per_year,
        factor_loadings=betas,
        factor_contributions=factor_contributions,
        r_squared=r_squared,
        residual_volatility=residual_volatility,
    )
