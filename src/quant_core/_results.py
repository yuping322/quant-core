"""Shared immutable result value objects.

Only added when a function needs to return more than one number with clear
field-level meaning. Do not use bare tuples for multi-value returns
(see docs/api-design.md section 2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DrawdownResult:
    """Drawdown series plus summary scalars.

    Attributes
    ----------
    series : pd.Series
        Drawdown at each point, in [-1, 0] as a fraction of the running peak.
    max_drawdown : float
        Most negative value in ``series``.
    trough_index : object
        Index label at which the max drawdown occurred.
    recovery_periods : int | None
        Number of periods from trough back to the prior peak, or None if the
        series has not recovered by its last observation.
    """

    series: object
    max_drawdown: float
    trough_index: object
    recovery_periods: int | None


@dataclass(frozen=True)
class ICSummary:
    """Summary statistics for a cross-sectional IC time series."""

    ic_series: object
    mean: float
    std: float
    ir: float
    positive_ratio: float
    n_periods: int


@dataclass(frozen=True)
class SplitFold:
    """One train/test fold from a time-ordered split.

    Attributes
    ----------
    train_start, train_end : int
        Half-open ``[train_start, train_end)`` integer position range for
        the training set (suitable for ``.iloc[train_start:train_end]``).
    test_start, test_end : int
        Half-open ``[test_start, test_end)`` integer position range for
        the test set. ``test_start`` already reflects any purge gap;
        ``train_end`` already reflects any embargo shrinkage -- both
        splitters guarantee ``train_end <= test_start``.
    """

    train_start: int
    train_end: int
    test_start: int
    test_end: int


@dataclass(frozen=True)
class RegressionResult:
    """Result of a single cross-sectional or time-series OLS fit."""

    residuals: object
    params: object
    r_squared: float
    n_obs: int


@dataclass(frozen=True)
class OptimizationResult:
    """Solved portfolio weights plus solver diagnostics.

    Attributes
    ----------
    weights : np.ndarray
        Solved weights, summing to 1 up to solver tolerance.
    objective_value : float
        The optimizer's objective at ``weights`` (portfolio variance for
        minimum-variance and risk-budget weights; the mean-variance
        utility ``w'mu - 0.5*risk_aversion*w'Sigma*w`` for mean-variance
        weights).
    converged : bool
        Whether the solver reported a clean optimum, as opposed to an
        inaccurate/degraded one.
    iterations : int
        Solver iteration count for iterative methods (risk-budget's
        cyclical coordinate descent); 0 for cvxpy-backed solvers, which do
        not expose a uniform iteration count across backends -- use
        ``converged`` instead.
    """

    weights: object
    objective_value: float
    converged: bool
    iterations: int


@dataclass(frozen=True)
class FillResult:
    """A single reference fill: quantity filled and its notional value.

    Attributes
    ----------
    filled_quantity : float
        Signed quantity actually filled (positive = buy, negative =
        sell) -- may be smaller in magnitude than requested if liquidity
        was limited.
    notional : float
        ``filled_quantity * price`` -- signed, same convention.
    """

    filled_quantity: float
    notional: float


@dataclass(frozen=True)
class BacktestResult:
    """Output of a vectorized weights-and-returns backtest.

    Attributes
    ----------
    gross_returns : pd.Series
        Per-period portfolio return before costs.
    net_returns : pd.Series
        Per-period portfolio return after costs (equal to
        ``gross_returns`` when no cost model was given).
    nav : pd.Series
        Cumulative net asset value from ``net_returns``
        (:func:`quant_core.evaluation.performance.cumulative_nav`).
    turnover : pd.Series
        Per-period one-way turnover (``sum(|delta weight|) / 2``, the
        same convention as
        :func:`quant_core.evaluation.performance.turnover`).
    """

    gross_returns: object
    net_returns: object
    nav: object
    turnover: object


@dataclass(frozen=True)
class ReconciliationResult:
    """Result of comparing a vectorized and an event-driven backtest path.

    Attributes
    ----------
    matches : bool
        Whether every compared point is within ``tolerance``.
    max_abs_diff : float
        The largest absolute difference found (``0.0`` if the compared
        series are empty).
    n_compared : int
        Number of points compared.
    """

    matches: bool
    max_abs_diff: float
    n_compared: int


@dataclass(frozen=True)
class AlphaOutput:
    """One alpha/insight prediction, LEAN Algorithm Framework style: a
    score alone is not enough to compare or combine predictions from
    different sources -- horizon and confidence matter too.

    Attributes
    ----------
    score : float
        The prediction itself (direction and/or magnitude; this module
        does not constrain its scale -- a caller combining several
        ``AlphaOutput``s from different sources is responsible for
        putting them on a comparable scale first, e.g. via
        :func:`quant_core.signals.ranking.long_short_quantiles` or a
        cross-sectional z-score).
    direction : int
        ``{-1, 0, 1}`` -- long, flat, short. Kept alongside ``score``
        (rather than inferring it from the score's sign) since a
        magnitude-only score convention (e.g. an always-positive
        confidence-like score with direction carried separately) is
        also common.
    horizon : int
        Number of periods this prediction is expected to hold (the same
        unit as the caller's own bar/period convention -- this module
        does not know if that means days, bars, or something else).
    confidence : float
        In ``[0, 1]``. ``0`` means "no information" and ``1`` means
        "certain" -- consumers (e.g. combining several alphas) should
        treat a ``0``-confidence output as contributing nothing.
    known_at : object
        Timestamp (or comparable orderable value) at which this
        prediction became knowable -- the PIT anchor consumers should
        filter/join against, never a "just trust me" implicit "now".
    valid_until : object
        Timestamp (or comparable orderable value) after which this
        prediction should no longer be acted on. May equal ``known_at``
        plus ``horizon`` periods, but is not derived automatically here
        since periods-to-timestamp conversion needs a calendar this
        module does not have (see :func:`quant_core.timeseries.calendar.shift_sessions`).

    Raises
    ------
    ValueError
        At construction, if ``direction`` is not one of ``-1, 0, 1``, if
        ``horizon`` is negative or not integral (a fractional "number of
        periods" has no meaning under this module's own period-count
        convention), if ``confidence`` is outside ``[0, 1]``, or if
        ``valid_until`` precedes ``known_at`` -- validated here (once, at
        the boundary) rather than by every function that later consumes
        an ``AlphaOutput``.
    """

    score: float
    direction: int
    horizon: int
    confidence: float
    known_at: object
    valid_until: object

    def __post_init__(self) -> None:
        if self.direction not in (-1, 0, 1):
            raise ValueError(
                f"AlphaOutput.direction must be one of -1, 0, 1, got {self.direction!r}"
            )
        if (
            not isinstance(self.horizon, (int, float))
            or isinstance(self.horizon, bool)
            or not math.isfinite(self.horizon)
            or self.horizon < 0
            or self.horizon != int(self.horizon)
        ):
            raise ValueError(
                f"AlphaOutput.horizon must be a non-negative integer, got {self.horizon!r}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"AlphaOutput.confidence must be in [0, 1], got {self.confidence!r}")
        # known_at/valid_until are typed `object` (any orderable value the
        # caller uses, e.g. int or pd.Timestamp) -- mypy can't verify `<`
        # across an unconstrained type, but the comparison itself is the
        # whole point of this check.
        if self.valid_until < self.known_at:  # type: ignore[operator]
            raise ValueError(
                f"AlphaOutput.valid_until ({self.valid_until!r}) must not precede "
                f"known_at ({self.known_at!r})"
            )


@dataclass(frozen=True)
class BrinsonAttributionResult:
    """Brinson-Hood-Beebower performance attribution decomposition.

    Attributes
    ----------
    total_return : float
        Mean portfolio-minus-benchmark return across periods.
    allocation_return, selection_return, interaction_return : float
        The three effects; sum to ``total_return`` up to floating-point
        tolerance -- the decomposition's defining identity.
    allocation_by_group, selection_by_group, interaction_by_group : np.ndarray
        Per-group (e.g. per-sector) mean effect, length ``n_groups``; each
        sums (across groups) to its corresponding ``*_return`` field.
    """

    total_return: float
    allocation_return: float
    selection_return: float
    interaction_return: float
    allocation_by_group: object
    selection_by_group: object
    interaction_by_group: object


@dataclass(frozen=True)
class FactorAttributionResult:
    """Time-series OLS factor-return attribution.

    Attributes
    ----------
    alpha_annualized : float
        Annualized intercept: portfolio return unexplained by any factor.
    factor_loadings : np.ndarray
        Estimated per-factor betas (unannualized regression coefficients),
        length ``n_factors``.
    factor_contributions : np.ndarray
        Each factor's annualized mean contribution to portfolio return at
        its estimated loading (``beta_i * mean(factor_i) *
        periods_per_year``), length ``n_factors``.
    r_squared : float
        Fraction of excess-return variance explained by the factors.
    residual_volatility : float
        Annualized standard deviation of the regression residuals.
    """

    alpha_annualized: float
    factor_loadings: object
    factor_contributions: object
    r_squared: float
    residual_volatility: float
