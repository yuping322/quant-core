"""Solver-based portfolio weight optimizers: minimum-variance, mean-variance,
and risk-budget (risk parity) allocation.

``weights.py`` covers B6's closed-form seeds (``equal_weight``,
``inverse_volatility_weights``) but its module docstring explicitly
deferred solver-based convergence to a later batch -- this module is that
batch. Ports the constrained-optimization half of
analysis_v2/backtesting/optimization.py (``mean_variance_optimization``,
``_mvo_solve``, ``risk_parity_optimization``). See
docs/migration/technical-spec.md section 2 and docs/domains/07-portfolio.md.

``minimum_variance_weights`` and ``mean_variance_weights`` are long-only
convex quadratic programs, solved with the optional ``solver`` extra
(cvxpy) -- without it they raise :class:`~quant_core.exceptions.NumericalError`
naming the missing extra rather than silently falling back to equal
weights (technical-spec section 2's explicit "not silently degrade" rule).
cvxpy is imported lazily inside each function body so importing
``quant_core`` itself never pulls it in (the CI dependency-leak probe).

``risk_budget_weights`` (equal risk contribution when ``budgets=None``) is
solved by cyclical coordinate descent on Spinu's convex reformulation
(Spinu 2013; Roncalli & Weisang 2012; Griveau-Billiotte 2013) -- a closed
per-coordinate update, no external solver dependency.

The source's ``risk_aversion: float = 1.0`` and (in `mean_variance_optimization`)
``use_shrinkage: bool = True`` silent defaults are not reproduced:
``risk_aversion`` is a risk-preference choice with no numerically-neutral
default (docs/versioning.md section 7), and shrinkage is a separate
decision left to the caller via :mod:`quant_core.risk.covariance` before
calling here -- this module takes a covariance matrix, not raw returns.

**Why there is no differential test against analysis_v2 here** (unlike
most B0-B16 ports): its SLSQP solver was found, while building this
batch's oracle comparison, to silently under-converge on realistic daily-
return-scale covariance matrices (variances ~1e-4) -- ``risk_parity_optimization``
returned ``converged=True`` after a single iteration with per-asset risk
contributions still ~20% apart (a risk-*parity* result that is not
parity), and ``mean_variance_optimization`` landed on a materially
suboptimal corner relative to this module's cvxpy solution on the same
inputs. Both report success; neither actually reached the optimum. Since
the whole point of an oracle is to be independently trustworthy, this
source is not one for these three functions -- correctness here instead
rests on closed-form analytic checks (diagonal-covariance minimum-variance
equals inverse-variance weighting; the unconstrained mean-variance
Lagrangian solution; equal-budget risk contributions verified against the
already-independently-tested :func:`quant_core.risk.contribution.risk_contribution`)
in ``tests/unit`` and ``tests/property``. See CHANGELOG.md's Batch 17
entry.

``minimum_variance_weights``, ``mean_variance_weights``,
``maximum_sharpe_weights`` and ``tracking_error_weights`` all accept the
same optional ``group_membership``/``group_bounds`` (per-group categorical
exposure bounds, e.g. industry membership), ``exposure_matrix``/
``exposure_bounds`` (continuous per-factor exposure bounds, e.g. beta or a
style-factor loading), and ``previous_weights``/``turnover_limit``
(one-way turnover cap, ``sum(|w - previous_weights|) / 2`` -- the same
convention as :func:`quant_core.evaluation.performance.turnover`) keyword
pairs, each member of a pair required together, plus a standalone
``max_weights`` (per-asset liquidity/ADV cap on ``|w|``, e.g. from
:func:`quant_core.execution.liquidity.max_participation_weights`), which
has no paired counterpart. ``mean_variance_weights``
additionally accepts ``turnover_penalty``, a soft cost-in-the-objective
alternative (or complement) to the hard ``turnover_limit`` cap, which only
requires ``previous_weights`` alongside it, not ``turnover_limit``.
``risk_budget_weights`` does not accept any of these: its
cyclical-coordinate-descent solver has no general mechanism for extra
linear constraints the way a QP solver does.
"""

from __future__ import annotations

import numpy as np

from quant_core._results import OptimizationResult
from quant_core._validate import require_finite
from quant_core.exceptions import InfeasibleError, NumericalError

_SOLVER_HINT = "install with: pip install 'quant-core[solver]'"


def _require_covariance(covariance: np.ndarray) -> np.ndarray:
    sigma = np.asarray(covariance, dtype=float)
    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1]:
        raise ValueError(f"covariance must be a square 2D array, got shape {sigma.shape}")
    require_finite(sigma, name="covariance")
    return sigma


def _extra_constraints(
    cp,
    w,
    scale,
    n: int,
    *,
    group_membership: np.ndarray | None,
    group_bounds: dict[object, tuple[float, float]] | None,
    previous_weights: np.ndarray | None,
    turnover_limit: float | None,
    exposure_matrix: np.ndarray | None = None,
    exposure_bounds: dict[int, tuple[float, float]] | None = None,
    max_weights: np.ndarray | None = None,
) -> list:
    """Build optional group-exposure, continuous-factor-exposure,
    turnover, and per-asset liquidity cvxpy constraints shared across the
    QP-based optimizers. ``w`` is the weight-like cvxpy expression being
    constrained and ``scale`` is either the Python float ``1.0``
    (direct-weight solvers) or a cvxpy scalar Variable (the ``k``
    normalizer in :func:`maximum_sharpe_weights`'s ``w = y / k``
    reparametrization) -- ``scale`` keeps every bound linear (e.g. ``lo *
    scale <= mask @ w``) instead of needing ``w`` already normalized,
    which is not available before the solve.

    ``group_membership``/``group_bounds`` are for categorical exposure
    (industry membership: each asset in exactly one group).
    ``exposure_matrix``/``exposure_bounds`` are for continuous exposure
    (beta, a style factor loading: every asset has a numeric loading, not
    a 0/1 membership) -- same constraint mechanism
    (``lo * scale <= column @ w <= hi * scale``), different input shape.
    ``max_weights`` is a per-asset liquidity cap on ``|w|`` (e.g. from
    :func:`quant_core.execution.liquidity.max_participation_weights`) --
    unlike the other three, it is a single array, not a paired
    lo/hi-with-a-mapping input, so it has no "given together" validation.
    """
    constraints: list = []

    if (group_membership is None) != (group_bounds is None):
        raise ValueError("group_membership and group_bounds must be given together")
    if group_membership is not None and group_bounds is not None:
        membership = np.asarray(group_membership)
        if membership.shape != (n,):
            raise ValueError(f"group_membership shape {membership.shape} does not match ({n},)")
        for group_id, (lo, hi) in group_bounds.items():
            mask = (membership == group_id).astype(float)
            if not mask.any():
                raise ValueError(
                    f"group_bounds has group {group_id!r} not present in group_membership"
                )
            constraints.append(mask @ w >= lo * scale)
            constraints.append(mask @ w <= hi * scale)

    if (exposure_matrix is None) != (exposure_bounds is None):
        raise ValueError("exposure_matrix and exposure_bounds must be given together")
    if exposure_matrix is not None and exposure_bounds is not None:
        exposures = np.asarray(exposure_matrix, dtype=float)
        if exposures.shape[0] != n:
            raise ValueError(f"exposure_matrix shape {exposures.shape} does not have {n} rows")
        for factor_idx, (lo, hi) in exposure_bounds.items():
            if not 0 <= factor_idx < exposures.shape[1]:
                raise ValueError(f"exposure_bounds has factor index {factor_idx} out of range")
            column = exposures[:, factor_idx]
            constraints.append(column @ w >= lo * scale)
            constraints.append(column @ w <= hi * scale)

    if (previous_weights is None) != (turnover_limit is None):
        raise ValueError("previous_weights and turnover_limit must be given together")
    if previous_weights is not None and turnover_limit is not None:
        prev = np.asarray(previous_weights, dtype=float)
        if prev.shape != (n,):
            raise ValueError(f"previous_weights shape {prev.shape} does not match ({n},)")
        constraints.append(cp.sum(cp.abs(w - prev * scale)) <= 2.0 * turnover_limit * scale)

    if max_weights is not None:
        caps = np.asarray(max_weights, dtype=float)
        if caps.shape != (n,):
            raise ValueError(f"max_weights shape {caps.shape} does not match ({n},)")
        if (caps < 0).any():
            raise ValueError("max_weights entries must be non-negative")
        constraints.append(cp.abs(w) <= caps * scale)

    return constraints


def minimum_variance_weights(
    covariance: np.ndarray,
    *,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
    group_membership: np.ndarray | None = None,
    group_bounds: dict[object, tuple[float, float]] | None = None,
    exposure_matrix: np.ndarray | None = None,
    exposure_bounds: dict[int, tuple[float, float]] | None = None,
    previous_weights: np.ndarray | None = None,
    turnover_limit: float | None = None,
    max_weights: np.ndarray | None = None,
) -> OptimizationResult:
    """Long-only (by default) minimum-variance weights.

    Solves ``minimize w'Sigma*w subject to sum(w) = 1, weight_bounds[0] <=
    w <= weight_bounds[1]`` as a convex QP via cvxpy (the ``solver``
    extra), plus optional group-exposure, continuous-factor-exposure
    (e.g. beta/style, via ``exposure_matrix``/``exposure_bounds``),
    turnover, and per-asset liquidity (``max_weights``) constraints -- see
    the module docstring. Passing ``weight_bounds`` with a negative lower
    bound (e.g. ``(-1.0, 1.0)``) is how a long-short portfolio is
    expressed; nothing else changes.

    Raises
    ------
    NumericalError
        If the ``solver`` extra is not installed.
    InfeasibleError
        If the solver does not reach an optimal (or optimal_inaccurate)
        status -- e.g. ``weight_bounds`` cannot sum to 1 over all assets.
    """
    sigma = _require_covariance(covariance)
    n = sigma.shape[0]
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise NumericalError(
            f"minimum_variance_weights requires the 'solver' extra (cvxpy); {_SOLVER_HINT}"
        ) from exc

    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(sigma))
    constraints = [cp.sum(w) == 1, w >= weight_bounds[0], w <= weight_bounds[1]]
    constraints += _extra_constraints(
        cp,
        w,
        1.0,
        n,
        group_membership=group_membership,
        group_bounds=group_bounds,
        exposure_matrix=exposure_matrix,
        exposure_bounds=exposure_bounds,
        previous_weights=previous_weights,
        turnover_limit=turnover_limit,
        max_weights=max_weights,
    )
    problem = cp.Problem(cp.Minimize(risk), constraints)
    problem.solve()
    if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        raise InfeasibleError(f"minimum_variance_weights: solver status {problem.status!r}")

    weights = np.asarray(w.value, dtype=float)
    return OptimizationResult(
        weights=weights,
        objective_value=float(problem.value),
        converged=problem.status == "optimal",
        iterations=0,
    )


def mean_variance_weights(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    *,
    risk_aversion: float,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
    group_membership: np.ndarray | None = None,
    group_bounds: dict[object, tuple[float, float]] | None = None,
    exposure_matrix: np.ndarray | None = None,
    exposure_bounds: dict[int, tuple[float, float]] | None = None,
    previous_weights: np.ndarray | None = None,
    turnover_limit: float | None = None,
    turnover_penalty: float | None = None,
    max_weights: np.ndarray | None = None,
) -> OptimizationResult:
    """Long-only (by default) mean-variance weights.

    Solves ``maximize w'mu - 0.5*risk_aversion*w'Sigma*w -
    turnover_penalty*sum(|w-previous_weights|)/2 subject to sum(w) = 1,
    weight_bounds[0] <= w <= weight_bounds[1]`` as a convex QP via cvxpy
    (the ``solver`` extra), plus optional group-exposure,
    continuous-factor-exposure, and turnover constraints -- see the
    module docstring. Passing ``weight_bounds`` with a negative lower
    bound is how a long-short portfolio is expressed.

    ``turnover_penalty`` (requires ``previous_weights``) makes this
    optimizer cost-*aware*: turnover is traded off against expected
    return and risk directly in the objective, as an additional
    linear-in-turnover cost term, rather than only hard-capped via
    ``turnover_limit`` (which can still be combined with a penalty to cap
    the worst case while still preferring lower turnover within it).
    ``turnover_penalty`` has no default -- like a trading cost rate, it
    is a business/market-microstructure input, not something this module
    can pick for every caller.

    ``risk_aversion`` has no default: it is a risk-preference choice, not
    a numerically-neutral constant (docs/versioning.md section 7) -- the
    source's ``risk_aversion: float = 1.0`` silently picked one for every
    caller that didn't override it.

    Raises
    ------
    NumericalError
        If the ``solver`` extra is not installed.
    InfeasibleError
        If the solver does not reach an optimal (or optimal_inaccurate)
        status.
    """
    sigma = _require_covariance(covariance)
    mu = np.asarray(expected_returns, dtype=float)
    if mu.shape != (sigma.shape[0],):
        raise ValueError(
            f"expected_returns shape {mu.shape} does not match covariance {sigma.shape}"
        )
    require_finite(mu, name="expected_returns")
    n = sigma.shape[0]
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise NumericalError(
            f"mean_variance_weights requires the 'solver' extra (cvxpy); {_SOLVER_HINT}"
        ) from exc

    w = cp.Variable(n)
    risk = cp.quad_form(w, cp.psd_wrap(sigma))
    utility = w @ mu - 0.5 * risk_aversion * risk
    if turnover_penalty is not None:
        if previous_weights is None:
            raise ValueError("turnover_penalty requires previous_weights to be given")
        prev = np.asarray(previous_weights, dtype=float)
        if prev.shape != (n,):
            raise ValueError(f"previous_weights shape {prev.shape} does not match ({n},)")
        utility = utility - turnover_penalty * cp.sum(cp.abs(w - prev)) / 2.0
    objective = cp.Maximize(utility)
    constraints = [cp.sum(w) == 1, w >= weight_bounds[0], w <= weight_bounds[1]]
    constraints += _extra_constraints(
        cp,
        w,
        1.0,
        n,
        group_membership=group_membership,
        group_bounds=group_bounds,
        exposure_matrix=exposure_matrix,
        exposure_bounds=exposure_bounds,
        # previous_weights is meaningful here even without turnover_limit
        # (turnover_penalty uses it directly, above) -- only forward it to
        # the shared helper's strict pairing check when turnover_limit is
        # actually being used as a hard constraint too.
        previous_weights=previous_weights if turnover_limit is not None else None,
        turnover_limit=turnover_limit,
        max_weights=max_weights,
    )
    problem = cp.Problem(objective, constraints)
    problem.solve()
    if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        raise InfeasibleError(f"mean_variance_weights: solver status {problem.status!r}")

    weights = np.asarray(w.value, dtype=float)
    return OptimizationResult(
        weights=weights,
        objective_value=float(problem.value),
        converged=problem.status == "optimal",
        iterations=0,
    )


def maximum_sharpe_weights(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    *,
    risk_free: float = 0.0,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
    group_membership: np.ndarray | None = None,
    group_bounds: dict[object, tuple[float, float]] | None = None,
    exposure_matrix: np.ndarray | None = None,
    exposure_bounds: dict[int, tuple[float, float]] | None = None,
    previous_weights: np.ndarray | None = None,
    turnover_limit: float | None = None,
    max_weights: np.ndarray | None = None,
) -> OptimizationResult:
    """Long-only (by default) maximum-Sharpe-ratio (tangency) weights.

    Solves ``maximize (w'mu - risk_free) / sqrt(w'Sigma*w) subject to
    sum(w) = 1, weight_bounds[0] <= w <= weight_bounds[1]``. This ratio
    objective is not itself convex, so it is solved via the standard
    Cornuejols & Tutuncu (2007) change of variables: ``y = k*w`` for an
    auxiliary scalar ``k > 0``, reformulating the problem as the convex
    second-order-cone program ``maximize (mu - risk_free)'y subject to
    y'Sigma*y <= 1, sum(y) = k, weight_bounds[0]*k <= y <= weight_bounds[1]*k``,
    then recovering ``w = y / k``. ``risk_free`` defaults to ``0.0`` as a
    numeraire (matching the same default already used by
    :func:`quant_core.evaluation.performance.sharpe_ratio`), not a
    business convention that regulation redefines.

    ``objective_value`` reports the realized Sharpe ratio at the solved
    weights (``(w'mu - risk_free) / sqrt(w'Sigma*w)``), not the SOCP's own
    objective in ``y``-space, since the latter is not directly
    interpretable to a caller.

    Raises
    ------
    NumericalError
        If the ``solver`` extra is not installed.
    InfeasibleError
        If the solver does not reach an optimal (or optimal_inaccurate)
        status, or if ``w'Sigma*w`` is degenerately zero at the solution.
    """
    sigma = _require_covariance(covariance)
    mu = np.asarray(expected_returns, dtype=float)
    if mu.shape != (sigma.shape[0],):
        raise ValueError(
            f"expected_returns shape {mu.shape} does not match covariance {sigma.shape}"
        )
    require_finite(mu, name="expected_returns")
    n = sigma.shape[0]
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise NumericalError(
            f"maximum_sharpe_weights requires the 'solver' extra (cvxpy); {_SOLVER_HINT}"
        ) from exc

    y = cp.Variable(n)
    k = cp.Variable(nonneg=True)
    constraints = [
        cp.quad_form(y, cp.psd_wrap(sigma)) <= 1,
        cp.sum(y) == k,
        y >= weight_bounds[0] * k,
        y <= weight_bounds[1] * k,
        k >= 1e-9,
    ]
    constraints += _extra_constraints(
        cp,
        y,
        k,
        n,
        group_membership=group_membership,
        group_bounds=group_bounds,
        exposure_matrix=exposure_matrix,
        exposure_bounds=exposure_bounds,
        previous_weights=previous_weights,
        turnover_limit=turnover_limit,
        max_weights=max_weights,
    )
    problem = cp.Problem(cp.Maximize((mu - risk_free) @ y), constraints)
    problem.solve()
    if (
        problem.status not in ("optimal", "optimal_inaccurate")
        or y.value is None
        or k.value is None
    ):
        raise InfeasibleError(f"maximum_sharpe_weights: solver status {problem.status!r}")

    k_value = float(k.value)
    if k_value <= 1e-8:
        raise InfeasibleError("maximum_sharpe_weights: solver returned a degenerate k ~= 0")
    weights = np.asarray(y.value, dtype=float) / k_value

    port_return = float(weights @ mu)
    port_vol = float(np.sqrt(max(weights @ sigma @ weights, 0.0)))
    sharpe = (port_return - risk_free) / port_vol if port_vol > 1e-12 else 0.0
    return OptimizationResult(
        weights=weights,
        objective_value=sharpe,
        converged=problem.status == "optimal",
        iterations=0,
    )


def tracking_error_weights(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    benchmark_weights: np.ndarray,
    *,
    risk_aversion: float,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
    group_membership: np.ndarray | None = None,
    group_bounds: dict[object, tuple[float, float]] | None = None,
    previous_weights: np.ndarray | None = None,
    turnover_limit: float | None = None,
    exposure_matrix: np.ndarray | None = None,
    exposure_bounds: dict[int, tuple[float, float]] | None = None,
    max_weights: np.ndarray | None = None,
) -> OptimizationResult:
    """Long-only (by default) tracking-error-aware weights: mean-variance
    optimization applied to the *active* weight ``w - benchmark_weights``
    instead of ``w`` directly.

    Solves ``maximize (w-b)'mu - 0.5*risk_aversion*(w-b)'Sigma*(w-b)
    subject to sum(w) = 1, weight_bounds[0] <= w <= weight_bounds[1]``.
    Because ``sum(benchmark_weights)`` is required to be ``1``, ``sum(w) =
    1`` already implies ``sum(w - b) = 0`` -- the standard active-weight
    constraint -- without needing a separate one.

    ``exposure_matrix``/``exposure_bounds`` and ``max_weights`` apply to
    the absolute weights ``w`` (not the active weights ``w - b``); see
    :func:`minimum_variance_weights`.

    ``risk_aversion`` has no default, for the same reason as
    :func:`mean_variance_weights`'s.

    Raises
    ------
    ValueError
        If ``benchmark_weights`` does not sum to 1 (within ``1e-6``).
    NumericalError
        If the ``solver`` extra is not installed.
    InfeasibleError
        If the solver does not reach an optimal (or optimal_inaccurate)
        status.
    """
    sigma = _require_covariance(covariance)
    mu = np.asarray(expected_returns, dtype=float)
    b = np.asarray(benchmark_weights, dtype=float)
    if mu.shape != (sigma.shape[0],):
        raise ValueError(
            f"expected_returns shape {mu.shape} does not match covariance {sigma.shape}"
        )
    if b.shape != (sigma.shape[0],):
        raise ValueError(
            f"benchmark_weights shape {b.shape} does not match covariance {sigma.shape}"
        )
    require_finite(mu, name="expected_returns")
    require_finite(b, name="benchmark_weights")
    if not np.isclose(b.sum(), 1.0, atol=1e-6):
        raise ValueError(f"benchmark_weights must sum to 1.0, got {b.sum()}")
    n = sigma.shape[0]
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise NumericalError(
            f"tracking_error_weights requires the 'solver' extra (cvxpy); {_SOLVER_HINT}"
        ) from exc

    w = cp.Variable(n)
    active = w - b
    risk = cp.quad_form(active, cp.psd_wrap(sigma))
    objective = cp.Maximize(active @ mu - 0.5 * risk_aversion * risk)
    constraints = [cp.sum(w) == 1, w >= weight_bounds[0], w <= weight_bounds[1]]
    constraints += _extra_constraints(
        cp,
        w,
        1.0,
        n,
        group_membership=group_membership,
        group_bounds=group_bounds,
        previous_weights=previous_weights,
        turnover_limit=turnover_limit,
        exposure_matrix=exposure_matrix,
        exposure_bounds=exposure_bounds,
        max_weights=max_weights,
    )
    problem = cp.Problem(objective, constraints)
    problem.solve()
    if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        raise InfeasibleError(f"tracking_error_weights: solver status {problem.status!r}")

    weights = np.asarray(w.value, dtype=float)
    return OptimizationResult(
        weights=weights,
        objective_value=float(problem.value),
        converged=problem.status == "optimal",
        iterations=0,
    )


def risk_budget_weights(
    covariance: np.ndarray,
    *,
    budgets: np.ndarray | None = None,
    max_iterations: int = 100,
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Long-only risk-budget weights (risk parity when ``budgets=None``).

    Solves for weights whose fractional risk contributions match
    ``budgets`` (default: equal contribution, ``1/n`` each) via Spinu's
    convex reformulation -- ``minimize 0.5*y'Sigma*y - sum(budgets*log(y))``
    over ``y > 0``, then ``w = y / sum(y)`` -- solved by cyclical
    coordinate descent (Roncalli & Weisang 2012; Griveau-Billiotte 2013).
    Each coordinate update is the positive root of a univariate quadratic,
    so no external solver dependency is needed, unlike
    :func:`minimum_variance_weights` and :func:`mean_variance_weights`.

    Raises
    ------
    ValueError
        If ``budgets`` does not have shape ``(n,)``, sum to 1, or is not
        strictly positive; or if ``covariance`` has a non-positive
        diagonal entry (a degenerate/zero-variance asset breaks the
        per-coordinate update, which divides by that variance).
    NumericalError
        If coordinate descent has not converged to ``tolerance`` within
        ``max_iterations`` sweeps.
    """
    sigma = _require_covariance(covariance)
    n = sigma.shape[0]
    diag = np.diag(sigma)
    if np.any(diag <= 0):
        raise ValueError("risk_budget_weights: covariance diagonal must be strictly positive")

    if budgets is None:
        b = np.full(n, 1.0 / n)
    else:
        b = np.asarray(budgets, dtype=float)
        if b.shape != (n,):
            raise ValueError(f"budgets shape {b.shape} does not match covariance ({n},)")
        require_finite(b, name="budgets")
        if not np.isclose(b.sum(), 1.0):
            raise ValueError(f"budgets must sum to 1.0, got {b.sum()}")
        if np.any(b <= 0):
            raise ValueError("budgets must be strictly positive")

    y = np.full(n, 1.0 / n)
    converged = False
    iterations = 0
    max_move = float("nan")
    for iterations in range(1, max_iterations + 1):
        y_prev = y.copy()
        for i in range(n):
            off_diag_term = sigma[i] @ y - diag[i] * y[i]
            discriminant = off_diag_term**2 + 4.0 * diag[i] * b[i]
            y[i] = (-off_diag_term + np.sqrt(discriminant)) / (2.0 * diag[i])
        max_move = float(np.max(np.abs(y - y_prev)))
        if max_move < tolerance:
            converged = True
            break

    if not converged:
        raise NumericalError(
            f"risk_budget_weights: did not converge within {max_iterations} iterations "
            f"(largest coordinate move {max_move:.3e} >= tolerance {tolerance:.3e})"
        )

    weights = y / y.sum()
    objective_value = float(weights @ sigma @ weights)
    return OptimizationResult(
        weights=weights,
        objective_value=objective_value,
        converged=converged,
        iterations=iterations,
    )
