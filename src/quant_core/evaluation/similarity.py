"""Factor/strategy similarity and redundancy detection.

Ports analysis_v2/evaluation/robustness/redundancy.py (``effective_dimension``,
``redundant_pairs``) and analysis_v2/core/factor_correlation.py
(``effective_number_of_bets``) and
analysis_v2/evaluation/statistics/ic/factor_correlation.py
(``greedy_correlation_dedup``). See docs/migration/inventory.md section 3,
B11.

**Scope note**: docs/migration/technical-spec.md section 7 names this
batch's functions as ``pnl_overlap``/``drawdown_overlap``/
``holding_overlap``/``effective_dimension`` -- those first three names
were a conceptual placeholder from an earlier scan, not literal source
function names; no such functions exist in analysis_v2 under any name.
What does exist, and is ported here instead, is the concrete
correlation-based redundancy machinery the source actually uses to decide
which factors are duplicating each other's information: two independent
"effective dimension" formulas (participation-ratio and eigenvalue-entropy
-- kept as two functions, like B2's two annualized-return conventions,
since they are genuinely different numbers on the same correlation
matrix), pairwise correlation-threshold detection, and a greedy
correlation-based dedup selector.

``compute_factor_orthogonality`` (Gram-Schmidt via per-date, per-pair OLS,
requiring statsmodels) was considered and excluded: it is a different
concept (residualizing one factor against another, not measuring
redundancy) already adjacent to B1's ``neutralize``, and its statsmodels
dependency and O(factors^2 x dates) OLS cost don't fit this batch.

``min_observations`` never has a default on
:func:`greedy_correlation_dedup`: the source hardcoded ``10`` with no
stated rationale, matching the same no-default rule already applied
elsewhere (e.g. B12's ``alpha_beta``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def effective_dimension(corr_matrix: np.ndarray) -> float:
    """Effective dimension of a correlation matrix via the participation
    ratio of its eigenvalues: ``n_eff = (sum(lambda))^2 / sum(lambda^2)``.

    ``n_eff == K`` (the matrix size) when all K variables are independent;
    ``n_eff == 1`` when they are all perfectly collinear. Eigenvalues at or
    below ``1e-10`` (numerical-noise negatives from a near-singular matrix)
    are dropped before the ratio; ``1.0`` is returned if none remain, or if
    the sum of squared eigenvalues is negligible. Matches
    redundancy.py::compute_effective_dimension.

    Raises
    ------
    ValueError
        If ``corr_matrix`` is not a 2-D square matrix of finite values.
    """
    if corr_matrix.ndim != 2:
        raise ValueError(f"corr_matrix must be 2-D, got ndim={corr_matrix.ndim}")
    if corr_matrix.shape[0] != corr_matrix.shape[1]:
        raise ValueError(f"corr_matrix must be square, got shape={corr_matrix.shape}")
    if not np.isfinite(corr_matrix).all():
        raise ValueError("corr_matrix contains NaN or Inf")

    eigenvalues = np.linalg.eigvalsh(corr_matrix)
    eigenvalues = eigenvalues[eigenvalues > 1e-10]
    if len(eigenvalues) == 0:
        return 1.0

    sum_eig = np.sum(eigenvalues)
    sum_eig_sq = np.sum(eigenvalues**2)
    if sum_eig_sq < 1e-10:
        return 1.0
    return float((sum_eig**2) / sum_eig_sq)


def effective_number_of_bets(corr_matrix: np.ndarray) -> float:
    """Effective number of bets via eigenvalue (Shannon) entropy:
    ``ENB = exp(-sum(p_i * log(p_i)))`` where ``p_i = lambda_i / sum(lambda)``.

    A different formula from :func:`effective_dimension` on the same
    matrix -- entropy-weighted rather than participation-ratio-weighted --
    kept as a separate function rather than merged, since both are real
    baselines used in the source (B2's ``annualized_return`` method
    dichotomy is the precedent for this pattern). No eigenvalue filtering
    is applied (unlike :func:`effective_dimension`); ``1.0`` is returned
    if the eigenvalues sum to zero or less. Matches
    core/factor_correlation.py::effective_number_of_bets.

    Raises
    ------
    ValueError
        If ``corr_matrix`` is not a 2-D square matrix of finite values.
    """
    if corr_matrix.ndim != 2:
        raise ValueError(f"corr_matrix must be 2-D, got ndim={corr_matrix.ndim}")
    if corr_matrix.shape[0] != corr_matrix.shape[1]:
        raise ValueError(f"corr_matrix must be square, got shape={corr_matrix.shape}")
    if not np.isfinite(corr_matrix).all():
        raise ValueError("corr_matrix contains NaN or Inf")
    eigenvalues = np.linalg.eigvalsh(corr_matrix)
    if eigenvalues.sum() <= 0:
        return 1.0
    weights = eigenvalues / eigenvalues.sum()
    entropy = -np.sum(weights * np.log(weights + 1e-10))
    return float(np.exp(entropy))


def redundant_pairs(
    corr_matrix: np.ndarray,
    labels: Sequence[str],
    *,
    threshold: float,
) -> list[tuple[str, str, float]]:
    """Pairs of ``labels`` whose correlation exceeds ``threshold`` in
    absolute value, sorted by descending absolute correlation.

    Takes a precomputed correlation matrix rather than raw panel data --
    the source's ``detect_redundant_pairs`` fuses this pure
    threshold-extraction step with computing the rank-correlation matrix
    from a business-shaped ``date``/``stock_id`` panel; that panel-to-
    matrix step is left to the caller (e.g.
    ``pd.DataFrame(...).corr(method="spearman")``). Matches the
    pair-extraction core of redundancy.py::detect_redundant_pairs exactly.
    """
    n = len(labels)
    pairs: list[tuple[str, str, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            corr = corr_matrix[i, j]
            if not np.isnan(corr) and abs(corr) > threshold:
                pairs.append((labels[i], labels[j], float(corr)))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    return pairs


def greedy_correlation_dedup(
    names: Sequence[str],
    series: dict[str, pd.Series],
    *,
    threshold: float,
    min_observations: int,
) -> tuple[list[str], dict[str, dict]]:
    """Greedily deduplicate a *pre-ranked* list of names by pairwise
    correlation of their associated time series.

    ``names`` must already be ordered by priority (e.g. descending score)
    -- this function makes no ranking decision of its own. Walking in
    that order, a name is kept unless its series correlates with an
    already-kept series at more than ``threshold`` (a **signed**
    comparison: ``corr > threshold``, not ``abs(corr) > threshold`` -- a
    name whose series is strongly *negatively* correlated with a kept one
    is never flagged redundant by this function, matching the source
    exactly). A name with no series, a non-Series value, an all-NaN
    series, or fewer than ``min_observations`` overlapping observations
    with the kept series being compared against is treated as
    non-comparable and kept. Matches
    evaluation/statistics/ic/factor_correlation.py::dedup_by_correlation's
    algorithm (generalized: the source's factor-dict/score bookkeeping is
    the caller's responsibility here, not this function's).

    Returns
    -------
    (selected, redundant_map) : (list[str], dict[str, dict])
        ``selected`` preserves the relative order of ``names``.
        ``redundant_map[name] = {"correlated_with": kept_name,
        "correlation": corr}`` for every name dropped as redundant, with
        ``corr`` rounded to 4 decimal places (matching the source).
    """
    selected: list[str] = []
    redundant_map: dict[str, dict] = {}
    kept: dict[str, pd.Series] = {}

    for name in names:
        s = series.get(name)
        if s is None or not isinstance(s, pd.Series) or s.dropna().empty:
            selected.append(name)
            continue

        redundant = False
        for kept_name, kept_series in kept.items():
            common = s.align(kept_series, join="inner")
            if len(common[0]) < min_observations:
                continue
            corr = float(common[0].corr(common[1]))
            if corr > threshold:
                redundant_map[name] = {
                    "correlated_with": kept_name,
                    "correlation": round(corr, 4),
                }
                redundant = True
                break

        if not redundant:
            selected.append(name)
            kept[name] = s

    return selected, redundant_map
