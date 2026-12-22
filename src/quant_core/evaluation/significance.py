"""Statistical significance tests for IC and Sharpe-like statistics.

Consolidates analysis_v2/core/ic_core.py (ic_significance,
ic_newey_west_tstat), analysis_v2/evaluation/statistics/significance/dsr.py
(compute_dsr), and analysis_v2/evaluation/statistics/robustness/pbo.py
(compute_pbo) -- see docs/migration/inventory.md B4.

Built entirely on quant_core.evaluation._stats (pure numpy normal/t
distributions) rather than scipy.stats, per docs/migration/technical-spec.md
section 2.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from quant_core.evaluation._stats import normal_cdf, normal_ppf, t_cdf


def ic_significance(ic_series: pd.Series) -> tuple[float, float]:
    """One-sample t-test that mean(IC) == 0. Returns (t_stat, p_value).

    p_value is two-sided. Matches
    analysis_v2/core/ic_core.py::ic_significance(return_t_stat=True).
    """
    valid = ic_series.dropna()
    n = len(valid)
    if n <= 1:
        return 0.0, 1.0
    mean_ic = float(valid.mean())
    std_ic = float(valid.std(ddof=1))
    if std_ic < 1e-15:
        return (0.0, 1.0) if mean_ic == 0 else (np.inf if mean_ic > 0 else -np.inf, 0.0)
    se = std_ic / np.sqrt(n)
    t_stat = mean_ic / se
    p_value = float(2.0 * (1.0 - t_cdf(abs(t_stat), df=n - 1)))
    return float(t_stat), p_value


def newey_west_tstat(ic_series: pd.Series, *, maxlags: int | None = None) -> tuple[float, float]:
    """Newey-West HAC-corrected t-test that mean(IC) == 0.

    Corrects the standard error for autocorrelation in the IC series
    (important since IC series computed on overlapping forward-return
    windows are serially correlated by construction). Returns
    (t_stat, p_value), two-sided.

    Parameters
    ----------
    maxlags : int | None
        Number of autocorrelation lags to include. Defaults to
        ``ceil(n ** 0.25)`` (source's own default rule of thumb).
    """
    valid = ic_series.dropna()
    n = len(valid)
    if n < 2:
        return 0.0, 1.0
    if maxlags is None:
        maxlags = int(np.ceil(n**0.25))
    maxlags = min(maxlags, n - 1)

    mean_ic = float(valid.mean())
    residuals = (valid - mean_ic).to_numpy()
    var_hat = float(np.mean(residuals**2))
    for lag in range(1, maxlags + 1):
        # Newey-West autocovariances use a common 1/n denominator. Using
        # the mean of each shortened lag slice instead divides by n-lag and
        # overweights longer lags.
        cov_lag = float(np.sum(residuals[lag:] * residuals[:-lag]) / n)
        if np.isnan(cov_lag):
            continue
        weight = 1.0 - lag / (maxlags + 1)
        var_hat += 2.0 * weight * cov_lag

    if var_hat <= 0:
        return 0.0, 1.0
    se = np.sqrt(var_hat / n)
    if se == 0:
        return 0.0, 1.0
    t_stat = mean_ic / se
    p_value = float(2.0 * (1.0 - t_cdf(abs(t_stat), df=n - 1)))
    return float(t_stat), p_value


def deflated_sharpe_ratio(
    sample: np.ndarray | pd.Series,
    *,
    n_trials: int = 1,
    sharpe_variance: float | None = None,
) -> tuple[float, float]:
    """Deflated Sharpe Ratio of Bailey and Lopez de Prado (2014).

    The observed, unannualized Sharpe ratio is compared with the expected
    maximum Sharpe ratio from ``n_trials`` and standardized using the sample
    skewness and kurtosis. Returns ``(z_score, probability)`` where
    ``probability`` is the one-sided probability that the observed Sharpe
    exceeds the selection-adjusted benchmark.

    Parameters
    ----------
    n_trials : int
        Number of independent trials the reported statistic was selected
        from. Must be positive.
    sharpe_variance : float | None
        Variance across the Sharpe ratios considered in the search. When
        omitted, the sampling variance estimated from ``sample`` is used.
        Supplying the empirical variance across trials is preferred.

    Notes
    -----
    This implements equations (4) and (5) from Bailey and Lopez de Prado,
    including the skewness and kurtosis non-normality correction.
    """
    values = np.asarray(sample, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 3:
        raise ValueError("deflated_sharpe_ratio: sample must contain at least 3 finite values")
    if n_trials < 1:
        raise ValueError("deflated_sharpe_ratio: n_trials must be positive")

    mean_val = float(np.mean(values))
    std_val = float(np.std(values, ddof=1))
    if std_val <= 0 or not np.isfinite(std_val):
        return 0.0, 0.5

    sr = mean_val / std_val
    centered = values - mean_val
    population_std = float(np.std(values, ddof=0))
    skewness = float(np.mean((centered / population_std) ** 3))
    kurtosis = float(np.mean((centered / population_std) ** 4))
    moment_adjustment = 1.0 - skewness * sr + ((kurtosis - 1.0) / 4.0) * sr**2
    if moment_adjustment <= 0 or not np.isfinite(moment_adjustment):
        raise ValueError("deflated_sharpe_ratio: non-positive Sharpe sampling variance")

    sampling_variance = moment_adjustment / (n - 1)
    if sharpe_variance is None:
        sharpe_variance = sampling_variance
    if sharpe_variance < 0 or not np.isfinite(sharpe_variance):
        raise ValueError("deflated_sharpe_ratio: sharpe_variance must be finite and non-negative")

    benchmark_sr = 0.0
    if n_trials > 1:
        euler_gamma = 0.5772156649015329
        inv_n = 1.0 / n_trials
        expected_max_standard_normal = (1.0 - euler_gamma) * float(
            normal_ppf(1.0 - inv_n)
        ) + euler_gamma * float(normal_ppf(1.0 - inv_n * np.exp(-1.0)))
        benchmark_sr = np.sqrt(sharpe_variance) * expected_max_standard_normal

    z_score = (sr - benchmark_sr) * np.sqrt(n - 1) / np.sqrt(moment_adjustment)
    probability = float(normal_cdf(z_score))
    return float(z_score), probability


def probability_of_backtest_overfitting(
    performance: pd.DataFrame,
    *,
    n_partitions: int = 8,
    metric: str = "sharpe",
) -> dict:
    """Estimate PBO using Combinatorially Symmetric Cross-Validation.

    This follows Bailey, Borwein, Lopez de Prado, and Zhu (2015). Rows are
    ordered observations and columns are alternative strategies or parameter
    configurations. The observations are split into an even number of equal
    contiguous partitions. For every half-partition combination, the best
    in-sample strategy is ranked out of sample. PBO is the fraction of rank
    logits that are non-positive.

    Parameters
    ----------
    performance : pd.DataFrame
        Finite per-period performance, shape ``(observations, strategies)``.
    n_partitions : int
        Even number of equal contiguous partitions. The observation count
        must be divisible by this value.
    metric : {"sharpe", "mean"}
        Statistic used to select and rank strategies in every split.

    Returns
    -------
    dict
        ``pbo`` in [0, 1], rank ``logits``, ``rank_percentiles``, selected
        strategy positions, in/out-of-sample selected scores, and the number
        of CSCV combinations.

    Notes
    -----
    When every strategy column is identical, each CSCV split yields a
    median out-of-sample rank and ``pbo`` tends toward **1.0** (all logits
    at or below zero), not the ~0.5 null for indistinguishable strategies
    in Bailey et al. (2015). Treat identical columns as a degenerate
    input, not a calibrated overfitting signal.
    """
    if not isinstance(performance, pd.DataFrame):
        raise TypeError("probability_of_backtest_overfitting: performance must be a DataFrame")
    n_observations, n_strategies = performance.shape
    if n_strategies < 2:
        raise ValueError("probability_of_backtest_overfitting: need at least 2 strategies")
    if n_partitions < 2 or n_partitions % 2 != 0:
        raise ValueError("probability_of_backtest_overfitting: n_partitions must be even and >= 2")
    if n_observations < n_partitions or n_observations % n_partitions != 0:
        raise ValueError(
            "probability_of_backtest_overfitting: observations must be divisible by n_partitions"
        )
    if metric not in {"sharpe", "mean"}:
        raise ValueError("probability_of_backtest_overfitting: metric must be 'sharpe' or 'mean'")

    values = performance.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(
            "probability_of_backtest_overfitting: performance must contain only finite values"
        )

    partitions = np.split(np.arange(n_observations), n_partitions)

    def _scores(rows: np.ndarray) -> np.ndarray:
        subset = values[rows]
        means = subset.mean(axis=0)
        if metric == "mean":
            return means
        stds = subset.std(axis=0, ddof=1)
        return np.divide(
            means,
            stds,
            out=np.where(means > 0, np.inf, np.where(means < 0, -np.inf, 0.0)),
            where=stds > 0,
        )

    logits: list[float] = []
    rank_percentiles: list[float] = []
    selected: list[int] = []
    selected_is_scores: list[float] = []
    selected_oos_scores: list[float] = []
    all_partitions = set(range(n_partitions))
    for train_parts in combinations(range(n_partitions), n_partitions // 2):
        test_parts = sorted(all_partitions.difference(train_parts))
        train_rows = np.concatenate([partitions[i] for i in train_parts])
        test_rows = np.concatenate([partitions[i] for i in test_parts])
        is_scores = _scores(train_rows)
        oos_scores = _scores(test_rows)
        chosen = int(np.argmax(is_scores))
        rank = float(pd.Series(oos_scores).rank(method="average").iloc[chosen])
        omega = rank / (n_strategies + 1.0)
        rank_percentiles.append(omega)
        logits.append(float(np.log(omega / (1.0 - omega))))
        selected.append(chosen)
        selected_is_scores.append(float(is_scores[chosen]))
        selected_oos_scores.append(float(oos_scores[chosen]))

    logits_array = np.asarray(logits)

    return {
        "pbo": float(np.mean(logits_array <= 0.0)),
        "logits": logits_array,
        "rank_percentiles": np.asarray(rank_percentiles),
        "selected_strategy_positions": np.asarray(selected, dtype=int),
        "selected_is_scores": np.asarray(selected_is_scores),
        "selected_oos_scores": np.asarray(selected_oos_scores),
        "n_combinations": len(logits),
        "n_partitions": n_partitions,
    }


def split_bootstrap_overfit_probability(
    ic_series: pd.Series,
    *,
    oos_ratio: float = 0.3,
    n_bootstrap: int = 2000,
    rng: np.random.Generator,
) -> dict:
    """Bootstrap estimate that the in-sample mean exceeds the OOS mean.

    The series is split chronologically, then both halves are independently
    resampled. ``probability`` is the fraction of paired bootstrap draws for
    which ``boot_is_mean >= boot_oos_mean``. This gives a calibrated ~0.5
    baseline for indistinguishable halves and approaches 1.0 for clear
    in-sample degradation. It is a single-series heuristic, not the
    paper-defined CSCV Probability of Backtest Overfitting.
    """
    valid = ic_series.dropna()
    n = len(valid)
    if n < 30:
        return {"probability": 0.5, "error": f"too few values: {n}, need >= 30"}

    split_idx = int(n * (1 - oos_ratio))
    is_vals = valid.iloc[:split_idx].to_numpy()
    oos_vals = valid.iloc[split_idx:].to_numpy()
    if len(is_vals) < 10 or len(oos_vals) < 5:
        return {
            "probability": 0.5,
            "error": f"split too small: IS={len(is_vals)}, OOS={len(oos_vals)}",
        }

    real_is_value = float(np.mean(is_vals))
    real_oos_value = float(np.mean(oos_vals))
    overfit_count = 0
    for _ in range(n_bootstrap):
        boot_is = float(np.mean(rng.choice(is_vals, size=len(is_vals), replace=True)))
        boot_oos = float(np.mean(rng.choice(oos_vals, size=len(oos_vals), replace=True)))
        if boot_is >= boot_oos:
            overfit_count += 1

    value_drop = real_is_value - real_oos_value
    return {
        "probability": float(overfit_count / n_bootstrap),
        "real_is_value": real_is_value,
        "real_oos_value": real_oos_value,
        "oos_value_drop": value_drop,
        "oos_value_decay": float(value_drop / max(abs(real_is_value), 1e-10)),
        "n_bootstrap": n_bootstrap,
        "n_overfit": overfit_count,
        "n_is_periods": len(is_vals),
        "n_oos_periods": len(oos_vals),
    }


def benjamini_hochberg(p_values: np.ndarray, *, alpha: float = 0.1) -> dict:
    """Benjamini-Hochberg false-discovery-rate correction for multiple
    hypothesis tests.

    Parameters
    ----------
    p_values : array-like of float
        Raw p-values, one per hypothesis (e.g. one per candidate factor).
    alpha : float
        Target false discovery rate.

    Returns
    -------
    dict
        ``rejected`` (bool array, same order as input, True = significant
        after correction), ``adjusted_p_values``, ``n_significant``.

    Adjusted p-values use the required reverse cumulative minimum and are
    therefore non-decreasing in sorted raw-p order per Benjamini & Hochberg (1995).
    """
    p_arr = np.asarray(p_values, dtype=float)
    if not 0 < alpha <= 1:
        raise ValueError("benjamini_hochberg: alpha must be in (0, 1]")
    if p_arr.ndim != 1 or not np.isfinite(p_arr).all() or ((p_arr < 0) | (p_arr > 1)).any():
        raise ValueError(
            "benjamini_hochberg: p_values must be a finite one-dimensional array in [0, 1]"
        )
    n = len(p_arr)
    if n == 0:
        return {
            "adjusted_p_values": np.array([]),
            "rejected": np.array([], dtype=bool),
            "n_significant": 0,
        }

    sorted_idx = np.argsort(p_arr)
    sorted_p = p_arr[sorted_idx]

    bh_threshold = np.arange(1, n + 1) / n * alpha
    rejected_sorted = sorted_p <= bh_threshold
    if rejected_sorted.any():
        # flatnonzero is ascending; the last index is the largest rejected rank.
        # ndarray.max() with no arguments fails numpy 2.5's type overloads.
        max_k = int(np.flatnonzero(rejected_sorted)[-1])
        rejected_sorted[: max_k + 1] = True

    rejected = np.zeros(n, dtype=bool)
    rejected[sorted_idx] = rejected_sorted

    raw_adjusted = sorted_p * n / np.arange(1, n + 1)
    adjusted_sorted = np.minimum.accumulate(raw_adjusted[::-1])[::-1].clip(0.0, 1.0)
    adjusted = np.empty(n, dtype=float)
    adjusted[sorted_idx] = adjusted_sorted

    return {
        "adjusted_p_values": adjusted,
        "rejected": rejected,
        "n_significant": int(rejected.sum()),
    }
