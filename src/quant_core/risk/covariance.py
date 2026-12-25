"""Covariance estimation: EWMA, Newey-West autocorrelation adjustment,
eigenfactor bias correction, and Ledoit-Wolf shrinkage.

Ports analysis_v2/factors/risk_model/covariance.py (``ewma_covariance``,
``newey_west_adjust``, ``eigenfactor_adjust``, ``estimate_factor_cov``,
``effective_sample_size``) and
analysis_v2/backtesting/optimization.py::ledoit_wolf_shrinkage. See
docs/migration/inventory.md section 3, B6.

The first three functions are a three-step Barra-style pipeline (EWMA,
then Newey-West, then eigenfactor adjustment) that only makes sense
applied in that order to the same evolving covariance estimate --
``estimate_factor_cov`` chains them exactly as the source does, so callers
who don't need to inspect the intermediate un-adjusted covariance can use
it directly instead of calling all three by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import (
    require_finite,
    require_non_negative_integer,
    require_positive,
    require_positive_integer,
)


def _ewma_weights(n: int, halflife: float) -> np.ndarray:
    """EWMA weights of length ``n``; index 0 is the oldest observation,
    index ``n-1`` the most recent. Weights sum to 1.
    """
    require_positive(halflife, name="halflife")
    lam = 0.5 ** (1.0 / halflife)
    age = np.arange(n)[::-1]
    w = lam**age
    return w / w.sum()


def project_psd(matrix: np.ndarray, *, floor: float = 1e-12) -> np.ndarray:
    """Project a near-symmetric matrix onto the PSD cone by clipping
    eigenvalues to at least ``floor`` and reconstructing.

    ``floor`` defaults to ``1e-12``: this is a numerical-stability epsilon
    against negative eigenvalues from floating-point noise on an
    already-PSD-in-theory matrix, not a market or business convention, so
    (unlike most other no-default parameters in this package -- see
    docs/versioning.md section 7) a default is appropriate here.

    Was ``_project_psd``, private to this module and used only inside
    :func:`ewma_covariance`, until Batch 17 promoted it: the identical
    eigenvalue-clip formula was independently duplicated twice in
    factor-portfolio-engine (``packs/strategy_budget_v1/model.py`` and
    ``packs/stock_target_v1/solver.py``, both as a private ``_nearest_psd``)
    with no shared source between them or with this module before the
    duplication was noticed.
    """
    sym = (matrix + matrix.T) / 2
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, floor, None)
    projected = (eigvecs * eigvals) @ eigvecs.T
    return (projected + projected.T) / 2


def ewma_covariance(
    factor_returns: pd.DataFrame,
    *,
    halflife_vol: float = 42.0,
    halflife_corr: float = 200.0,
) -> pd.DataFrame:
    """EWMA covariance: volatility and correlation estimated with separate
    half-lives, then recombined as ``Sigma[i,j] = corr[i,j] * sigma[i] *
    sigma[j]``.

    A shorter volatility half-life (more responsive to new information)
    and a longer correlation half-life (correlation structure is more
    stable) is Barra's standard convention.

    Raises
    ------
    ValueError
        If fewer than 2 non-all-NaN observation rows remain.
    """
    F = factor_returns.dropna(how="all")
    if len(F) < 2:
        raise ValueError(f"need at least 2 observation rows, got {len(F)}")
    if F.isna().any().any():
        raise ValueError("ewma_covariance: factor_returns contains NaN after dropping all-NaN rows")
    X = F.to_numpy(dtype=float)
    require_finite(X, name="ewma_covariance: factor_returns")
    n = len(F)

    def _weighted_cov(halflife: float) -> np.ndarray:
        w = _ewma_weights(n, halflife)
        mu = w @ X
        Xc = X - mu
        return (Xc * w[:, None]).T @ Xc

    cov_vol = _weighted_cov(halflife_vol)
    sigma = np.sqrt(np.clip(np.diag(cov_vol), 1e-18, None))

    cov_corr = _weighted_cov(halflife_corr)
    sigma_corr = np.sqrt(np.clip(np.diag(cov_corr), 1e-18, None))
    denom = np.outer(sigma_corr, sigma_corr)
    corr = np.divide(cov_corr, denom, out=np.zeros_like(cov_corr), where=denom > 1e-18)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)

    Sigma = corr * np.outer(sigma, sigma)
    Sigma = (Sigma + Sigma.T) / 2
    return pd.DataFrame(Sigma, index=F.columns, columns=F.columns)


def newey_west_adjust(
    factor_returns: pd.DataFrame,
    cov: pd.DataFrame,
    *,
    halflife_vol: float = 42.0,
    max_lags: int = 5,
) -> pd.DataFrame:
    """Add a Newey-West autocorrelation adjustment on top of an existing
    covariance estimate (typically :func:`ewma_covariance`'s output).

    Adds a Bartlett-kernel-weighted sum of lag-1..``max_lags``
    (weighted) autocovariance matrices:
    ``Sigma_nw = Sigma + sum_l w_l * (Gamma_l + Gamma_l')``,
    ``w_l = 1 - l/(max_lags+1)``. ``Gamma_l`` uses the same EWMA
    half-life as ``cov``'s volatility estimate, so the "current
    covariance" and "lag correction" share the same time-decay
    convention. The result is projected back onto the PSD cone (finite-
    sample Newey-West corrections don't guarantee positive semi-
    definiteness on their own).
    """
    F = factor_returns.dropna(how="all")
    if F.isna().any().any():
        raise ValueError(
            "newey_west_adjust: factor_returns contains NaN after dropping all-NaN rows"
        )
    n = len(F)
    X = F.to_numpy(dtype=float)
    require_finite(X, name="newey_west_adjust: factor_returns")
    require_finite(cov.to_numpy(dtype=float), name="newey_west_adjust: cov")
    require_non_negative_integer(max_lags, name="newey_west_adjust: max_lags")
    w_full = _ewma_weights(n, halflife_vol)
    mu = w_full @ X
    Xc = X - mu

    Sigma = cov.reindex(index=F.columns, columns=F.columns).to_numpy(dtype=float).copy()

    for lag in range(1, max_lags + 1):
        if n - lag < 2:
            break
        bartlett = 1.0 - lag / (max_lags + 1)
        Xt = Xc[lag:]
        Xtl = Xc[:-lag]
        w_lag = w_full[lag:]
        w_lag = w_lag / w_lag.sum()
        Gamma = (Xt * w_lag[:, None]).T @ Xtl
        Sigma += bartlett * (Gamma + Gamma.T)

    Sigma = project_psd(Sigma)
    return pd.DataFrame(Sigma, index=cov.index, columns=cov.columns)


def eigenfactor_adjust(
    cov: pd.DataFrame,
    *,
    n_periods: int,
    rng: np.random.Generator,
    n_simulations: int = 1000,
    scale: float = 1.4,
) -> pd.DataFrame:
    """Menchero-Orr Monte Carlo eigenfactor bias correction.

    Sample covariance estimates systematically underweight the smallest
    eigenvalue direction (estimation error gets amplified by a downstream
    optimizer); this simulates ``n_simulations`` synthetic factor-return
    histories of length ``n_periods`` from ``cov`` treated as ground
    truth, re-estimates sample covariance and its eigendecomposition on
    each, and scales up each of ``cov``'s eigenvalues by the average bias
    factor observed at that eigenvalue's rank. ``scale`` (Barra literature
    typically uses 1.2-1.4) damps the correction; ``scale=1`` applies the
    raw bias factor with no damping, which over-corrects on small samples.

    ``n_periods`` should be the *effective* sample size used to estimate
    ``cov`` (see :func:`effective_sample_size`), not the raw row count.

    ``rng`` never has a default, unlike the source's ``seed: int | None =
    0`` -- silently reusing seed 0 across independent estimation runs is
    exactly the accidental-determinism trap docs/versioning.md section 7
    warns about for randomized numerical functions.
    """
    Sigma = cov.to_numpy(dtype=float)
    require_finite(Sigma, name="eigenfactor_adjust: cov")
    require_positive_integer(n_periods, name="eigenfactor_adjust: n_periods")
    require_positive_integer(n_simulations, name="eigenfactor_adjust: n_simulations")
    require_positive(scale, name="eigenfactor_adjust: scale")
    Sigma = (Sigma + Sigma.T) / 2
    k = Sigma.shape[0]

    eigvals, eigvecs = np.linalg.eigh(Sigma)
    eigvals = np.clip(eigvals, 1e-12, None)
    Sigma_psd = (eigvecs * eigvals) @ eigvecs.T

    bias_sq_sum = np.zeros(k)
    n_obs = max(n_periods, k + 2)

    for _ in range(n_simulations):
        z = rng.standard_normal((n_obs, k))
        f_sim = z * np.sqrt(eigvals) @ eigvecs.T
        f_sim -= f_sim.mean(axis=0)
        sim_cov = (f_sim.T @ f_sim) / n_obs
        sim_cov = (sim_cov + sim_cov.T) / 2
        sim_eigvals, sim_eigvecs = np.linalg.eigh(sim_cov)

        sim_eigvals = np.clip(sim_eigvals, 1e-12, None)
        true_in_sim_basis = np.einsum("ik,ij,jk->k", sim_eigvecs, Sigma_psd, sim_eigvecs)
        true_in_sim_basis = np.clip(true_in_sim_basis, 1e-12, None)
        bias_sq_sum += true_in_sim_basis / sim_eigvals

    bias = np.sqrt(bias_sq_sum / n_simulations)
    damped_bias = 1.0 + scale * (bias - 1.0)
    damped_bias = np.clip(damped_bias, 0.1, None)

    eigvals_adj = eigvals * damped_bias**2
    Sigma_adj = (eigvecs * eigvals_adj) @ eigvecs.T
    Sigma_adj = (Sigma_adj + Sigma_adj.T) / 2
    return pd.DataFrame(Sigma_adj, index=cov.index, columns=cov.columns)


def effective_sample_size(n: int, *, halflife: float) -> int:
    """Kish's effective sample size (``1 / sum(w^2)``) of ``n``
    EWMA-weighted observations at the given half-life.

    EWMA exponentially downweights old observations, so the true
    independent-information count is far smaller than the raw row count
    ``n`` -- using ``n`` itself as a simulation length in
    :func:`eigenfactor_adjust` would make the simulated covariance
    "truer" than the real EWMA estimate, systematically underestimating
    the bias and under-correcting.
    """
    w = _ewma_weights(n, halflife)
    return max(round(1.0 / np.sum(w**2)), 2)


def estimate_factor_cov(
    factor_returns: pd.DataFrame,
    *,
    rng: np.random.Generator,
    halflife_vol: float = 42.0,
    halflife_corr: float = 200.0,
    newey_west_lags: int = 5,
    apply_eigenfactor_adjustment: bool = True,
    eigenfactor_simulations: int = 1000,
    eigenfactor_scale: float = 1.4,
) -> pd.DataFrame:
    """Full three-step Sigma_f pipeline: EWMA covariance, then Newey-West
    autocorrelation adjustment, then (by default) eigenfactor bias
    correction.

    ``apply_eigenfactor_adjustment=False`` is for bias-correction
    validation only (comparing standardized-residual dispersion with and
    without the correction) -- production use should always leave it
    ``True``.
    """
    cov = ewma_covariance(factor_returns, halflife_vol=halflife_vol, halflife_corr=halflife_corr)
    cov = newey_west_adjust(
        factor_returns, cov, halflife_vol=halflife_vol, max_lags=newey_west_lags
    )
    if apply_eigenfactor_adjustment:
        n_obs = len(factor_returns.dropna(how="all"))
        n_periods = effective_sample_size(n_obs, halflife=halflife_vol)
        cov = eigenfactor_adjust(
            cov,
            n_periods=n_periods,
            rng=rng,
            n_simulations=eigenfactor_simulations,
            scale=eigenfactor_scale,
        )
    return cov


def ledoit_wolf_shrinkage(returns: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Standard Ledoit-Wolf covariance shrunk toward a scaled identity.

    This NumPy implementation follows the Ledoit-Wolf estimator exposed by
    :func:`sklearn.covariance.ledoit_wolf`, without making scikit-learn a
    runtime dependency. The empirical covariance uses the maximum-likelihood
    ``1/n`` normalization and the target is ``mu * I`` where
    ``mu = trace(empirical_covariance) / n_assets``.

    Returns ``(shrunk_covariance, shrinkage)``. Use
    :func:`constant_correlation_shrinkage` for the distinct legacy estimator
    migrated from ``analysis_v2``.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("ledoit_wolf_shrinkage: returns must be a DataFrame")
    n_samples, n_features = returns.shape
    if n_samples < 2 or n_features < 1:
        raise ValueError("ledoit_wolf_shrinkage: need at least 2 samples and 1 feature")
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("ledoit_wolf_shrinkage: returns must contain only finite values")

    centered = values - values.mean(axis=0)
    empirical_covariance = centered.T @ centered / n_samples
    if n_features == 1:
        return empirical_covariance, 0.0

    squared = centered**2
    empirical_trace = squared.sum(axis=0) / n_samples
    mu = float(empirical_trace.sum() / n_features)
    beta_sum = float(np.sum(squared.T @ squared))
    delta_sum = float(np.sum((centered.T @ centered) ** 2) / n_samples**2)
    beta = (beta_sum / n_samples - delta_sum) / (n_features * n_samples)
    delta = (delta_sum - 2.0 * mu * empirical_trace.sum() + n_features * mu**2) / n_features
    beta = min(beta, delta)
    shrinkage = 0.0 if delta <= 0 or beta <= 0 else float(beta / delta)

    shrunk = (1.0 - shrinkage) * empirical_covariance
    shrunk.flat[:: n_features + 1] += shrinkage * mu
    return shrunk, shrinkage


def constant_correlation_shrinkage(returns: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Legacy shrinkage estimator using a constant-correlation target.

    Returns ``(shrunk_cov, shrinkage)`` where ``shrinkage`` in ``[0, 1]``
    is the estimated optimal shrinkage intensity (0 = pure sample
    covariance, 1 = pure target). ``(sample_cov, 0.0)`` is returned
    unchanged if fewer than 2 assets are given, or if all sample
    variances are negligible (``< 1e-12``). Matches
    ``analysis_v2.optimization.py::ledoit_wolf_shrinkage`` exactly, including
    its O(p^2) loops. It is not the scaled-identity estimator conventionally
    exposed under the unqualified Ledoit-Wolf name.
    """
    n, p = returns.shape
    if p <= 1:
        return returns.cov().to_numpy(), 0.0

    sample_cov = returns.cov().to_numpy()

    var_vector = np.diag(sample_cov)
    if np.max(var_vector) < 1e-12:
        return sample_cov, 0.0
    std_vector = np.sqrt(var_vector)
    correlation = sample_cov / np.outer(std_vector, std_vector)

    avg_corr = (correlation.sum().sum() - p) / (p * (p - 1)) if p > 1 else 0.0

    target = np.outer(std_vector, std_vector) * avg_corr
    np.fill_diagonal(target, var_vector)

    returns_centered = returns.to_numpy() - returns.to_numpy().mean(axis=0)

    pi_sum = 0.0
    for i in range(p):
        for j in range(p):
            diff = returns_centered[:, i] * returns_centered[:, j] - sample_cov[i, j]
            var_cov = (diff**2).mean()
            pi_sum += var_cov * n / ((n - 1) ** 3)

    rho_sum = 0.0
    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            diff_i = returns_centered[:, i] ** 2 - var_vector[i]
            diff_j = returns_centered[:, j] ** 2 - var_vector[j]
            var_target = (diff_i * diff_j).mean()
            rho_sum += var_target

    gamma_sum = ((sample_cov - target) ** 2).sum()

    if gamma_sum == 0:
        shrinkage = 1.0
    else:
        shrinkage = max(0.0, min(1.0, (pi_sum - rho_sum) / (n * gamma_sum)))

    shrunk_cov = (1 - shrinkage) * sample_cov + shrinkage * target

    return shrunk_cov, float(shrinkage)
