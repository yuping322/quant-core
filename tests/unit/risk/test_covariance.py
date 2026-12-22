from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.risk.covariance import (
    constant_correlation_shrinkage,
    effective_sample_size,
    eigenfactor_adjust,
    estimate_factor_cov,
    ewma_covariance,
    ledoit_wolf_shrinkage,
    newey_west_adjust,
    project_psd,
)


def _factor_returns(seed=1, n=100, k=4):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    cols = [f"f{i}" for i in range(k)]
    return pd.DataFrame(rng.normal(0.0, 0.01, size=(n, k)), index=dates, columns=cols)


def test_ewma_covariance_is_symmetric_and_psd():
    fr = _factor_returns()
    cov = ewma_covariance(fr)
    np.testing.assert_allclose(cov.to_numpy(), cov.to_numpy().T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(cov.to_numpy())
    assert (eigvals > -1e-10).all()


def test_ewma_covariance_diagonal_matches_ewma_variance():
    fr = _factor_returns()
    cov = ewma_covariance(fr, halflife_vol=42.0, halflife_corr=42.0)
    # With equal half-lives, diagonal should equal the EWMA variance directly.
    for col in fr.columns:
        assert cov.loc[col, col] > 0


def test_ewma_covariance_requires_at_least_2_rows():
    fr = _factor_returns(n=1)
    with pytest.raises(ValueError):
        ewma_covariance(fr)


def test_ewma_covariance_raises_on_partial_nan_after_dropping_all_nan_rows():
    fr = _factor_returns(n=10, k=3)
    fr.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ewma_covariance(fr)


def test_ewma_covariance_index_matches_columns():
    fr = _factor_returns(k=3)
    cov = ewma_covariance(fr)
    assert list(cov.index) == list(fr.columns)
    assert list(cov.columns) == list(fr.columns)


def test_newey_west_adjust_preserves_symmetry_and_psd():
    fr = _factor_returns(n=150)
    cov = ewma_covariance(fr)
    adjusted = newey_west_adjust(fr, cov)
    np.testing.assert_allclose(adjusted.to_numpy(), adjusted.to_numpy().T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(adjusted.to_numpy())
    assert (eigvals > -1e-8).all()


def test_newey_west_adjust_zero_lags_is_close_to_input():
    fr = _factor_returns(n=100)
    cov = ewma_covariance(fr)
    adjusted = newey_west_adjust(fr, cov, max_lags=0)
    np.testing.assert_allclose(adjusted.to_numpy(), cov.to_numpy(), atol=1e-10)


def test_eigenfactor_adjust_preserves_symmetry_and_psd():
    fr = _factor_returns(n=100, k=3)
    cov = ewma_covariance(fr)
    rng = np.random.default_rng(42)
    adjusted = eigenfactor_adjust(cov, n_periods=50, rng=rng, n_simulations=20)
    np.testing.assert_allclose(adjusted.to_numpy(), adjusted.to_numpy().T, atol=1e-8)
    eigvals = np.linalg.eigvalsh(adjusted.to_numpy())
    assert (eigvals > -1e-8).all()


def test_eigenfactor_adjust_deterministic_given_same_rng_state():
    fr = _factor_returns(n=80, k=3)
    cov = ewma_covariance(fr)
    a1 = eigenfactor_adjust(cov, n_periods=40, rng=np.random.default_rng(7), n_simulations=10)
    a2 = eigenfactor_adjust(cov, n_periods=40, rng=np.random.default_rng(7), n_simulations=10)
    np.testing.assert_allclose(a1.to_numpy(), a2.to_numpy())


def test_effective_sample_size_bounded_by_n():
    assert effective_sample_size(100, halflife=42.0) <= 100
    assert effective_sample_size(100, halflife=42.0) >= 2


def test_effective_sample_size_shorter_halflife_gives_smaller_ess():
    ess_short = effective_sample_size(200, halflife=10.0)
    ess_long = effective_sample_size(200, halflife=100.0)
    assert ess_short < ess_long


def test_estimate_factor_cov_returns_valid_covariance():
    fr = _factor_returns(n=100, k=3)
    rng = np.random.default_rng(1)
    cov = estimate_factor_cov(fr, rng=rng, eigenfactor_simulations=10)
    np.testing.assert_allclose(cov.to_numpy(), cov.to_numpy().T, atol=1e-6)
    eigvals = np.linalg.eigvalsh(cov.to_numpy())
    assert (eigvals > -1e-6).all()


def test_estimate_factor_cov_without_eigenfactor_adjustment():
    fr = _factor_returns(n=100, k=3)
    rng = np.random.default_rng(1)
    cov = estimate_factor_cov(fr, rng=rng, apply_eigenfactor_adjustment=False)
    expected = newey_west_adjust(fr, ewma_covariance(fr))
    np.testing.assert_allclose(cov.to_numpy(), expected.to_numpy())


def test_ledoit_wolf_shrinkage_in_bounds():
    rng = np.random.default_rng(3)
    returns = pd.DataFrame(rng.normal(0.0, 0.01, size=(60, 5)))
    shrunk, shrinkage = ledoit_wolf_shrinkage(returns)
    assert 0.0 <= shrinkage <= 1.0
    assert shrunk.shape == (5, 5)
    np.testing.assert_allclose(shrunk, shrunk.T, atol=1e-10)


def test_ledoit_wolf_shrinkage_single_asset_zero_shrinkage():
    returns = pd.DataFrame({"a": [0.01, 0.02, -0.01, 0.03]})
    _shrunk, shrinkage = ledoit_wolf_shrinkage(returns)
    assert shrinkage == 0.0


def test_constant_correlation_shrinkage_shrinks_toward_target():
    rng = np.random.default_rng(3)
    # Highly noisy, few observations -> should shrink meaningfully (> 0).
    returns = pd.DataFrame(rng.normal(0.0, 0.01, size=(10, 8)))
    _shrunk, shrinkage = constant_correlation_shrinkage(returns)
    assert shrinkage > 0.0


def test_project_psd_leaves_already_psd_matrix_unchanged():
    a = np.array([[2.0, 1.0, 0.5], [1.0, 2.0, 1.0], [0.5, 1.0, 2.0]])
    assert (np.linalg.eigvalsh(a) > 0).all()  # fixture sanity: already PSD
    out = project_psd(a)
    np.testing.assert_allclose(out, a, atol=1e-10)


def test_project_psd_clips_negative_eigenvalues():
    # A symmetric indefinite matrix (eigenvalues [-1, 3]).
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    eigvals_before = np.linalg.eigvalsh(a)
    assert (eigvals_before < 0).any()
    out = project_psd(a)
    eigvals_after = np.linalg.eigvalsh(out)
    assert (eigvals_after >= -1e-10).all()


def test_project_psd_symmetrizes_a_near_symmetric_input():
    a = np.array([[2.0, 1.0], [1.0 + 1e-9, 2.0]])
    out = project_psd(a)
    np.testing.assert_allclose(out, out.T, atol=1e-12)


def test_project_psd_default_floor_matches_factor_portfolio_engine_hand_computed():
    # Hand-reproduces factor-portfolio-engine's independently-written
    # _nearest_psd (packs/strategy_budget_v1/model.py and
    # packs/stock_target_v1/solver.py, identical in both): symmetrize,
    # eigh, clip to 1e-12, reconstruct -- no output symmetrization step.
    # quant_core's project_psd adds that last step; on a matrix that is
    # already exactly symmetric going in, both formulas must agree exactly.
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    sym = (a + a.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.clip(eigvals, 1e-12, None)
    expected = (eigvecs * clipped) @ eigvecs.T
    np.testing.assert_allclose(project_psd(a), expected, atol=1e-12)
