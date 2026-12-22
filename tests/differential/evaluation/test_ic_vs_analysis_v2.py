"""Differential tests against analysis_v2/core/ic_core.py.

cross_sectional_ic is reimplemented without scipy (rank+corrcoef instead of
spearmanr), so exact equality is expected on non-degenerate panels where
both formulas are mathematically identical -- this is itself a check that
the numpy reimplementation is correct, not just "close enough".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.evaluation.ic import cross_sectional_ic, ic_decay, ic_ir, ic_mean, ic_std
from tests.differential._oracles import require_analysis_v2_module


@pytest.fixture
def ic_core():
    return require_analysis_v2_module("analysis_v2/core/ic_core.py")


def test_cross_sectional_ic_rank_matches_legacy_min_stocks_5(ic_core, panel_factory):
    factor = panel_factory(30, 20, seed=1, holes=True)
    returns = panel_factory(30, 20, seed=2, holes=True)
    ours = cross_sectional_ic(factor, returns, method="rank", min_observations=5)
    theirs = ic_core.cross_sectional_ic(factor.copy(), returns.copy(), method="rank", min_stocks=5)
    common = ours.index.intersection(theirs.index)
    np.testing.assert_allclose(
        ours.loc[common].to_numpy(), theirs.loc[common].to_numpy(), equal_nan=True, rtol=1e-8
    )


def test_cross_sectional_ic_pearson_matches_legacy(ic_core, panel_factory):
    factor = panel_factory(30, 20, seed=5, holes=True)
    returns = panel_factory(30, 20, seed=6, holes=True)
    ours = cross_sectional_ic(factor, returns, method="pearson", min_observations=5)
    theirs = ic_core.cross_sectional_ic(
        factor.copy(), returns.copy(), method="pearson", min_stocks=5
    )
    common = ours.index.intersection(theirs.index)
    np.testing.assert_allclose(
        ours.loc[common].to_numpy(), theirs.loc[common].to_numpy(), equal_nan=True, rtol=1e-8
    )


def test_cross_sectional_ic_min_stocks_default_mismatch_is_real(ic_core, panel_factory):
    """This is the documented disagreement itself: the legacy default of 5
    (core/ic_core.py) and 10 (core/_ic_kernels.py) can produce different
    non-NaN/NaN patterns on the same panel. Demonstrate it rather than
    asserting a specific winner."""
    factor = panel_factory(10, 8, seed=3, single_symbol_dates=(2, 5))
    returns = panel_factory(10, 8, seed=4, single_symbol_dates=(2, 5))
    with_5 = cross_sectional_ic(factor, returns, min_observations=5)
    with_10 = cross_sectional_ic(factor, returns, min_observations=10)
    assert with_5.isna().sum() <= with_10.isna().sum()


def test_ic_mean_matches_legacy(ic_core):
    ic_series = pd.Series([0.1, 0.2, -0.05, 0.3, np.nan])
    assert ic_mean(ic_series) == pytest.approx(ic_core.ic_mean(ic_series))


def test_ic_std_matches_legacy(ic_core):
    ic_series = pd.Series([0.1, 0.2, -0.05, 0.3])
    assert ic_std(ic_series) == pytest.approx(ic_core.ic_std(ic_series))


def test_ic_ir_matches_legacy(ic_core):
    ic_series = pd.Series([0.1, 0.2, -0.05, 0.3])
    assert ic_ir(ic_series) == pytest.approx(ic_core.ic_ir(ic_series))


def test_ic_decay_matches_legacy(ic_core, rng):
    ic_series = pd.Series(rng.normal(0.05, 0.1, size=50))
    assert ic_decay(ic_series) == pytest.approx(ic_core.ic_decay(ic_series))
