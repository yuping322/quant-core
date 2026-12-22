from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.factors.neutralize import neutralize


def test_neutralize_single_industry_is_nan_by_default():
    panel = pd.DataFrame({f"S{i}": [float(i)] for i in range(15)})
    industry = pd.Series({f"S{i}": "tech" for i in range(15)})
    result = neutralize(panel, industry=industry, min_group_size=10)
    assert result.loc[0].isna().all()


def test_neutralize_can_explicitly_pass_through_insufficient_rows():
    panel = pd.DataFrame({f"S{i}": [float(i)] for i in range(5)})
    industry = pd.Series({f"S{i}": "tech" for i in range(5)})
    result = neutralize(
        panel,
        industry=industry,
        min_group_size=10,
        on_insufficient="passthrough",
    )
    np.testing.assert_allclose(result.loc[0].to_numpy(), panel.loc[0].to_numpy())


def test_neutralize_can_raise_on_insufficient_rows():
    panel = pd.DataFrame({"A": [1.0], "B": [2.0]})
    industry = pd.Series({"A": "tech", "B": "finance"})
    with np.testing.assert_raises(ValueError):
        neutralize(panel, industry=industry, min_group_size=10, on_insufficient="raise")


def test_neutralize_below_min_group_size_is_nan():
    panel = pd.DataFrame({f"S{i}": [float(i)] for i in range(5)})
    industry = pd.Series({f"S{i}": "tech" if i % 2 else "finance" for i in range(5)})
    result = neutralize(panel, industry=industry, min_group_size=10)
    assert result.loc[0].isna().all()


def test_neutralize_excludes_symbols_with_missing_industry():
    symbols = [f"S{i}" for i in range(20)]
    panel = pd.DataFrame({s: [float(i)] for i, s in enumerate(symbols)})
    industry = pd.Series({s: ("tech" if i < 10 else "finance") for i, s in enumerate(symbols)})
    industry["S5"] = np.nan
    result = neutralize(panel, industry=industry, min_group_size=5)
    assert pd.isna(result.loc[0, "S5"])


def test_neutralize_two_groups_produces_residuals(rng):
    symbols = [f"S{i}" for i in range(30)]
    values = rng.normal(size=30)
    panel = pd.DataFrame({s: [v] for s, v in zip(symbols, values, strict=True)})
    industry = pd.Series({s: ("tech" if i < 15 else "finance") for i, s in enumerate(symbols)})
    result = neutralize(panel, industry=industry, min_group_size=10)
    assert result.loc[0].notna().all()
    # residuals should have (approximately) zero mean per group after
    # removing the rank-based industry effect
    tech_mean = result.loc[0, symbols[:15]].mean()
    fin_mean = result.loc[0, symbols[15:]].mean()
    assert abs(tech_mean) < 0.3
    assert abs(fin_mean) < 0.3


def test_neutralize_does_not_mutate_input(rng):
    symbols = [f"S{i}" for i in range(20)]
    panel = pd.DataFrame({s: rng.normal(size=3) for s in symbols}).T.reset_index(drop=True).T
    panel.columns = symbols
    before = panel.copy()
    industry = pd.Series({s: ("a" if i < 10 else "b") for i, s in enumerate(symbols)})
    neutralize(panel, industry=industry, min_group_size=5)
    pd.testing.assert_frame_equal(panel, before)
