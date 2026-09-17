"""Unit tests for the F3 additions to quant_core.indicators.ts_ops: dma,
ts_zscore, ts_argmax, ts_argmin, ts_corr, ts_cov.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.exceptions import AlignmentError
from quant_core.indicators.ts_ops import dma, ts_argmax, ts_argmin, ts_corr, ts_cov, ts_zscore


def test_dma_scalar_alpha_matches_ewm():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = dma(s, alpha=0.3)
    expected = s.ewm(alpha=0.3, adjust=False).mean()
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy())


def test_dma_scalar_alpha_rejects_out_of_range():
    s = pd.Series([1.0, 2.0])
    with pytest.raises(ValueError):
        dma(s, alpha=0.0)
    with pytest.raises(ValueError):
        dma(s, alpha=1.5)


def test_dma_array_alpha_hand_computed():
    s = pd.Series([10.0, 20.0, 30.0])
    alpha = pd.Series([0.5, 0.5, 0.5])
    result = dma(s, alpha=alpha)
    # result[0] = 10; result[1] = 0.5*20 + 0.5*10 = 15; result[2] = 0.5*30+0.5*15 = 22.5
    np.testing.assert_allclose(result.to_numpy(), [10.0, 15.0, 22.5])


def test_dma_array_alpha_nan_treated_as_one():
    s = pd.Series([10.0, 20.0, 30.0])
    alpha = pd.Series([0.5, np.nan, 0.5])
    result = dma(s, alpha=alpha)
    # result[1] uses alpha=1.0 -> result[1] = 20 exactly
    assert result.iloc[1] == pytest.approx(20.0)


def test_dma_array_alpha_rejects_misaligned():
    s = pd.Series([1.0, 2.0], index=[0, 1])
    alpha = pd.Series([0.5, 0.5], index=[1, 2])
    with pytest.raises(AlignmentError):
        dma(s, alpha=alpha)


def test_dma_empty_input():
    s = pd.Series([], dtype=float)
    alpha = pd.Series([], dtype=float)
    result = dma(s, alpha=alpha)
    assert len(result) == 0


def test_ts_zscore_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    result = ts_zscore(s, window=4)
    m, sd = s.mean(), s.std()
    expected_last = (4.0 - m) / (sd + 1e-10)
    assert result.iloc[-1] == pytest.approx(expected_last)


def test_ts_argmax_hand_computed():
    s = pd.Series([5.0, 1.0, 9.0, 2.0])
    result = ts_argmax(s, window=3)
    # window ending at idx3: [1,9,2] -> argmax=1 (position of 9 within window)
    assert result.iloc[3] == pytest.approx(1.0)


def test_ts_argmin_hand_computed():
    s = pd.Series([5.0, 1.0, 9.0, 2.0])
    result = ts_argmin(s, window=3)
    # window ending at idx3: [1,9,2] -> argmin=0 (position of 1)
    assert result.iloc[3] == pytest.approx(0.0)


def test_ts_corr_perfectly_correlated():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    y = x * 2 + 1
    result = ts_corr(x, y, window=5)
    assert result.iloc[-1] == pytest.approx(1.0)


def test_ts_corr_rejects_misaligned():
    x = pd.Series([1.0, 2.0], index=[0, 1])
    y = pd.Series([1.0, 2.0], index=[1, 2])
    with pytest.raises(AlignmentError):
        ts_corr(x, y, window=2)


def test_ts_corr_default_min_periods_is_loose():
    # Default (no min_periods) matches the original hardcoded min_periods=1
    # behavior -- a value is produced as soon as 2+ observations exist.
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    y = pd.Series([2.0, 1.0, 4.0, 3.0, 6.0])
    result = ts_corr(x, y, window=5)
    expected = x.rolling(5, min_periods=1).corr(y)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_ts_corr_explicit_min_periods_delays_first_value():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    y = pd.Series([2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0])
    result = ts_corr(x, y, window=5, min_periods=4)
    expected = x.rolling(5, min_periods=4).corr(y)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), equal_nan=True)
    # First 3 positions lack the required 4 observations -> NaN.
    assert result.iloc[:3].isna().all()
    assert result.iloc[3:].notna().all()


def test_ts_cov_matches_pandas_rolling_cov():
    x = pd.Series([1.0, 3.0, 2.0, 5.0, 4.0])
    y = pd.Series([2.0, 1.0, 4.0, 3.0, 6.0])
    result = ts_cov(x, y, window=3)
    expected = x.rolling(3, min_periods=1).cov(y)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_f3_ts_ops_do_not_mutate_input():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    y = pd.Series([4.0, 3.0, 2.0, 1.0])
    alpha = pd.Series([0.3, 0.3, 0.3, 0.3])
    before_s, before_x, before_y, before_alpha = s.copy(), x.copy(), y.copy(), alpha.copy()

    dma(s, alpha=alpha)
    ts_zscore(s, window=3)
    ts_argmax(s, window=3)
    ts_argmin(s, window=3)
    ts_corr(x, y, window=3)
    ts_cov(x, y, window=3)

    pd.testing.assert_series_equal(s, before_s)
    pd.testing.assert_series_equal(x, before_x)
    pd.testing.assert_series_equal(y, before_y)
    pd.testing.assert_series_equal(alpha, before_alpha)
