from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators.moving import ema, ema_halflife, kama, ma, sma, sma_cn, weighted_ma, wma


def _reference_sma_cn_loop(series: pd.Series, n: int, m: int) -> pd.Series:
    """Direct transcription of analysis_v2's own recursive ``_sma(series,
    n, m)`` (GTJA Alpha191 ``SMA(X,N,M)`` operator): seed at the first
    valid raw value, then ``Y[t] = (m*X[t] + (n-m)*Y[t-1]) / n``, carrying
    ``Y`` forward across a NaN in ``X``. This is the independent oracle
    :func:`sma_cn` is checked against -- not a copy of its implementation.
    """
    result = pd.Series(np.nan, index=series.index, dtype=float)
    if len(series) == 0:
        return result
    first_pos = series.first_valid_index()
    if first_pos is None:
        return result
    first_loc = series.index.get_loc(first_pos)
    result.iloc[first_loc] = series.iloc[first_loc]
    for i in range(first_loc + 1, len(series)):
        if pd.isna(series.iloc[i]):
            if not pd.isna(result.iloc[i - 1]):
                result.iloc[i] = result.iloc[i - 1]
        else:
            prev_val = (
                result.iloc[i - 1] if not pd.isna(result.iloc[i - 1]) else series.iloc[i]
            )
            result.iloc[i] = (m * series.iloc[i] + (n - m) * prev_val) / n
    return result


def test_ma_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = ma(s, window=3)
    expected = pd.Series([np.nan, np.nan, 2.0, 3.0, 4.0])
    pd.testing.assert_series_equal(result, expected)


def test_ma_rejects_window_below_one():
    with pytest.raises(ValueError):
        ma(pd.Series([1.0, 2.0]), window=0)


def test_sma_is_alias_of_ma():
    s = pd.Series(np.arange(10, dtype=float))
    pd.testing.assert_series_equal(sma(s, window=4), ma(s, window=4))


def test_ema_hand_computed_span_2():
    # alpha = 2/(2+1) = 2/3
    s = pd.Series([1.0, 2.0, 3.0])
    result = ema(s, span=2)
    e0 = 1.0
    e1 = (2.0 - e0) * (2 / 3) + e0
    e2 = (3.0 - e1) * (2 / 3) + e1
    np.testing.assert_allclose(result.to_numpy(), [e0, e1, e2])


def test_ema_rejects_span_below_one():
    with pytest.raises(ValueError):
        ema(pd.Series([1.0]), span=0)


def test_wma_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0])
    result = wma(s, window=3)
    # weights 1,2,3 -> (1*1+2*2+3*3)/6 = 14/6
    assert result.iloc[-1] == pytest.approx(14 / 6)


def test_kama_short_series_returns_all_nan():
    s = pd.Series([1.0, 2.0, 3.0])
    result = kama(s, window=10)
    assert result.isna().all()


def test_kama_constant_series_tracks_price():
    s = pd.Series([10.0] * 30)
    result = kama(s, window=10)
    valid = result.dropna()
    np.testing.assert_allclose(valid.to_numpy(), 10.0)


def test_ema_halflife_matches_pandas_oracle():
    # Oracle: a direct, unmodified call to pandas' own ewm(halflife=...,
    # adjust=True).mean() on a tiny synthetic series -- exactly the call
    # this function exists to reproduce for barra.py's momentum factor.
    s = pd.Series([1.0, 2.0, 4.0, 3.0, 5.0, 6.0])
    result = ema_halflife(s, halflife=3.0)
    expected = s.ewm(halflife=3.0, adjust=True).mean()
    pd.testing.assert_series_equal(result, expected)


def test_ema_halflife_rejects_non_positive_halflife():
    with pytest.raises(ValueError):
        ema_halflife(pd.Series([1.0, 2.0]), halflife=0)
    with pytest.raises(ValueError):
        ema_halflife(pd.Series([1.0, 2.0]), halflife=-1.0)


def test_ema_halflife_differs_from_span_ema_adjust_mode():
    # Documents *why* this is a separate function from ema(): ema() uses
    # adjust=False (recursive/streaming), ema_halflife uses adjust=True
    # (batch/weighted-average) -- they diverge on exactly the early,
    # still-warming-up values this distinction is about.
    s = pd.Series([1.0, 2.0, 4.0, 3.0, 5.0, 6.0])
    result = ema_halflife(s, halflife=3.0)
    streaming = s.ewm(halflife=3.0, adjust=False).mean()
    assert not np.allclose(result.to_numpy(), streaming.to_numpy())


def test_ema_halflife_works_on_dataframe():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]})
    result = ema_halflife(df, halflife=2.0)
    expected = df.ewm(halflife=2.0, adjust=True).mean()
    pd.testing.assert_frame_equal(result, expected)


def test_moving_functions_do_not_mutate_input(series_factory):
    s = series_factory(50, seed=1)
    original = s.copy()
    ma(s, window=5)
    ema(s, span=5)
    wma(s, window=5)
    kama(s, window=5)
    ema_halflife(s, halflife=5.0)
    pd.testing.assert_series_equal(s, original)


def test_sma_cn_matches_reference_loop_with_leading_nan():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(size=30))
    s.iloc[0] = np.nan  # leading NaN, e.g. from an upstream .diff()
    for n, m in [(9, 1), (9, 2), (13, 2), (20, 1), (11, 2)]:
        result = sma_cn(s, n=n, m=m)
        expected = _reference_sma_cn_loop(s, n, m)
        np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), atol=1e-9)


def test_sma_cn_seeds_at_first_raw_value_not_smoothed():
    s = pd.Series([5.0, 10.0, 15.0, 20.0])
    result = sma_cn(s, n=9, m=2)
    assert result.iloc[0] == pytest.approx(5.0)
    # Y[1] = (2*10 + 7*5) / 9
    assert result.iloc[1] == pytest.approx((2 * 10.0 + 7 * 5.0) / 9)


def test_sma_cn_matches_ewm_alpha_form():
    s = pd.Series(np.linspace(1.0, 5.0, 10))
    result = sma_cn(s, n=9, m=2)
    expected = s.ewm(alpha=2 / 9, adjust=False).mean()
    pd.testing.assert_series_equal(result, expected)


def test_sma_cn_rejects_invalid_n_or_m():
    s = pd.Series([1.0, 2.0])
    with pytest.raises(ValueError):
        sma_cn(s, n=0, m=1)
    with pytest.raises(ValueError):
        sma_cn(s, n=5, m=0)
    with pytest.raises(ValueError):
        sma_cn(s, n=5, m=6)


def test_sma_cn_works_on_dataframe():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]})
    result = sma_cn(df, n=9, m=2)
    expected = df.ewm(alpha=2 / 9, adjust=False).mean()
    pd.testing.assert_frame_equal(result, expected)


def test_weighted_ma_hand_computed():
    s = pd.Series([1.0, 2.0, 3.0])
    result = weighted_ma(s, weights=[1.0, 2.0, 3.0])
    # dot([1,2,3],[1,2,3]) / 6 = 14/6 -- matches wma(window=3) exactly.
    assert result.iloc[-1] == pytest.approx(14 / 6)
    assert result.iloc[:2].isna().all()


def test_weighted_ma_matches_wma_for_linear_weights():
    s = pd.Series(np.linspace(1.0, 10.0, 15))
    result = weighted_ma(s, weights=list(range(1, 6)))
    expected = wma(s, window=5)
    pd.testing.assert_series_equal(result, expected)


def test_weighted_ma_matches_alpha191_25_geometric_weights():
    # GTJA Alpha191 #25's own weight schedule: 0.9**i for i in range(12,0,-1).
    weights = [0.9**i for i in range(12, 0, -1)]
    s = pd.Series(np.linspace(1.0, 5.0, 20))

    def _reference(x: np.ndarray) -> float:
        return float(np.dot(x, weights) / sum(weights))

    expected = s.rolling(12).apply(_reference, raw=True)
    result = weighted_ma(s, weights=weights)
    pd.testing.assert_series_equal(result, expected)


def test_weighted_ma_rejects_empty_weights():
    with pytest.raises(ValueError):
        weighted_ma(pd.Series([1.0, 2.0]), weights=[])


def test_moving_functions_handle_nan_holes(series_factory):
    s = series_factory(50, seed=1, holes=True)
    # must not raise
    ma(s, window=5)
    ema(s, span=5)
    kama(s, window=5)
