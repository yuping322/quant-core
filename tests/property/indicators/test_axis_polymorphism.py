"""Axis-polymorphism property tests for quant_core.indicators.

Every function in this package that accepts ``quant_core._typing.Panel``
(``pd.Series | pd.DataFrame``) must be column-independent:

    f(panel)[col] == f(panel[col])

for every column, i.e. computing over the whole (date x symbol) panel at
once must give exactly the same answer as computing each symbol's column in
isolation. This is the core invariant of decision D1
(docs/migration/factor-core-plan.md): quant_core adds panel support to its
existing single-series functions via a widened type, not via a parallel
panel-shaped API, and this test is what makes that safe to do -- the panel
path and the single-series path are the same code path, but nothing stops
a rolling/ewm/np.where call from accidentally reducing across columns
instead of down rows, and this suite is what would catch it.

Every public Panel-typed function in the package has an entry in CASES
below; this is meant to be exhaustive, not a sample.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from quant_core.indicators import (
    candle,
    channel,
    moving,
    oscillator,
    qlib_compat,
    trend,
    ts_ops,
    volatility,
    volume,
    wilder,
)

# Each case: (function, argument roles in call order, extra kwargs).
# A role is a key into the `panels` dict built per-test from
# panel_ohlc_factory (open/high/low/close/volume) plus "cond", a derived
# boolean panel.
Case = tuple[Callable, tuple[str, ...], dict]

CASES: list[Case] = [
    # candle.py
    (candle.body_ratio, ("open", "high", "low", "close"), {}),
    (candle.upper_shadow_ratio, ("high", "low", "open", "close"), {}),
    (candle.lower_shadow_ratio, ("low", "high", "open", "close"), {}),
    (candle.close_location_value, ("high", "low", "close"), {}),
    (candle.high_low_ratio, ("high", "low"), {}),
    (candle.close_open_ratio, ("close", "open"), {}),
    # channel.py
    (channel.highest, ("close",), {"window": 5}),
    (channel.lowest, ("close",), {"window": 5}),
    (channel.hhv, ("high",), {"window": 5}),
    (channel.llv, ("low",), {"window": 5}),
    (channel.boll, ("close",), {"window": 10}),
    (channel.boll_width, ("close",), {"window": 10, "relative": True}),
    (channel.percentile_rank, ("close",), {"window": 10}),
    (channel.distance_to_high, ("close",), {"window": 10}),
    (channel.distance_to_low, ("close",), {"window": 10}),
    (channel.breakout_strength, ("close",), {"window": 10}),
    # moving.py
    (moving.ma, ("close",), {"window": 5}),
    (moving.sma, ("close",), {"window": 5}),
    (moving.ema, ("close",), {"span": 5}),
    (moving.ema_halflife, ("close",), {"halflife": 5.0}),
    (moving.wma, ("close",), {"window": 5}),
    (moving.sma_cn, ("close",), {"n": 9, "m": 2}),
    (moving.weighted_ma, ("close",), {"weights": [1.0, 2.0, 3.0]}),
    (moving.kama, ("close",), {"window": 10}),
    # oscillator.py
    (oscillator.macd, ("close",), {}),
    (oscillator.rsi, ("close",), {"window": 10}),
    (oscillator.kdj, ("high", "low", "close"), {}),
    (oscillator.wr, ("high", "low", "close"), {"window": 10}),
    (oscillator.cci, ("high", "low", "close"), {"window": 10}),
    # trend.py
    (trend.bias, ("close",), {"window": 10}),
    (trend.roc, ("close",), {"window": 5}),
    (trend.momentum, ("close",), {"window": 5}),
    (trend.sar, ("high", "low"), {}),
    (trend.adx, ("high", "low", "close"), {"window": 10}),
    (trend.dmi, ("high", "low", "close"), {"window": 10}),
    (trend.ma_multi_align, ("close",), {"windows": (3, 5, 10)}),
    # ts_ops.py
    (ts_ops.ref, ("close",), {"periods": 2}),
    (ts_ops.ts_diff, ("close",), {"periods": 1}),
    (ts_ops.ts_sum, ("close",), {"window": 5}),
    (ts_ops.ts_std, ("close",), {"window": 5}),
    (ts_ops.ts_mean, ("close",), {"window": 5}),
    (ts_ops.ts_autocorr, ("close",), {"window": 11, "lag": 5}),
    (ts_ops.ts_slope, ("close",), {"window": 5}),
    (ts_ops.ts_rank, ("close",), {"window": 5}),
    (ts_ops.ts_count, ("cond",), {"window": 5}),
    (ts_ops.ts_all, ("cond",), {"window": 5}),
    (ts_ops.ts_any, ("cond",), {"window": 5}),
    # wilder.py
    (wilder.wilder_sum_smooth, ("close",), {"window": 5, "skip": 1}),
    (wilder.wilder_mean_smooth, ("close",), {"window": 5}),
    (wilder.ema_seeded, ("close",), {"window": 5}),
    # qlib_compat.py
    (qlib_compat.qlib_mean, ("close",), {"window": 5}),
    (qlib_compat.qlib_std, ("close",), {"window": 5}),
    (qlib_compat.qlib_sum, ("close",), {"window": 5}),
    (qlib_compat.qlib_max, ("close",), {"window": 5}),
    (qlib_compat.qlib_min, ("close",), {"window": 5}),
    (qlib_compat.qlib_quantile, ("close",), {"window": 5, "q": 0.8}),
    (qlib_compat.qlib_rank_pct, ("close",), {"window": 5}),
    (qlib_compat.qlib_idxmax, ("close",), {"window": 5}),
    (qlib_compat.qlib_idxmin, ("close",), {"window": 5}),
    (qlib_compat.qlib_ols_slope, ("close",), {"window": 5}),
    (qlib_compat.qlib_ols_rsquare, ("close",), {"window": 5}),
    (qlib_compat.qlib_ols_resi, ("close",), {"window": 5}),
    (qlib_compat.qlib_corr, ("close", "volume"), {"window": 5}),
    (ts_ops.bars_since, ("cond",), {}),
    (ts_ops.bars_since_count, ("cond",), {}),
    (ts_ops.cross, ("close", "open"), {}),
    # ts_ops.py, F3 additions -- dma's scalar-alpha path only (it delegates
    # to .ewm(), already covered generally); its Panel-alpha recursion
    # path gets a dedicated, stronger test below since CASES only carries
    # static kwargs, not per-seed panel-valued ones.
    (ts_ops.dma, ("close",), {"alpha": 0.4}),
    (ts_ops.ts_zscore, ("close",), {"window": 5}),
    (ts_ops.ts_argmax, ("close",), {"window": 5}),
    (ts_ops.ts_argmin, ("close",), {"window": 5}),
    (ts_ops.ts_corr, ("close", "open"), {"window": 5}),
    (ts_ops.ts_cov, ("close", "open"), {"window": 5}),
    # volatility.py
    (volatility.true_range, ("high", "low", "close"), {}),
    (volatility.atr, ("high", "low", "close"), {"window": 10}),
    (volatility.atr_norm, ("high", "low", "close"), {"window": 10}),
    (volatility.parkinson_volatility, ("high", "low"), {"window": 10, "periods_per_year": None}),
    (
        volatility.garman_klass_volatility,
        ("open", "high", "low", "close"),
        {"window": 10, "periods_per_year": None},
    ),
    (
        volatility.rogers_satchell_volatility,
        ("open", "high", "low", "close"),
        {"window": 10, "periods_per_year": None},
    ),
    # volume.py
    (volume.obv, ("close", "volume"), {}),
    (volume.vwma, ("close", "volume"), {"window": 5}),
    (volume.mfi, ("high", "low", "close", "volume"), {"window": 10}),
    (volume.cmf, ("high", "low", "close", "volume"), {"window": 10}),
    (volume.force_index, ("close", "volume"), {}),
    (volume.vol_ratio, ("volume",), {"window": 5}),
    (volume.vol_ratio_cross, ("volume",), {"short": 3, "long": 8}),
]


def _case_id(case: Case) -> str:
    fn, _roles, _kwargs = case
    return f"{fn.__module__.rsplit('.', 1)[-1]}.{fn.__name__}"


def _assert_matches(panel_col: pd.Series, series_result: pd.Series) -> None:
    a, b = panel_col.to_numpy(), series_result.to_numpy()
    assert a.shape == b.shape
    if a.dtype == bool or b.dtype == bool:
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(
            a.astype(float), b.astype(float), rtol=1e-9, atol=1e-9, equal_nan=True
        )


def _panels(
    panel_ohlc_factory, *, n_dates: int, n_symbols: int, seed: int
) -> dict[str, pd.DataFrame]:
    panels = panel_ohlc_factory(n_dates, n_symbols, seed=seed)
    # A boolean panel derived from the same close data, for the
    # condition-taking functions (ts_all/ts_any/ts_count/bars_since*).
    panels["cond"] = panels["close"] > panels["close"].rolling(3).mean()
    return panels


@pytest.mark.parametrize("case", CASES, ids=_case_id)
@pytest.mark.parametrize("seed", [1, 2])
def test_column_independent(panel_ohlc_factory, case: Case, seed: int) -> None:
    fn, roles, kwargs = case
    panels = _panels(panel_ohlc_factory, n_dates=50, n_symbols=3, seed=seed)

    panel_args = [panels[role] for role in roles]
    panel_result = fn(*panel_args, **kwargs)

    for symbol in panels["close"].columns:
        series_args = [panels[role][symbol] for role in roles]
        series_result = fn(*series_args, **kwargs)

        if isinstance(panel_result, tuple):
            assert isinstance(series_result, tuple)
            assert len(panel_result) == len(series_result)
            for panel_part, series_part in zip(panel_result, series_result, strict=True):
                _assert_matches(panel_part[symbol], series_part)
        else:
            _assert_matches(panel_result[symbol], series_result)


def test_every_panel_function_is_covered() -> None:
    """Guards against silently forgetting to add a new indicator here."""
    import quant_core.indicators as pkg

    covered_names = {fn.__name__ for fn, _roles, _kwargs in CASES}
    missing = set(pkg.__all__) - covered_names
    assert not missing, f"indicators missing from CASES: {sorted(missing)}"


@pytest.mark.parametrize("seed", [1, 2])
def test_dma_panel_alpha_column_independent(panel_ohlc_factory, seed: int) -> None:
    """dma's Panel-alpha path is a row-by-row recursion vectorized over
    (n_rows, n_symbols) arrays (like kama/sar in F1) -- the one part of
    dma real enough to need its own column-independence check, since
    CASES above only exercises the scalar-alpha path (a thin .ewm()
    delegate already covered by every other rolling-based function)."""
    panels = _panels(panel_ohlc_factory, n_dates=40, n_symbols=3, seed=seed)
    close = panels["close"]
    # A panel-shaped alpha in (0, 1], derived from |returns| so it varies
    # by both date and symbol.
    alpha = (close.pct_change().abs().clip(upper=0.99) + 0.01).fillna(0.5)

    panel_result = ts_ops.dma(close, alpha=alpha)
    for symbol in close.columns:
        series_result = ts_ops.dma(close[symbol], alpha=alpha[symbol])
        _assert_matches(panel_result[symbol], series_result)
