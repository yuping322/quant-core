"""Moving averages.

Copied from analysis_v2/analysis_v2/indicators/indicators.py (zero internal
dependencies in the source) with signatures made keyword-only past the
primary series argument, per docs/api-design.md.
"""

from __future__ import annotations

import numpy as np

from quant_core._panel import full_like, wrap_like
from quant_core._typing import Panel
from quant_core._validate import require_series_or_dataframe


def ma(series: Panel, *, window: int) -> Panel:
    """Simple moving average.

    Parameters
    ----------
    series : pd.Series | pd.DataFrame
        A single price series, or a wide (date x symbol) panel of them --
        computed independently per column.
    window : int
        Rolling window size, >= 1.

    Returns
    -------
    pd.Series | pd.DataFrame
        Same shape as ``series``. First ``window - 1`` values are NaN.
    """
    require_series_or_dataframe(series)
    if window < 1:
        raise ValueError(f"ma: window must be >= 1, got {window}")
    return series.rolling(window=window).mean()


def sma(series: Panel, *, window: int) -> Panel:
    """Alias for :func:`ma`."""
    return ma(series, window=window)


def ema(series: Panel, *, span: int) -> Panel:
    """Exponential moving average (``adjust=False``, i.e. the recursive form).

    Parameters
    ----------
    series : pd.Series | pd.DataFrame
    span : int
        EMA span, >= 1. alpha = 2 / (span + 1).
    """
    require_series_or_dataframe(series)
    if span < 1:
        raise ValueError(f"ema: span must be >= 1, got {span}")
    return series.ewm(span=span, adjust=False).mean()


def ema_halflife(series: Panel, *, halflife: float) -> Panel:
    """Exponentially weighted mean parameterized by half-life rather than
    span, using pandas' weighted-average form (``adjust=True``, the
    pandas default).

    Ported for ``analysis_v2/factors/barra.py``'s momentum factor
    (``log_returns.shift(lag).ewm(halflife=halflife).mean()``) and other
    Barra-style risk-model factors that specify decay as a half-life in
    trading days rather than a span -- unlike :func:`ema` (``adjust=False``,
    the recursive/streaming form used by most technical indicators in this
    package), this uses ``adjust=True`` deliberately, matching the source's
    own unmodified ``.ewm(halflife=...).mean()`` call: a decay in
    half-life units is a batch/backtest convention, not a streaming one,
    and changing ``adjust`` would silently change every early-window value
    (see pandas' own documentation of the two forms' warm-up difference).

    Parameters
    ----------
    series : pd.Series | pd.DataFrame
    halflife : float
        Number of periods for the weight to decay by half, > 0.
    """
    require_series_or_dataframe(series)
    if not (halflife > 0):
        raise ValueError(f"ema_halflife: halflife must be > 0, got {halflife}")
    return series.ewm(halflife=halflife, adjust=True).mean()


def wma(series: Panel, *, window: int) -> Panel:
    """Linearly weighted moving average (most recent value weighted highest)."""
    require_series_or_dataframe(series)
    if window < 1:
        raise ValueError(f"wma: window must be >= 1, got {window}")
    clean = series.replace([np.inf, -np.inf], np.nan)
    weights = np.arange(1, window + 1)
    return clean.rolling(window=window).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )


def kama(close: Panel, *, window: int = 20) -> Panel:
    """Kaufman's Adaptive Moving Average.

    Parameters
    ----------
    close : pd.Series | pd.DataFrame
    window : int
        Efficiency-ratio lookback window, default 20.
    """
    require_series_or_dataframe(close, "close")
    c = close.to_numpy(dtype=float)
    n = c.shape[0]
    if n < window:
        return full_like(close, np.nan)
    # c[:1] is the row-0 slice: shape (1,) for a Series, (1, n_symbols) for a
    # panel -- either way the shape np.diff's `prepend` needs to match c on
    # every axis but 0.
    prepend = c[:1]
    change = np.abs(c[window:] - c[: n - window])
    abs_diff = np.abs(np.diff(c, axis=0, prepend=prepend))
    volatility = np.cumsum(abs_diff, axis=0)
    vol_diff = volatility[window:] - volatility[: n - window]
    er = change / (vol_diff + 1e-12)
    fast_sc = 2.0 / 3.0
    slow_sc = 2.0 / 31.0
    smoothing = er * (fast_sc - slow_sc) + slow_sc
    smoothing_sq = smoothing * smoothing
    kama_arr = np.full_like(c, np.nan, dtype=float)
    kama_arr[window - 1] = c[window - 1]
    # Recursion is row-by-row but, for a panel, each column's recursion is
    # independent of the others -- the loop below updates every column of
    # row i from row i-1 in one vectorized step, not one Python call per
    # symbol.
    for i in range(window, n):
        kama_arr[i] = kama_arr[i - 1] + smoothing_sq[i - window] * (c[i] - kama_arr[i - 1])
    return wrap_like(kama_arr, close)
