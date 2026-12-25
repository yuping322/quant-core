"""Bounded oscillators: RSI, KDJ, WR, CCI, MACD."""

from __future__ import annotations

import numpy as np

from quant_core._panel import full_like, wrap_like
from quant_core._typing import Panel
from quant_core._validate import require_aligned, require_series_or_dataframe
from quant_core.indicators.moving import ema


def macd(
    close: Panel, *, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[Panel, Panel, Panel]:
    """MACD. Returns (dif, dea, histogram) where histogram = (dif - dea) * 2."""
    require_series_or_dataframe(close)
    if len(close) < slow:
        nan_panel = full_like(close, np.nan)
        return nan_panel, nan_panel, nan_panel
    ema_fast = ema(close, span=fast)
    ema_slow = ema(close, span=slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, span=signal)
    hist = (dif - dea) * 2
    return dif, dea, hist


def rsi(close: Panel, *, window: int = 14) -> Panel:
    """Relative Strength Index in [0, 100].

    gain == loss == 0 (flat) -> NaN; gain > 0, loss == 0 -> 100.
    """
    require_series_or_dataframe(close)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(
            loss == 0,
            np.where(gain == 0, np.nan, 100.0),
            100 - (100 / (1 + gain / loss)),
        )
    return wrap_like(value, close)


def kdj(
    high: Panel,
    low: Panel,
    close: Panel,
    *,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
) -> tuple[Panel, Panel, Panel]:
    """Stochastic KDJ. Returns (K, D, J)."""
    require_aligned(high, low, close, names=("high", "low", "close"))
    low_n = low.rolling(window=n).min()
    high_n = high.rolling(window=n).max()
    denom = high_n - low_n
    rsv = wrap_like(np.where(denom == 0, np.nan, (close - low_n) / denom * 100), close)
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def wr(high: Panel, low: Panel, close: Panel, *, window: int = 14) -> Panel:
    """Williams %R in [-100, 0]."""
    require_aligned(high, low, close, names=("high", "low", "close"))
    high_n = high.rolling(window=window).max()
    low_n = low.rolling(window=window).min()
    denom = high_n - low_n
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where(denom == 0, np.nan, (high_n - close) / denom * -100)
    return wrap_like(value, close)


def _rolling_mean_abs_deviation(series: Panel, *, window: int) -> Panel:
    """Rolling mean(|x - window_mean(x)|), vectorized via
    ``sliding_window_view`` instead of a per-window Python callback. Strict
    warm-up (pandas default ``min_periods=window``, matching this module's
    own ``.rolling(window=window).mean()`` calls) -- a window containing
    any NaN is NaN, not just the leading warm-up.
    """
    values = series.to_numpy(dtype=float)
    is_series = values.ndim == 1
    grid = values[:, None] if is_series else values
    n_rows, n_cols = grid.shape

    result = np.full((n_rows, n_cols), np.nan)
    if n_rows >= window:
        n_win = n_rows - window + 1
        step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
        for s0 in range(0, n_win, step):
            s1 = min(n_win, s0 + step)
            windows = np.lib.stride_tricks.sliding_window_view(
                grid[s0 : s1 + window - 1], window, axis=0
            )
            window_mean = windows.mean(axis=-1, keepdims=True)
            mad = np.abs(windows - window_mean).mean(axis=-1)
            full_valid = ~np.isnan(windows).any(axis=-1)
            result[window - 1 + s0 : window - 1 + s1, :] = np.where(full_valid, mad, np.nan)

    return wrap_like(result[:, 0] if is_series else result, series)


def cci(high: Panel, low: Panel, close: Panel, *, window: int = 14) -> Panel:
    """Commodity Channel Index."""
    require_aligned(high, low, close, names=("high", "low", "close"))
    tp = (high + low + close) / 3
    ma_tp = tp.rolling(window=window).mean()
    md = _rolling_mean_abs_deviation(tp, window=window)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (tp - ma_tp) / (0.015 * md.replace(0, np.nan))
