"""Time-series-axis WorldQuant-style transforms, Panel (decision D1)
column-independent unless noted otherwise.

Ported from analysis_v2/factors/expression/phase2_ops.py -- see
docs/migration/inventory.md B8. These operate along the *time* axis of one
series/panel column (unlike quant_core.factors.cross_section, which
operates along the *symbol* axis of a wide panel on one date). Two
functions here have a cross-sectional cousin elsewhere with a different
axis and a different algorithm, not a duplicate:

  - pasteurize (quantile-clip a whole time series, per column for a panel)
    vs. quant_core.factors.cross_section.winsorize(method="quantile")
    (quantile-clip one date's cross-section). Same idea, different axis.
  - bucket (rank-based static bucketing of one series, per column for a
    panel) vs. quant_core.factors.cross_section.quantile_bucket (per-date
    cross-sectional qcut). Different formula, not just a different axis --
    see bucket's docstring.

``ts_regression`` (and its ``_fit_ols_1d`` helper) is the one function in
this module that stays Series-only: it does a per-window pairwise-NaN-
masked OLS with four selectable return types, a genuinely different and
larger vectorization problem than the rest of this module, and nothing in
this repo's consumers currently calls it on a panel.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._panel import full_like, row_positions_like, wrap_like
from quant_core._typing import Panel
from quant_core._validate import require_series, require_series_or_dataframe


def ts_skewness(series: Panel, *, window: int) -> Panel:
    """Rolling skewness. min_periods defaults to max(2, window // 2)
    (matches the source, looser than a strict full-window requirement)."""
    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=max(2, window // 2)).skew()


def ts_kurtosis(series: Panel, *, window: int) -> Panel:
    """Rolling excess kurtosis. min_periods defaults to
    max(4, window // 2) (matches the source)."""
    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=max(4, window // 2)).kurt()


def ts_ir(series: Panel, *, window: int) -> Panel:
    """Rolling mean / rolling std -- an "information ratio" of the series
    against itself over the window. The +1e-10 denominator floor (rather
    than NaN-on-zero-variance) is the source's own choice, kept as-is."""
    require_series_or_dataframe(series, "series")
    m = series.rolling(window).mean()
    s = series.rolling(window).std()
    return m / (s + 1e-10)


def ts_backfill(series: Panel, *, window: int) -> Panel:
    """At each point, the most recent valid (non-NaN) observation within
    the trailing window -- a bounded-lookback forward-fill.

    ``series.ffill(limit=window - 1)`` instead of a per-window Python
    callback: carrying the last valid observation forward for at most
    ``window - 1`` bars is exactly "most recent valid value within the
    trailing window of size ``window``" (the value ``window - 1`` bars
    back is the oldest one still inside that window), and ``ffill`` is a
    single vectorized, column-independent pandas call.
    """
    require_series_or_dataframe(series, "series")
    return series.ffill(limit=window - 1)


def _fit_ols_1d(y: np.ndarray, x: np.ndarray, rettype: int) -> float:
    mask = np.isfinite(y) & np.isfinite(x)
    if mask.sum() < 2:
        return np.nan
    xv, yv = x[mask], y[mask]
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return np.nan
    try:
        slope, intercept = np.polyfit(xv, yv, 1)
    except np.linalg.LinAlgError:
        return np.nan
    y_hat = slope * xv + intercept
    resid = yv - y_hat
    if rettype == 0:
        return float(resid[-1])
    if rettype == 1:
        return float(slope)
    if rettype == 2:
        return float(intercept)
    if rettype == 3:
        ss_res = float(np.sum(resid**2))
        ss_tot = float(np.sum((yv - yv.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
    raise ValueError(f"ts_regression: unknown rettype {rettype}, expected 0/1/2/3")


def ts_regression(
    y: pd.Series, x: pd.Series, *, window: int, lag: int = 0, rettype: int
) -> pd.Series:
    """Rolling univariate OLS of ``y`` on ``x``.

    Parameters
    ----------
    lag : int
        Shift ``x`` back by this many periods before fitting (0 = no lag).
    rettype : int
        No default. 0 = last-point residual, 1 = slope, 2 = intercept,
        3 = R-squared.
    """
    require_series(y, "y")
    require_series(x, "x")
    if lag:
        x = x.shift(lag)
    y_vals = y.to_numpy(dtype=float)
    x_vals = x.to_numpy(dtype=float)
    out = np.full(len(y_vals), np.nan)
    for i in range(len(y_vals)):
        start = max(0, i - window + 1)
        yi = y_vals[start : i + 1]
        xi = x_vals[start : i + 1]
        if len(yi) < 2 or np.all(np.isnan(xi)):
            continue
        out[i] = _fit_ols_1d(yi, xi, rettype)
    return pd.Series(out, index=y.index)


def normalize(series: Panel) -> Panel:
    """L1-normalize: x / sum(|x|) over the whole series (per column, for a
    panel)."""
    require_series_or_dataframe(series, "series")
    denom = series.abs().sum()
    return series / (denom + 1e-10)


def pasteurize(series: Panel, *, lower_q: float = 0.01, upper_q: float = 0.99) -> Panel:
    """Clip a time series at its own quantile(lower_q)/quantile(upper_q)
    (a single pair of thresholds computed once over the whole series --
    per column, for a panel -- not a rolling window). See module
    docstring for how this differs from the cross-sectional
    ``winsorize``."""
    require_series_or_dataframe(series, "series")
    lo = series.quantile(lower_q)
    hi = series.quantile(upper_q)
    # DataFrame.clip requires an explicit axis to align Series-valued
    # bounds against columns; Series.clip has no axis=1 (only axis=0/None).
    axis = 1 if isinstance(series, pd.DataFrame) else None
    return series.clip(lower=lo, upper=hi, axis=axis)


def bucket(series: Panel, *, n_buckets: int = 5) -> Panel:
    """Static rank-based bucket assignment, 0..n_buckets-1.

    Unlike ``quantile_bucket`` (cross-sectional, per-date, exact
    equal-frequency via qcut), this ranks the *entire* series once, per
    column for a panel (ties broken by original order, ``method="first"``)
    and divides the rank space into ``n_buckets`` equal-width bins:
    ``floor(rank * n_buckets / (len + 1))``, clipped to
    ``[0, n_buckets - 1]``. This does not guarantee equal-frequency
    buckets when there are ties or where n is not a multiple of
    n_buckets, and treats each column as one flat sample, not one
    cross-section per date -- keep the two apart, they answer different
    questions.
    """
    require_series_or_dataframe(series, "series")
    ranked = series.rank(method="first")
    return (ranked * n_buckets / (len(series) + 1)).astype(int).clip(0, n_buckets - 1)


def days_from_last_change(series: Panel) -> Panel:
    """Number of periods since ``series`` last changed value (0 on the
    period it changes, including the first observation).

    Vectorized via a reset-index-then-forward-fill instead of a Python
    loop: ``changed`` marks every "reset" row (a value change, or row 0 --
    which is always considered changed since comparing against the
    shifted-in leading NaN is never equal); take each row's own position
    at a reset and carry it forward, then the answer is simply the
    current row's position minus its most recent carried-forward reset
    position. ``ffill`` is per-column, so this is column-independent for
    a panel without any extra work.
    """
    require_series_or_dataframe(series, "series")
    changed = series != series.shift(1)
    position = row_positions_like(series).astype(float)
    reset_position = position.where(changed)
    reset_position.iloc[0] = 0.0
    reset_position = reset_position.ffill()
    return position - reset_position


def last_diff_value(series: Panel, *, window: int) -> Panel:
    """The most recent historical value (within the trailing window) that
    differs from the current value. NaN if none is found.

    Vectorized via ``sliding_window_view`` instead of a per-window Python
    callback (same technique as ``quant_core.indicators.ts_ops.ts_rank``):
    the trailing ``window - 1`` history is padded with leading NaN so
    every row gets a full-length window regardless of how much real
    history it has -- reproducing the loose (``min_periods=1``) warm-up
    the Python callback had, since ``np.isfinite(nan)`` is already False.
    """
    require_series_or_dataframe(series, "series")
    if window < 2:
        return full_like(series, np.nan)

    values = series.to_numpy(dtype=float)
    is_series = values.ndim == 1
    grid = values[:, None] if is_series else values
    n_rows, n_cols = grid.shape

    padded = np.concatenate([np.full((window - 1, n_cols), np.nan), grid], axis=0)
    result = np.full((n_rows, n_cols), np.nan, dtype=float)
    step = max(1, int(32_000_000 // max(1, n_cols * window * 8)))
    for s0 in range(0, n_rows, step):
        s1 = min(n_rows, s0 + step)
        windows = np.lib.stride_tricks.sliding_window_view(
            padded[s0 : s1 + window - 1], window, axis=0
        )
        current = windows[..., -1]
        history = windows[..., :-1]
        candidate = np.isfinite(history) & (history != current[..., None])
        candidate_recent_first = candidate[..., ::-1]
        history_recent_first = history[..., ::-1]
        first_match = candidate_recent_first.argmax(axis=-1)
        picked = np.take_along_axis(history_recent_first, first_match[..., None], axis=-1)[..., 0]
        result[s0:s1] = np.where(candidate.any(axis=-1), picked, np.nan)

    return wrap_like(result[:, 0] if is_series else result, series)


def humpdecay(series: Panel, *, hump: float = 0.01) -> Panel:
    """Cap the period-over-period change to +/-``hump``, then reintegrate.

    A simple turnover-limiting smoother: instead of using ``series``
    directly, use the version whose day-over-day *change* has been
    clipped. Starts from ``series.iloc[0]`` exactly (per column, for a
    panel).
    """
    require_series_or_dataframe(series, "series")
    diff = series.diff().fillna(0.0).clip(-hump, hump)
    return diff.cumsum() + series.iloc[0]


def decay_linear(series: Panel, *, window: int) -> Panel:
    """Linearly weighted trailing average: weights ``[1, 2, ..., n]``
    within each window (most recent bar weighted highest) -- the
    WorldQuant "decay_linear" operator. Loose warm-up (``min_periods=1``).
    Equivalent in shape to :func:`quant_core.indicators.moving.wma`, kept
    as a separate name to match the source DSL operator it is ported
    from.
    """
    require_series_or_dataframe(series, "series")
    if window < 1:
        raise ValueError(f"decay_linear: window must be >= 1, got {window}")

    def _decay(x: np.ndarray) -> float:
        w = np.arange(1, len(x) + 1, dtype=float)
        return float(np.dot(x, w) / w.sum())

    return series.rolling(window, min_periods=1).apply(_decay, raw=True)


def ts_product(series: Panel, *, window: int) -> Panel:
    """Rolling product. Loose warm-up (``min_periods=1``)."""
    require_series_or_dataframe(series, "series")
    if window < 1:
        raise ValueError(f"ts_product: window must be >= 1, got {window}")
    return series.rolling(window, min_periods=1).apply(np.prod, raw=True)


def ts_av_diff(series: Panel, *, window: int) -> Panel:
    """Deviation from the rolling mean: ``series - ts_mean(series, window)``.
    Loose warm-up (``min_periods=1``)."""
    require_series_or_dataframe(series, "series")
    return series - series.rolling(window, min_periods=1).mean()


def quantile(series: Panel, *, q: float, window: int | None = None) -> Panel:
    """A quantile threshold: rolling if ``window`` is given, or a single
    whole-series (per-column, for a panel) threshold broadcast across
    every row if ``window`` is None (the default).

    Parameters
    ----------
    series : pd.Series | pd.DataFrame
    q : float
        Quantile in [0, 1].
    window : int | None
        None (default): one threshold per column, computed over the whole
        series and repeated at every row -- not a rolling computation.
        int: a rolling ``window``-bar quantile instead (``min_periods=1``).

    Returns
    -------
    pd.Series | pd.DataFrame
        Same shape as ``series``.
    """
    require_series_or_dataframe(series, "series")
    if window is None:
        threshold = series.quantile(q)
        if isinstance(series, pd.DataFrame):
            broadcast = np.broadcast_to(threshold.to_numpy(), series.shape).copy()
            return pd.DataFrame(broadcast, index=series.index, columns=series.columns)
        return pd.Series(threshold, index=series.index)
    if window < 1:
        raise ValueError(f"quantile: window must be >= 1, got {window}")
    return series.rolling(window, min_periods=1).quantile(q)
