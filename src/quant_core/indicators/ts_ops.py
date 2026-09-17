"""Time-series (single-symbol) rolling operators, WorldQuant/Tonghuashun
style. Ported from analysis_v2/factors/expression/functions.py's
element-level ts_* family and REF/DIFF/SLOPE/COUNT/EVERY/EXIST/BARSLAST/
BARSLASTCOUNT/CROSS -- see docs/migration/inventory.md B7.

Warm-up convention note (matches the source's own documented decision,
analysis_v2/factors/expression/functions.py's module docstring): the
source has two incompatible rolling warm-up conventions living side by
side -- SMA/HHV/LLV/SUM/COUNT use min_periods=1 (partial windows produce
a value), while ts_mean/ts_sum/ts_std/ts_max/ts_min/SLOPE use pandas'
default min_periods=window (strict). The source's own docstring explains
why this was NOT unified during a routine change: doing so silently
changes historical output for every downstream factor panel. This port
follows the same discipline -- every rolling function below takes an
explicit ``min_periods`` with a default matching its specific source
function, not a blanket choice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._panel import full_like, row_positions_like, wrap_like
from quant_core._typing import Panel
from quant_core._validate import require_aligned, require_series_or_dataframe


def ref(series: Panel, *, periods: int) -> Panel:
    """Lag: value from ``periods`` bars ago. Alias of ``series.shift(periods)``.

    ``periods`` must be >= 0 (REF looks backward only; use a plain
    negative ``.shift()`` if you deliberately want to look ahead, and
    think hard about whether you should).
    """
    if periods < 0:
        raise ValueError(f"ref: periods must be >= 0, got {periods}")
    return series.shift(periods)


def ts_diff(series: Panel, *, periods: int = 1) -> Panel:
    """Difference from ``periods`` bars ago: ``series - series.shift(periods)``."""
    require_series_or_dataframe(series, "series")
    if periods < 0:
        raise ValueError(f"ts_diff: periods must be >= 0, got {periods}")
    return series.diff(periods)


def ts_sum(series: Panel, *, window: int, min_periods: int | None = None) -> Panel:
    """Rolling sum. ``min_periods`` defaults to ``window`` (strict, matches
    ts_sum in the source -- see module warm-up note)."""
    return series.rolling(window=window, min_periods=min_periods).sum()


def ts_std(series: Panel, *, window: int, ddof: int = 1, min_periods: int | None = None) -> Panel:
    """Rolling standard deviation. ``min_periods`` defaults to ``window``
    (strict, matches the source)."""
    return series.rolling(window=window, min_periods=min_periods).std(ddof=ddof)


def ts_mean(series: Panel, *, window: int, min_periods: int | None = None) -> Panel:
    """Rolling mean with an explicit ``min_periods``, completing the
    ``ts_sum``/``ts_std`` family above (see module warm-up note) for
    callers that need a *loose* rolling mean -- unlike :func:`quant_core.
    indicators.moving.ma`, which is always strict (``min_periods=window``,
    no override), this is for source call sites that pass their own
    ``min_periods`` (for example a fixed floor like ``min(20, window)``, or
    a fraction of the window) to a plain ``.rolling(window, min_periods=
    ...).mean()``. ``min_periods`` defaults to ``window`` (strict) to match
    ``ts_sum``/``ts_std``'s own default when the caller passes none."""
    return series.rolling(window=window, min_periods=min_periods).mean()


def ts_autocorr(series: Panel, *, window: int, lag: int = 1) -> Panel:
    """Rolling lag-``k`` autocorrelation: ``pandas.Series.autocorr(lag)``
    applied independently to each trailing window of length ``window``.

    This is deliberately *not* the same as a rolling correlation between
    ``series`` and :func:`ref` (``series.shift(lag)``) over the same
    window -- ``Series.autocorr`` correlates the *first* ``window - lag``
    and *last* ``window - lag`` values of the window with each other
    (i.e. it never looks outside the window itself), while a rolling
    correlation against a globally-shifted series would pull in
    ``lag`` extra historical values from before the window starts. Ported
    for ``analysis_v2/factors/gs_quant_factors.py``'s
    ``gs_autocorrelation_wrapper``, which computes exactly the window-local
    form via ``returns.rolling(window).apply(lambda x: pd.Series(x).
    autocorr(lag=lags), raw=False)``.

    Parameters
    ----------
    series : pd.Series | pd.DataFrame
    window : int
        Rolling window size, >= 1.
    lag : int
        Autocorrelation lag, >= 1 (the default lag=1 matches ``pandas``'
        own ``Series.autocorr`` default).
    """
    require_series_or_dataframe(series, "series")
    if window < 1:
        raise ValueError(f"ts_autocorr: window must be >= 1, got {window}")
    if lag < 1:
        raise ValueError(f"ts_autocorr: lag must be >= 1, got {lag}")

    def _autocorr(x: np.ndarray) -> float:
        return pd.Series(x).autocorr(lag=lag)

    return series.rolling(window=window).apply(_autocorr, raw=False)


def ts_slope(series: Panel, *, window: int) -> Panel:
    """Rolling OLS slope of ``series`` against a 0..window-1 time index.

    Strict warm-up (pandas default min_periods=window) -- matches the
    source's SLOPE, the one function in this family the source itself
    already used strict warm-up for.
    """
    require_series_or_dataframe(series, "series")

    def _slope(x: np.ndarray) -> float:
        if len(x) < 2 or np.isnan(x).any():
            return np.nan
        return float(np.polyfit(np.arange(len(x)), x, deg=1)[0])

    return series.rolling(window=window).apply(_slope, raw=True)


def ts_rank(series: Panel, *, window: int) -> Panel:
    """Rolling percentile rank of the latest value within its trailing
    window, in [0, 1]. Ties are split (averaged between the count of
    strictly-lower and less-than-or-equal values), matching the source.

    NaN whenever the latest value itself is NaN, or fewer than 2 valid
    observations are in the window.
    """
    require_series_or_dataframe(series, "series")

    def _rank(x: np.ndarray) -> float:
        if len(x) < 2 or np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) < 2:
            return np.nan
        last = x[-1]
        rank_low = np.count_nonzero(valid < last) + 1
        rank_high = np.count_nonzero(valid <= last)
        return float((rank_low + rank_high) / 2.0 / len(x))

    return series.rolling(window=window).apply(_rank, raw=True)


def ts_count(condition: Panel, *, window: int, min_periods: int = 1) -> Panel:
    """Rolling count of True values in a boolean series.

    ``min_periods`` defaults to 1 (matches the source's COUNT, which
    intentionally uses a loose warm-up unlike ts_sum/ts_std above -- see
    module warm-up note)."""
    return condition.rolling(window=window, min_periods=min_periods).sum()


def ts_all(condition: Panel, *, window: int, min_periods: int = 1) -> Panel:
    """Rolling "were all valid observations True" over a boolean series.
    NaN observations are excluded, not treated as False. All-NaN windows
    are NaN."""
    require_series_or_dataframe(condition, "condition")

    def _all(x: np.ndarray) -> float:
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return float(np.all(valid))

    return condition.rolling(window=window, min_periods=min_periods).apply(_all, raw=True)


def ts_any(condition: Panel, *, window: int, min_periods: int = 1) -> Panel:
    """Rolling "was any valid observation True" over a boolean series.
    NaN observations are excluded, not treated as False. All-NaN windows
    are NaN."""
    require_series_or_dataframe(condition, "condition")

    def _any(x: np.ndarray) -> float:
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return float(np.any(valid))

    return condition.rolling(window=window, min_periods=min_periods).apply(_any, raw=True)


def bars_since(condition: Panel) -> Panel:
    """Number of bars since ``condition`` was last True (0 if True right
    now). NaN in ``condition`` is treated as False (not "unknown" --
    the source's fillna(False) semantics, chosen because float NaN is
    truthy under naive numpy comparison and would otherwise be
    misinterpreted as a true event).

    Bars before the first True ever observed get
    ``len(condition)`` (i.e. "further back than the whole series"), not
    NaN -- matches the source exactly so downstream comparisons against
    a fixed threshold behave the same way.
    """
    require_series_or_dataframe(condition, "condition")
    # .where(), not .fillna(): an object-dtype boolean-with-NaN column
    # downcast through .fillna(False).astype(bool) triggers pandas'
    # "Downcasting object dtype arrays on .fillna" FutureWarning (fillna
    # itself performs the deprecated implicit downcast); .where() reaches
    # the identical values through a code path that was never affected.
    cond_bool = condition.where(condition.notna(), False).astype(bool)
    idx = row_positions_like(condition).astype(float)
    true_idx = idx.where(cond_bool, other=np.nan)
    last_true = true_idx.ffill()
    return (idx - last_true).where(last_true.notna(), other=float(len(condition)))


def bars_since_count(condition: Panel) -> Panel:
    """Length of the current consecutive run of True values in
    ``condition`` (0 if the current bar is False or NaN; NaN resets the
    run rather than continuing it)."""
    require_series_or_dataframe(condition, "condition")
    # Standard "reset-then-cumsum" run-length trick: cumsum counts Trues
    # seen so far; at each False bar the cumsum-at-that-bar is forward
    # filled as the running "baseline" to subtract back off, so the
    # difference is exactly the length of the run since the last False.
    truth = condition.where(condition.notna(), False).astype(bool)
    cumsum = truth.cumsum()
    baseline = cumsum.where(~truth, other=np.nan).ffill().fillna(0)
    return cumsum - baseline


def dma(series: Panel, *, alpha: float | Panel) -> Panel:
    """Dynamic Moving Average: an EMA whose smoothing factor can vary bar
    by bar. ``result[0] = series[0]``; thereafter
    ``result[i] = alpha[i] * series[i] + (1 - alpha[i]) * result[i - 1]``.

    Parameters
    ----------
    series : pd.Series | pd.DataFrame
    alpha : float | pd.Series | pd.DataFrame
        A constant in ``(0, 1]`` (delegates to ``series.ewm(alpha=alpha,
        adjust=False).mean()``, matching the source's fast path exactly),
        or a Panel the same shape as ``series`` giving a per-bar smoothing
        factor. NaN entries in a Panel ``alpha`` are treated as 1.0 (full
        weight on the current bar), matching the source. Unlike the
        source, a Panel ``alpha`` must match ``series``'s shape exactly
        (checked via :func:`quant_core._validate.require_aligned`) -- the
        source indexed a same-length-assumed array with no shape check at
        all, which silently misaligns or index-errors on a mismatch
        instead of raising a clear error.

    Returns
    -------
    pd.Series | pd.DataFrame
        Same shape as ``series``. Empty input returns empty output.
    """
    require_series_or_dataframe(series, "series")
    if isinstance(alpha, (int, float)):
        if not (0 < alpha <= 1):
            raise ValueError(f"dma: alpha must be in (0, 1], got {alpha}")
        return series.ewm(alpha=alpha, adjust=False).mean()

    require_aligned(series, alpha, names=("series", "alpha"))
    if len(series) == 0:
        return full_like(series, np.nan)

    is_frame = isinstance(series, pd.DataFrame)
    c = series.to_numpy(dtype=float)
    a = alpha.to_numpy(dtype=float)
    a = np.where(np.isnan(a), 1.0, a)
    if not is_frame:
        c = c[:, None]
        a = a[:, None]

    result = np.zeros_like(c)
    result[0] = c[0]
    for i in range(1, c.shape[0]):
        result[i] = a[i] * c[i] + (1 - a[i]) * result[i - 1]

    value = result if is_frame else result[:, 0]
    return wrap_like(value, series)


def ts_zscore(series: Panel, *, window: int) -> Panel:
    """Rolling z-score: ``(series - rolling_mean) / (rolling_std + 1e-10)``.

    Loose warm-up (``min_periods=1``, matching the source -- see module
    warm-up note). The ``+1e-10`` denominator floor (rather than NaN-on-
    zero-variance) is the source's own choice, kept as-is (same pattern as
    :func:`quant_core.factors.transforms.ts_ir`).
    """
    require_series_or_dataframe(series, "series")
    m = series.rolling(window, min_periods=1).mean()
    s = series.rolling(window, min_periods=1).std()
    return (series - m) / (s + 1e-10)


def ts_argmax(series: Panel, *, window: int) -> Panel:
    """Position of the trailing window's maximum, counting from the start
    of the window (0 = oldest bar in the window, ``window - 1`` = the
    current bar) -- not "bars since the max", the more common WorldQuant
    ``ts_argmax`` convention. Matches the source exactly; loose warm-up
    (``min_periods=1``).
    """
    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=1).apply(lambda x: float(np.argmax(x)), raw=True)


def ts_argmin(series: Panel, *, window: int) -> Panel:
    """Position of the trailing window's minimum, counting from the start
    of the window. See :func:`ts_argmax` for the indexing convention."""
    require_series_or_dataframe(series, "series")
    return series.rolling(window, min_periods=1).apply(lambda x: float(np.argmin(x)), raw=True)


def ts_corr(x: Panel, y: Panel, *, window: int, min_periods: int | None = None) -> Panel:
    """Rolling Pearson correlation between two series (or, for a panel,
    between same-named columns of two panels -- pandas' own
    ``DataFrame.rolling().corr(other)`` is already column-independent).

    ``min_periods`` defaults to ``1`` (this function's original hardcoded
    loose warm-up, kept as the default for backward compatibility with
    existing call sites); pass an explicit value for a source formula that
    pins a stricter warm-up floor (for example a ``.rolling(20,
    min_periods=8).corr(...)`` source call)."""
    require_aligned(x, y, names=("x", "y"))
    return x.rolling(window, min_periods=1 if min_periods is None else min_periods).corr(y)


def ts_cov(x: Panel, y: Panel, *, window: int) -> Panel:
    """Rolling covariance between two series (or same-named panel
    columns). Loose warm-up (``min_periods=1``)."""
    require_aligned(x, y, names=("x", "y"))
    return x.rolling(window, min_periods=1).cov(y)


def cross(x: Panel, y: Panel) -> Panel:
    """True where ``x`` crosses above ``y`` on this bar (was <= on the
    previous bar, is > now). False (not NaN) wherever either series'
    previous value is NaN, since "crossed" cannot be true without a
    defined prior state.
    """
    require_aligned(x, y, names=("x", "y"))
    x_prev = x.shift(1)
    y_prev = y.shift(1)
    return ((x > y) & (x_prev <= y_prev)).where(x_prev.notna() & y_prev.notna(), other=False)
