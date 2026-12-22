"""Data validation primitives: OHLC consistency, key null/duplicate
detection, null-ratio coverage, out-of-range dates, unit-magnitude
sanity, and cross-source field discrepancy.

Ports the pure per-check logic of
analysis_v2/core/store/quality_gate.py's ``_check_ohlc``, ``_check_pk``,
``_check_null_ratio``, ``_check_date_range``, ``_check_unit_sanity`` and
analysis_v2/data_quality/comparator.py's ``compare_field``/
``FieldRule.within`` -- a Peel extraction: every source check is a small
pure boolean-mask or scalar computation wrapped in a much larger function
that also decides which table/schema-specific columns to look at, what
severity level to assign, and how to format a human-readable message.
None of that wrapping is ported, per this batch's field-semantics rule
(the same one B9 and B14 apply): every function here takes the series to
check directly, never a DataFrame plus a hardcoded or guessed column
name. See docs/migration/inventory.md section 3, B10 and
docs/domains/01-timeseries.md's ``validate_ohlc`` placeholder, which this
batch fills in.

``validate_ohlc`` is this module's namesake and the one explicitly named
in docs/domains/01-timeseries.md prior to this batch (with no
implementation). ``unit_sanity_mask``'s ``floor`` and
``date_range_mask``'s bounds never have defaults: the source hardcoded
per-column magnitude floors (amount < 1, volume < 100, market_cap < 1e4)
and date bounds (1990-01-01, tomorrow) that are data-source-specific
conventions, not universal constants.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_series


def validate_ohlc(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series) -> dict:
    """Check OHLC consistency and price positivity, row by row.

    Returns a dict with boolean masks (aligned to the input series'
    index) and their counts:

    - ``inconsistent_mask``/``n_inconsistent``: rows violating
      ``high >= open, close >= low`` (i.e. ``high < low``, ``high < close``,
      ``high < open``, ``close < low``, or ``open < low``).
    - ``nonpositive_mask``/``n_nonpositive``: rows where ``open <= 0`` or
      ``close <= 0``.
    - ``all_nan_mask``/``n_all_nan``: rows where all four OHLC fields are NaN.

    Matches quality_gate.py::_check_ohlc's two checks exactly (its
    ``high``/``low``/``open``/``close`` columns are simply this
    function's four required parameters, rather than hardcoded DataFrame
    column lookups).
    """
    require_series(open_, "open_")
    require_series(high, "high")
    require_series(low, "low")
    require_series(close, "close")

    o = pd.to_numeric(open_, errors="coerce")
    h = pd.to_numeric(high, errors="coerce")
    lo = pd.to_numeric(low, errors="coerce")
    c = pd.to_numeric(close, errors="coerce")

    inconsistent_mask = (h < lo) | (h < c) | (h < o) | (c < lo) | (o < lo)
    nonpositive_mask = (c <= 0) | (o <= 0)
    all_nan_mask = o.isna() & h.isna() & lo.isna() & c.isna()

    return {
        "inconsistent_mask": inconsistent_mask,
        "n_inconsistent": int(inconsistent_mask.sum()),
        "nonpositive_mask": nonpositive_mask,
        "n_nonpositive": int(nonpositive_mask.sum()),
        "all_nan_mask": all_nan_mask,
        "n_all_nan": int(all_nan_mask.sum()),
    }


def null_key_mask(frame: pd.DataFrame, key_columns: list[str]) -> pd.Series:
    """Boolean mask of rows where any of ``key_columns`` is null.

    Only columns actually present in ``frame`` are checked (matching the
    source's tolerant behavior for a partially-present key). Returns an
    all-``False`` mask if none of ``key_columns`` is present. Matches the
    null-check half of quality_gate.py::_check_pk exactly.
    """
    present = [c for c in key_columns if c in frame.columns]
    if not present:
        return pd.Series(False, index=frame.index)
    return frame[present].isna().any(axis=1)


def duplicate_key_mask(frame: pd.DataFrame, key_columns: list[str]) -> pd.Series:
    """Boolean mask of rows whose ``key_columns`` value duplicates an
    earlier row's (``keep="first"`` semantics), among rows that pass
    :func:`null_key_mask` (a null key can never be a "duplicate" of
    another null key -- source treats those as a separate, CRITICAL
    concern).

    Rows with any null key are always ``False`` here. Returns an
    all-``False`` mask if none of ``key_columns`` is present. Matches the
    duplicate-check half of quality_gate.py::_check_pk exactly
    (``valid.duplicated().sum()``): this mask's ``.sum()`` reproduces
    that count.
    """
    present = [c for c in key_columns if c in frame.columns]
    if not present:
        return pd.Series(False, index=frame.index)
    is_null = null_key_mask(frame, key_columns)
    result = pd.Series(False, index=frame.index)
    valid_idx = frame.index[~is_null]
    result.loc[valid_idx] = frame.loc[valid_idx, present].duplicated()
    return result


def null_ratio(series: pd.Series) -> float:
    """Fraction of ``series`` that is null (``NaN``/``None``/``NaT``),
    in ``[0.0, 1.0]``. ``0.0`` for an empty series (matches the source's
    only real caller path -- ``check_quality`` never runs
    ``_check_null_ratio`` on an empty ``df``, so the source itself
    divides by a always-positive ``n``; this port makes the empty case
    explicit rather than dividing by zero).
    """
    require_series(series, "series")
    if len(series) == 0:
        return 0.0
    return float(series.isna().sum() / len(series))


def date_range_mask(
    dates: pd.Series, *, min_date: pd.Timestamp, max_date: pd.Timestamp
) -> pd.Series:
    """Boolean mask of rows where ``dates`` falls outside
    ``[min_date, max_date]`` (inclusive bounds; a value strictly before
    ``min_date`` or strictly after ``max_date`` is flagged). Unparseable
    values (coerced to ``NaT``) are never flagged -- "cannot tell" is not
    "out of range".

    ``min_date``/``max_date`` never have defaults: the source hardcoded
    ``1990-01-01`` and "tomorrow" (a moving target computed from wall-
    clock time, which this port intentionally does not reproduce -- a
    pure function must not read the current date; see
    docs/domains/01-timeseries.md's "无状态要求"). Callers wanting the
    source's "not in the future" check should pass
    ``max_date=pd.Timestamp.now().normalize() + pd.Timedelta(days=1)``
    themselves. Matches quality_gate.py::_check_date_range's per-row
    logic exactly (union of its two separate future/ancient checks).
    """
    require_series(dates, "dates")
    parsed = pd.to_datetime(dates, errors="coerce", format="mixed")
    return (parsed < min_date) | (parsed > max_date)


def unit_sanity_mask(values: pd.Series, *, floor: float) -> pd.Series:
    """Boolean mask of rows where ``values`` is positive but below
    ``floor`` -- a candidate sign of a unit-conversion mistake (e.g. yuan
    vs. fen, lots vs. shares, 10-thousands vs. units).

    Values that are zero or negative are never flagged here (those are a
    separate concern -- see :func:`validate_ohlc`'s ``nonpositive_mask``
    for prices, or a direct ``< 0`` check for volumes). ``floor`` never
    has a default: the source hardcoded a different floor per column
    (``amount``: 1.0, ``volume``: 100.0, ``market_cap``: 1e4) with no
    shared formula between them -- purely a per-field data-source
    convention. The source's "only report if > 5% of rows affected"
    threshold is a reporting-policy decision, not a per-row detection
    rule, and is left to the caller (compare this mask's mean against
    whatever fraction the caller considers actionable). Matches the
    per-row predicate of quality_gate.py::_check_unit_sanity exactly.
    """
    require_series(values, "values")
    vals = pd.to_numeric(values, errors="coerce")
    return (vals > 0) & (vals < floor)


def field_discrepancy(
    a: float, b: float, *, abs_tol: float, rel_tol: float
) -> tuple[float, float, bool]:
    """Compare two same-field values from different sources for
    cross-source data-quality auditing.

    Returns ``(abs_diff, rel_diff, within_tolerance)``:

    - Both NaN: ``(0.0, 0.0, True)`` -- agreeing on "missing" is not a
      discrepancy.
    - Exactly one NaN: ``(abs(a - b), 1.0, False)`` -- note ``abs(a - b)``
      with one operand NaN is itself NaN; this is the source's own
      behavior (data_quality/comparator.py::compare_field), preserved
      rather than fixed, since a NaN ``abs_diff`` alongside
      ``within_tolerance=False`` still correctly signals "these
      disagree," which is what every real caller in the source actually
      uses this return value for.
    - Both finite: ``abs_diff = |a - b|``, ``rel_diff = abs_diff /
      max(|a|, |b|, 1e-12)``, and ``within_tolerance`` is ``True`` iff
      ``abs_diff <= abs_tol`` or ``rel_diff <= rel_tol`` (matching
      ``FieldRule.within``'s combined absolute-or-relative tolerance
      exactly -- passing either bound is sufficient).
    """
    if np.isnan(a) and np.isnan(b):
        return 0.0, 0.0, True
    if np.isnan(a) or np.isnan(b):
        return abs(a - b), 1.0, False
    abs_diff = abs(a - b)
    max_abs = max(abs(a), abs(b), 1e-12)
    rel_diff = abs_diff / max_abs
    within = abs_diff <= abs_tol or rel_diff <= rel_tol
    return abs_diff, rel_diff, within
