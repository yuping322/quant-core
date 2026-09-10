"""Internal input-validation helpers shared across domain modules.

Not part of the public API. Domain modules call these to fail fast and
consistently rather than each hand-rolling shape/NaN checks.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from quant_core._typing import Panel
from quant_core.exceptions import InsufficientData


def require_series(x: object, name: str = "x") -> None:
    if not isinstance(x, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(x).__name__}")


def require_dataframe(x: object, name: str = "x") -> None:
    if not isinstance(x, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, got {type(x).__name__}")


def require_series_or_dataframe(x: object, name: str = "x") -> None:
    """Like :func:`require_series`, but also accepts a wide (date x symbol)
    panel. Used by ``quant_core.indicators`` functions that are
    axis-polymorphic (``quant_core._typing.Panel``)."""
    if not isinstance(x, (pd.Series, pd.DataFrame)):
        raise TypeError(f"{name} must be a pandas Series or DataFrame, got {type(x).__name__}")


def require_aligned(*panels: Panel, names: Sequence[str] = ()) -> None:
    """Every argument must be the same shape-kind -- either all
    ``pd.Series`` sharing the same index, or all ``pd.DataFrame`` sharing
    the same index and columns -- so they can be combined elementwise
    (added, compared, multiplied against each other).

    Used by multi-argument axis-polymorphic functions (e.g.
    ``mfi(high, low, close, volume)``) before they do exactly that. Fewer
    than two arguments is trivially fine and returns immediately.
    """
    if len(panels) < 2:
        return
    from quant_core.exceptions import AlignmentError

    labels = list(names) if names else [f"arg{i}" for i in range(len(panels))]
    first = panels[0]
    first_is_frame = isinstance(first, pd.DataFrame)
    for label, p in zip(labels[1:], panels[1:]):
        if isinstance(p, pd.DataFrame) != first_is_frame:
            raise AlignmentError(
                f"{labels[0]} is a {type(first).__name__} but {label} is a "
                f"{type(p).__name__}; all inputs must be the same shape "
                "(all Series, or all DataFrame)"
            )
        if not first.index.equals(p.index):
            raise AlignmentError(f"{label} is not aligned to {labels[0]} (index differs)")
        if (
            isinstance(first, pd.DataFrame)
            and isinstance(p, pd.DataFrame)
            and not first.columns.equals(p.columns)
        ):
            raise AlignmentError(f"{label} is not aligned to {labels[0]} (columns differ)")


def require_same_index(a: pd.Series, b: pd.Series, *, a_name: str = "a", b_name: str = "b") -> None:
    if not a.index.equals(b.index):
        from quant_core.exceptions import AlignmentError

        raise AlignmentError(f"{a_name} and {b_name} have different indices")


def require_min_periods(n_valid: int, min_periods: int, *, context: str = "") -> None:
    if n_valid < min_periods:
        suffix = f" ({context})" if context else ""
        raise InsufficientData(
            f"need at least {min_periods} valid observations, got {n_valid}{suffix}"
        )


def apply_nan_policy(x: pd.Series, policy: str) -> pd.Series:
    """Apply a NanPolicy ("propagate" | "omit" | "raise") to a Series."""
    if policy == "propagate":
        return x
    if policy == "omit":
        return x.dropna()
    if policy == "raise":
        if x.isna().any():
            raise ValueError("input contains NaN and nan_policy='raise'")
        return x
    raise ValueError(f"unknown nan_policy: {policy!r}")


def is_constant(x: np.ndarray | pd.Series, *, tol: float = 1e-12) -> bool:
    arr = np.asarray(x, dtype=float)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return True
    return bool(np.nanmax(valid) - np.nanmin(valid) < tol)


def require_finite(x: object, name: str = "x") -> None:
    """Reject NaN/+-inf anywhere in a scalar, array, Series, or DataFrame.

    Used at public boundaries that would otherwise let a non-finite input
    (a bad price, a NaN cost, an inf covariance entry) silently propagate
    into cash, positions, or an optimizer -- rather than each call site
    hand-rolling its own ``np.isnan``/``np.isinf`` check.
    """
    arr = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite (no NaN/inf), got {x!r}")


def require_positive(x: object, name: str = "x") -> None:
    """Reject non-positive, NaN, or inf values (scalar or array-like).

    NaN comparisons (``nan <= 0``) are always ``False`` in Python/NumPy,
    so a plain ``if x <= 0: raise`` silently admits NaN -- this checks
    finiteness first so a NaN is caught rather than passed through.
    """
    arr = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"{name} must be finite and strictly positive, got {x!r}")


def require_non_negative(x: object, name: str = "x") -> None:
    """Reject negative, NaN, or inf values (scalar or array-like)."""
    arr = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError(f"{name} must be finite and non-negative, got {x!r}")


def require_positive_integer(x: object, name: str = "x") -> None:
    """Reject anything but a strictly-positive integral value: rejects
    floats with a fractional part (``1.5``), non-positive values (``0``,
    ``-1``), and NaN/inf, but accepts an integral-valued float (``2.0``)
    since callers often compute a period count arithmetically.
    """
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be an int, got {type(x).__name__}")
    value = float(x)
    if not np.isfinite(value) or value <= 0 or value != int(value):
        raise ValueError(f"{name} must be a positive integer, got {x!r}")


def require_non_empty(x: pd.Series | pd.DataFrame, name: str = "x") -> None:
    """Reject an empty Series/DataFrame (zero rows) with a clear message,
    instead of letting it reach a lower-level operation (e.g. a resample
    or index op) that raises an unrelated, confusing error."""
    if len(x) == 0:
        raise ValueError(f"{name} must not be empty")
