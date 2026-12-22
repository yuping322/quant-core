"""Trading-session (intraday time window) membership.

``sessions`` here is a caller-supplied list of ``(start, end)`` timestamp
pairs (e.g. ``[("09:30", "11:30"), ("13:00", "15:00")]`` for an A-share
day with a lunch break, or full datetimes for a specific date) -- this
module has no built-in session table for any market or exchange (ADR-0005:
"规则参数缺失时抛出异常，而不是回退到某个市场的隐含默认值"). Both bounds
are inclusive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def in_session(timestamps, sessions: list[tuple]) -> np.ndarray | bool:
    """Whether each of ``timestamps`` falls within any interval in
    ``sessions`` (inclusive on both ends). Shape-preserving: scalar input
    returns a scalar bool.
    """
    is_scalar = np.ndim(timestamps) == 0
    ts = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(timestamps)))
    result = np.zeros(len(ts), dtype=bool)
    for start, end in sessions:
        result |= (ts >= pd.Timestamp(start)) & (ts <= pd.Timestamp(end))
    return bool(result[0]) if is_scalar else result


def session_of(timestamps, sessions: list[tuple]) -> pd.Series:
    """The index (position in ``sessions``) each of ``timestamps`` falls
    into, or ``pd.NA`` if none. When more than one session interval
    overlaps at a timestamp, the first matching interval (by position in
    ``sessions``) wins -- callers passing non-overlapping sessions (the
    normal case) never observe this rule.

    When ``timestamps`` is a :class:`pandas.Series` or
    :class:`pandas.DatetimeIndex`, the returned series uses the same index.
    """
    input_index = None
    if isinstance(timestamps, pd.Series):
        input_index = timestamps.index
        values = timestamps.to_numpy()
    elif isinstance(timestamps, pd.DatetimeIndex):
        input_index = timestamps
        values = timestamps
    else:
        values = timestamps
    ts = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(values)))
    result = pd.array([pd.NA] * len(ts), dtype="Int64")
    unresolved = np.ones(len(ts), dtype=bool)
    for i, (start, end) in enumerate(sessions):
        matches = unresolved & (ts >= pd.Timestamp(start)) & (ts <= pd.Timestamp(end))
        result[matches] = i
        unresolved &= ~matches
    out_index = input_index if input_index is not None else range(len(ts))
    return pd.Series(result, index=out_index)
