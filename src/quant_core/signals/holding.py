"""Holding-period signals: turning sparse entry/exit events into a
"currently held" state series, and suppressing signals that repeat too
close together.

Both are stateful-*looking* but computed over the full input series at
once (docs/domains/04-signals.md's "无状态要求": state is derived from the
complete sequence, never carried across separate calls).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def hold_signal(
    entries: pd.Series, exits: pd.Series | None = None, periods: int | None = None
) -> pd.Series:
    """Boolean "currently held" state from sparse ``entries``/``exits``
    events: ``True`` from the bar an entry fires until the position is
    closed.

    A position closes on whichever comes first: an ``exits`` event, or
    ``periods`` bars having elapsed since entry (if given). With both
    ``exits=None`` and ``periods=None``, a position that enters is held
    for the rest of the series -- the only choice that does not invent an
    unstated expiry.

    Conflict handling (both undocumented elsewhere, chosen here):
    an ``entries`` event on a bar where a position is already held is a
    no-op (does not reset the ``periods`` countdown). An ``exits`` event
    takes priority over a simultaneous ``entries`` event on the same bar
    (closes rather than re-opening), the safer of the two reads since it
    never creates a same-bar round-trip the caller didn't ask for.

    A ``NaN`` in ``entries``/``exits`` is treated as "no event" (``False``),
    not as truthy -- ``bool(float("nan"))`` is ``True`` in Python/NumPy,
    which would otherwise silently turn a missing observation into a
    phantom entry or exit.

    Raises
    ------
    ValueError
        If ``entries`` and ``exits`` do not share the same index, or if
        ``periods`` is given and is not a positive integer -- ``0``,
        a negative count, or a fractional bar count have no coherent
        meaning as "hold for N more bars" and would otherwise be
        silently coerced into whatever the comparison happens to do.
    """
    if periods is not None and (
        not np.isfinite(periods) or periods < 1 or periods != int(periods)
    ):
        raise ValueError(f"hold_signal: periods must be a positive integer, got {periods!r}")
    if exits is not None and not entries.index.equals(exits.index):
        raise ValueError("hold_signal: entries and exits must share the same index")

    held = np.zeros(len(entries), dtype=bool)
    entries_arr = entries.fillna(False).to_numpy(dtype=bool)
    exits_arr = exits.fillna(False).to_numpy(dtype=bool) if exits is not None else None

    is_held = False
    bars_since_entry = 0
    for i in range(len(entries_arr)):
        if is_held:
            bars_since_entry += 1
            if (
                exits_arr is not None
                and exits_arr[i]
                or periods is not None
                and bars_since_entry >= periods
            ):
                is_held = False
        elif entries_arr[i] and not (exits_arr is not None and exits_arr[i]):
            is_held = True
            bars_since_entry = 0
        held[i] = is_held
    return pd.Series(held, index=entries.index)


def debounce_signal(signal: pd.Series, min_gap: int) -> pd.Series:
    """Suppress ``True`` values that occur within ``min_gap`` bars of the
    previously *kept* ``True`` -- keeps the first ``True`` in each cluster,
    drops the rest of that cluster.

    ``min_gap`` is the minimum bar distance between two kept ``True``
    signals (``kept_i - kept_{i-1} >= min_gap``); ``min_gap <= 1`` is a
    no-op since consecutive bars are already 1 apart. NaN is treated as
    not-triggered (kept as-is, does not count as a signal to debounce).

    Raises
    ------
    ValueError
        If ``min_gap`` is negative.
    """
    if min_gap < 0:
        raise ValueError(f"min_gap must be non-negative, got {min_gap}")

    values = signal.to_numpy()
    result = np.zeros(len(values), dtype=bool)
    last_kept = -min_gap  # so the very first True is always kept
    for i, v in enumerate(values):
        triggered = pd.notna(v) and bool(v)
        if triggered and i - last_kept >= min_gap:
            result[i] = True
            last_kept = i
    return pd.Series(result, index=signal.index)
