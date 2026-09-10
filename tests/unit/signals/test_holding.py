from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.signals.holding import debounce_signal, hold_signal


def test_hold_signal_no_exit_no_periods_holds_forever():
    entries = pd.Series([False, True, False, False, False])
    result = hold_signal(entries)
    assert list(result) == [False, True, True, True, True]


def test_hold_signal_with_explicit_exit():
    entries = pd.Series([False, True, False, False, False])
    exits = pd.Series([False, False, False, True, False])
    result = hold_signal(entries, exits=exits)
    assert list(result) == [False, True, True, False, False]


def test_hold_signal_with_periods():
    entries = pd.Series([True, False, False, False, False])
    result = hold_signal(entries, periods=2)
    # held on entry bar (bars_since_entry=1 <2), next bar (=2 -> closes on that bar)
    assert list(result) == [True, True, False, False, False]


def test_hold_signal_reentry_while_held_is_noop():
    entries = pd.Series([True, True, False, False])
    result = hold_signal(entries, periods=2)
    # second entry while held does not reset the countdown
    assert list(result) == [True, True, False, False]


def test_hold_signal_exit_priority_over_simultaneous_entry():
    entries = pd.Series([True, True])
    exits = pd.Series([False, True])
    result = hold_signal(entries, exits=exits)
    assert list(result) == [True, False]


def test_hold_signal_can_reenter_after_close():
    entries = pd.Series([True, False, True, False])
    exits = pd.Series([False, True, False, False])
    result = hold_signal(entries, exits=exits)
    assert list(result) == [True, False, True, True]


def test_hold_signal_rejects_mismatched_index():
    entries = pd.Series([True, False])
    exits = pd.Series([False, True, False])
    with pytest.raises(ValueError):
        hold_signal(entries, exits=exits)


def test_hold_signal_nan_entry_is_not_treated_as_true():
    # bool(float("nan")) is True in Python/NumPy -- a naive .to_numpy(dtype=bool)
    # would turn a missing entries observation into a phantom entry.
    entries = pd.Series([np.nan, False])
    result = hold_signal(entries)
    assert list(result) == [False, False]


def test_hold_signal_nan_exit_is_not_treated_as_true():
    entries = pd.Series([True, True])
    exits = pd.Series([False, np.nan])
    result = hold_signal(entries, exits=exits)
    assert list(result) == [True, True]


def test_debounce_signal_hand_computed():
    signal = pd.Series([True, True, False, True, False, False, True])
    result = debounce_signal(signal, min_gap=3)
    # kept at 0; bar1 too close (gap1) dropped; bar3 gap3 kept; bar6 gap3 kept
    assert list(result) == [True, False, False, True, False, False, True]


def test_debounce_signal_min_gap_zero_or_one_is_noop():
    signal = pd.Series([True, True, True])
    result0 = debounce_signal(signal, min_gap=0)
    result1 = debounce_signal(signal, min_gap=1)
    assert list(result0) == [True, True, True]
    assert list(result1) == [True, True, True]


def test_debounce_signal_rejects_negative_gap():
    with pytest.raises(ValueError):
        debounce_signal(pd.Series([True]), min_gap=-1)


def test_debounce_signal_nan_not_triggered():
    signal = pd.Series([np.nan, True, False])
    result = debounce_signal(signal, min_gap=5)
    assert list(result) == [False, True, False]


def test_hold_signal_rejects_zero_periods():
    entries = pd.Series([True, False, False])
    with pytest.raises(ValueError):
        hold_signal(entries, periods=0)


def test_hold_signal_rejects_negative_periods():
    entries = pd.Series([True, False, False])
    with pytest.raises(ValueError):
        hold_signal(entries, periods=-2)


def test_hold_signal_rejects_fractional_periods():
    entries = pd.Series([True, False, False])
    with pytest.raises(ValueError):
        hold_signal(entries, periods=1.5)
