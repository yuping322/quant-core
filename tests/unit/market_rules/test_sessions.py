from __future__ import annotations

import pandas as pd

from quant_core.market_rules.sessions import in_session, session_of

A_SHARE_SESSIONS = [
    ("2024-01-02 09:30", "2024-01-02 11:30"),
    ("2024-01-02 13:00", "2024-01-02 15:00"),
]


def test_in_session_hand_computed():
    timestamps = ["2024-01-02 10:00", "2024-01-02 12:00", "2024-01-02 14:00", "2024-01-02 15:30"]
    result = in_session(timestamps, A_SHARE_SESSIONS)
    assert list(result) == [True, False, True, False]


def test_in_session_boundary_inclusive():
    result = in_session(["2024-01-02 09:30", "2024-01-02 11:30"], A_SHARE_SESSIONS)
    assert list(result) == [True, True]


def test_in_session_scalar_input_returns_scalar():
    result = in_session("2024-01-02 10:00", A_SHARE_SESSIONS)
    assert result is True


def test_session_of_hand_computed():
    timestamps = ["2024-01-02 10:00", "2024-01-02 12:00", "2024-01-02 14:00"]
    result = session_of(timestamps, A_SHARE_SESSIONS)
    assert result.iloc[0] == 0
    assert pd.isna(result.iloc[1])
    assert result.iloc[2] == 1


def test_session_of_no_match_is_na():
    result = session_of(["2024-01-02 20:00"], A_SHARE_SESSIONS)
    assert pd.isna(result.iloc[0])


def test_session_of_preserves_input_series_index():
    index = pd.Index(["morning", "lunch", "afternoon"])
    timestamps = pd.Series(
        ["2024-01-02 10:00", "2024-01-02 12:00", "2024-01-02 14:00"],
        index=index,
    )
    result = session_of(timestamps, A_SHARE_SESSIONS)
    assert list(result.index) == list(index)
