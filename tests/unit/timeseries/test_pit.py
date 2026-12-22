from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.timeseries.pit import (
    mask_before_disclosure,
    survivorship_summary,
    trading_days_since_first_seen,
)


def test_trading_days_since_first_seen_hand_computed():
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-01"]))
    symbols = pd.Series(["A", "A", "A", "B"])
    result = trading_days_since_first_seen(dates, symbols)
    np.testing.assert_array_equal(result.to_numpy(), [0, 1, 2, 0])


def test_trading_days_since_first_seen_late_listing():
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03"]))
    symbols = pd.Series(["A", "A", "A", "B"])
    result = trading_days_since_first_seen(dates, symbols)
    # B first appears on the 3rd unique date (rank 2), so its tenure there is 0.
    np.testing.assert_array_equal(result.to_numpy(), [0, 1, 2, 0])


def test_trading_days_since_first_seen_gap_does_not_reset():
    # A appears on days 0, 1, then reappears on day 3 after a gap (day 2 absent).
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-04"]))
    symbols = pd.Series(["A", "A", "B", "A"])
    result = trading_days_since_first_seen(dates, symbols)
    # unique dates sorted: 01,02,04 -> ranks 0,1,2
    np.testing.assert_array_equal(result.to_numpy(), [0, 1, 0, 2])


def test_trading_days_since_first_seen_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        trading_days_since_first_seen(pd.Series([1, 2]), pd.Series(["a"]))


def test_mask_before_disclosure_masks_future_rows():
    frame = pd.DataFrame({"factor": [1.0, 2.0, 3.0]})
    as_of = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    disclosure_date = pd.Series(pd.to_datetime(["2023-12-31", "2024-01-05", "2024-01-03"]))
    result = mask_before_disclosure(frame, ["factor"], as_of=as_of, disclosure_date=disclosure_date)
    # Row 0: disclosed before as_of -> kept. Row 1: disclosed after -> masked.
    # Row 2: disclosure == as_of, not >, so kept.
    assert result["factor"].iloc[0] == 1.0
    assert np.isnan(result["factor"].iloc[1])
    assert result["factor"].iloc[2] == 3.0


def test_mask_before_disclosure_does_not_mutate_input():
    frame = pd.DataFrame({"factor": [1.0, 2.0]})
    as_of = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-01"]))
    disclosure_date = pd.Series(pd.to_datetime(["2024-01-05", "2023-01-01"]))
    mask_before_disclosure(frame, ["factor"], as_of=as_of, disclosure_date=disclosure_date)
    assert frame["factor"].tolist() == [1.0, 2.0]


def test_mask_before_disclosure_nat_disclosure_not_masked():
    frame = pd.DataFrame({"factor": [1.0]})
    as_of = pd.Series(pd.to_datetime(["2024-01-01"]))
    disclosure_date = pd.Series([pd.NaT])
    result = mask_before_disclosure(frame, ["factor"], as_of=as_of, disclosure_date=disclosure_date)
    assert result["factor"].iloc[0] == 1.0


def test_mask_before_disclosure_nan_policy_mask_masks_nat_disclosure():
    frame = pd.DataFrame({"factor": [1.0, 2.0]})
    as_of = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"]))
    disclosure_date = pd.Series([pd.NaT, pd.Timestamp("2023-06-01")])
    result = mask_before_disclosure(
        frame,
        ["factor"],
        as_of=as_of,
        disclosure_date=disclosure_date,
        disclosure_nan_policy="mask",
    )
    assert np.isnan(result["factor"].iloc[0])
    assert result["factor"].iloc[1] == 2.0


def test_mask_before_disclosure_multiple_columns():
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0], "c": [100.0, 200.0]})
    as_of = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-01"]))
    disclosure_date = pd.Series(pd.to_datetime(["2024-06-01", "2023-01-01"]))
    result = mask_before_disclosure(frame, ["a", "b"], as_of=as_of, disclosure_date=disclosure_date)
    assert np.isnan(result["a"].iloc[0])
    assert np.isnan(result["b"].iloc[0])
    assert result["c"].iloc[0] == 100.0  # untouched column


def test_survivorship_summary_hand_computed_no_delisted():
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"] * 2))
    symbols = pd.Series(["A", "A", "B", "B"])
    result = survivorship_summary(
        dates, symbols, medium_risk_threshold=0.05, high_risk_threshold=0.10
    )
    assert result["n_total_symbols"] == 2
    assert result["n_active_symbols"] == 2
    assert result["n_potentially_delisted"] == 0
    assert result["risk"] == "low"


def test_survivorship_summary_identifies_delisted_symbol():
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01"]))
    symbols = pd.Series(["A", "A", "B"])  # B only appears on day 1, A on both
    result = survivorship_summary(
        dates, symbols, medium_risk_threshold=0.05, high_risk_threshold=0.10
    )
    assert result["n_total_symbols"] == 2
    assert result["n_active_symbols"] == 1
    assert result["n_potentially_delisted"] == 1
    assert result["potentially_delisted_symbols"] == ["B"]


def test_survivorship_summary_risk_levels():
    # 3 total symbols, 1 delisted -> ratio 0.333 -> high (> 0.10)
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-01"]))
    symbols = pd.Series(["A", "A", "B", "C"])
    result = survivorship_summary(
        dates, symbols, medium_risk_threshold=0.05, high_risk_threshold=0.10
    )
    assert result["n_potentially_delisted"] == 1
    assert result["risk"] == "high"


def test_survivorship_summary_captures_last_return():
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01"]))
    symbols = pd.Series(["A", "A", "B"])
    returns = pd.Series([0.01, 0.02, 0.05])
    result = survivorship_summary(
        dates, symbols, returns=returns, medium_risk_threshold=0.05, high_risk_threshold=0.10
    )
    assert result["last_return_captured"]["B"] is True
    assert result["pct_last_returns_captured"] == pytest.approx(100.0)


def test_survivorship_summary_captured_zero_return():
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01"]))
    symbols = pd.Series(["A", "A", "B"])
    returns = pd.Series([0.01, 0.02, 0.0])
    result = survivorship_summary(
        dates, symbols, returns=returns, medium_risk_threshold=0.05, high_risk_threshold=0.10
    )
    assert result["last_return_captured"]["B"] is True


def test_survivorship_summary_no_returns_gives_none():
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01"]))
    symbols = pd.Series(["A", "A", "B"])
    result = survivorship_summary(
        dates, symbols, medium_risk_threshold=0.05, high_risk_threshold=0.10
    )
    assert result["last_return_captured"]["B"] is None


def test_survivorship_summary_empty_raises():
    with pytest.raises(ValueError):
        survivorship_summary(
            pd.Series([], dtype="datetime64[ns]"),
            pd.Series([], dtype=object),
            medium_risk_threshold=0.05,
            high_risk_threshold=0.10,
        )
