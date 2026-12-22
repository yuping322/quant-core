from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.timeseries.validate import (
    date_range_mask,
    duplicate_key_mask,
    field_discrepancy,
    null_key_mask,
    null_ratio,
    unit_sanity_mask,
    validate_ohlc,
)


def test_validate_ohlc_all_consistent():
    o = pd.Series([10.0, 11.0])
    h = pd.Series([12.0, 13.0])
    lo = pd.Series([9.0, 10.0])
    c = pd.Series([11.0, 12.0])
    result = validate_ohlc(o, h, lo, c)
    assert result["n_inconsistent"] == 0
    assert result["n_nonpositive"] == 0


def test_validate_ohlc_high_less_than_low_flagged():
    o = pd.Series([10.0])
    h = pd.Series([5.0])
    lo = pd.Series([9.0])
    c = pd.Series([8.0])
    result = validate_ohlc(o, h, lo, c)
    assert result["n_inconsistent"] == 1
    assert result["inconsistent_mask"].iloc[0]


def test_validate_ohlc_nonpositive_close_flagged():
    o = pd.Series([10.0])
    h = pd.Series([12.0])
    lo = pd.Series([9.0])
    c = pd.Series([0.0])
    result = validate_ohlc(o, h, lo, c)
    assert result["n_nonpositive"] == 1


def test_validate_ohlc_all_nan_row_flagged_in_all_nan_mask():
    o = pd.Series([10.0, np.nan])
    h = pd.Series([12.0, np.nan])
    lo = pd.Series([9.0, np.nan])
    c = pd.Series([11.0, np.nan])
    result = validate_ohlc(o, h, lo, c)
    assert result["n_all_nan"] == 1
    assert not result["all_nan_mask"].iloc[0]
    assert result["all_nan_mask"].iloc[1]


def test_null_key_mask_hand_computed():
    frame = pd.DataFrame({"a": [1, None, 3], "b": [1, 2, None]})
    result = null_key_mask(frame, ["a", "b"])
    np.testing.assert_array_equal(result.to_numpy(), [False, True, True])


def test_null_key_mask_missing_columns_returns_all_false():
    frame = pd.DataFrame({"x": [1, 2]})
    result = null_key_mask(frame, ["a", "b"])
    assert not result.any()


def test_duplicate_key_mask_hand_computed():
    frame = pd.DataFrame({"a": [1, 1, 2, 1], "b": ["x", "x", "y", "z"]})
    result = duplicate_key_mask(frame, ["a", "b"])
    np.testing.assert_array_equal(result.to_numpy(), [False, True, False, False])


def test_duplicate_key_mask_null_keys_never_marked_duplicate():
    frame = pd.DataFrame({"a": [None, None, 1], "b": [1, 1, 1]})
    result = duplicate_key_mask(frame, ["a", "b"])
    np.testing.assert_array_equal(result.to_numpy(), [False, False, False])


def test_null_ratio_hand_computed():
    series = pd.Series([1.0, None, None, 4.0])
    assert null_ratio(series) == pytest.approx(0.5)


def test_null_ratio_empty_is_zero():
    assert null_ratio(pd.Series([], dtype=float)) == 0.0


def test_date_range_mask_hand_computed():
    dates = pd.Series(pd.to_datetime(["1989-01-01", "2020-01-01", "2099-01-01"]))
    result = date_range_mask(
        dates, min_date=pd.Timestamp("1990-01-01"), max_date=pd.Timestamp("2030-01-01")
    )
    np.testing.assert_array_equal(result.to_numpy(), [True, False, True])


def test_date_range_mask_unparseable_not_flagged():
    dates = pd.Series(["not-a-date", "2020-01-01"])
    result = date_range_mask(
        dates, min_date=pd.Timestamp("1990-01-01"), max_date=pd.Timestamp("2030-01-01")
    )
    assert not result.iloc[0]
    assert not result.iloc[1]


def test_unit_sanity_mask_hand_computed():
    values = pd.Series([0.5, 2.0, -1.0, 0.0])
    result = unit_sanity_mask(values, floor=1.0)
    np.testing.assert_array_equal(result.to_numpy(), [True, False, False, False])


def test_field_discrepancy_both_nan():
    result = field_discrepancy(np.nan, np.nan, abs_tol=0.01, rel_tol=0.01)
    assert result == (0.0, 0.0, True)


def test_field_discrepancy_one_nan():
    abs_diff, rel_diff, within = field_discrepancy(1.0, np.nan, abs_tol=0.01, rel_tol=0.01)
    assert np.isnan(abs_diff)
    assert rel_diff == 1.0
    assert within is False


def test_field_discrepancy_within_abs_tol():
    abs_diff, _rel_diff, within = field_discrepancy(1.0, 1.005, abs_tol=0.01, rel_tol=0.0)
    assert abs_diff == pytest.approx(0.005)
    assert within is True


def test_field_discrepancy_within_rel_tol():
    _abs_diff, _rel_diff, within = field_discrepancy(100.0, 101.0, abs_tol=0.0, rel_tol=0.02)
    assert within is True


def test_field_discrepancy_outside_both_tolerances():
    _abs_diff, _rel_diff, within = field_discrepancy(1.0, 2.0, abs_tol=0.01, rel_tol=0.01)
    assert within is False
