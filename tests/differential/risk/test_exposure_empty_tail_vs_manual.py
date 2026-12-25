"""Differential checks for historical VaR/CVaR on empty and all-NaN tails.

After dropping non-finite values there is no empirical distribution left;
the functions return NaN rather than raising, matching a hand-derived
oracle (no percentile of an empty sample).
"""

from __future__ import annotations

import numpy as np

from quant_core.risk.exposure import historical_cvar, historical_var


def test_historical_var_empty_and_all_nan_match_manual_nan():
    assert np.isnan(historical_var(np.array([])))
    assert np.isnan(historical_var(np.array([np.nan, np.nan])))


def test_historical_cvar_empty_and_all_nan_match_manual_nan():
    assert np.isnan(historical_cvar(np.array([])))
    assert np.isnan(historical_cvar(np.array([np.nan, np.nan])))
