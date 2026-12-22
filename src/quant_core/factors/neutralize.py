"""Cross-sectional neutralization via OLS residuals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core._validate import require_dataframe


def neutralize(
    panel: pd.DataFrame,
    *,
    industry: pd.Series,
    min_group_size: int = 10,
    on_insufficient: str = "nan",
) -> pd.DataFrame:
    """Industry-neutralize a factor panel via per-date OLS residuals.

    For each date, regresses the cross-sectional percentile rank of
    ``panel`` against one-hot industry dummies and returns the residuals.
    Dates with fewer than ``min_group_size`` valid observations, with only
    one distinct industry, or with a failed least-squares solve follow the
    explicit ``on_insufficient`` policy. The safe default is ``"nan"`` so a
    caller cannot accidentally treat an unneutralized row as neutralized.

    Parameters
    ----------
    panel : pd.DataFrame
        Wide panel, index=date, columns=symbol.
    industry : pd.Series
        Industry label per symbol, indexed by symbol.
    min_group_size : int
        Minimum valid observations required to attempt neutralization.
    on_insufficient : {"nan", "passthrough", "raise"}
        Behavior when neutralization cannot be performed.
    """
    require_dataframe(panel, "panel")
    if min_group_size <= 0:
        raise ValueError("neutralize: min_group_size must be positive")
    if on_insufficient not in {"nan", "passthrough", "raise"}:
        raise ValueError("neutralize: on_insufficient must be 'nan', 'passthrough', or 'raise'")
    industry = industry.reindex(panel.columns)
    result = panel.copy() * np.nan

    def _handle_insufficient(date: object, row: pd.Series, reason: str) -> None:
        if on_insufficient == "passthrough":
            result.loc[date, row.index] = row.to_numpy()
        elif on_insufficient == "raise":
            raise ValueError(f"neutralize: cannot neutralize date {date!r}: {reason}")

    for date in panel.index:
        row = panel.loc[date].dropna()
        labels = industry.reindex(row.index)
        row = row[labels.notna()]
        labels = labels[labels.notna()]
        if len(row) < min_group_size:
            _handle_insufficient(date, row, f"{len(row)} observations < {min_group_size}")
            continue
        dummies = pd.get_dummies(labels)
        if dummies.shape[1] < 2:
            _handle_insufficient(date, row, "fewer than two distinct industries")
            continue
        y = row.rank(pct=True).to_numpy()
        try:
            beta, *_ = np.linalg.lstsq(dummies.to_numpy(dtype=float), y, rcond=None)
            resid = y - dummies.to_numpy(dtype=float) @ beta
            result.loc[date, row.index] = resid
        except np.linalg.LinAlgError:
            _handle_insufficient(date, row, "least-squares solve failed")

    return result
