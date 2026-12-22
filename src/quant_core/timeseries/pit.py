"""Point-in-time (PIT) panel primitives: trading-day tenure, disclosure-lag
masking, and survivorship-bias identification.

Ports the pure temporal-arithmetic core of
analysis_v2/ml/platform/data/pit_panel.py::_count_trading_days_since_listing,
::apply_disclosure_lag, and ::check_survivorship_bias -- a Carve
extraction (docs/migration/plan.md section 2.3, technique C). See
docs/migration/inventory.md section 3, B9.

**Scope note**: the source functions this ports from are, by design, far
larger than what's ported here -- they hardcode candidate column names
(``["is_st", "st_status"]``, ``["ann_date", "announcement_date",
"disclosure_date"]``, ...), emit Chinese-language ``UserWarning``s and
structured log messages, and attach audit metadata via ``df.attrs``. None
of that is ported: this batch's own acceptance criterion (docs/migration/
plan.md section 7) is "字段语义参数化，core 不认识任何具体字段名" (field
semantics must be parametrized -- core must not know any specific column
name), and column-name guessing is exactly what that rule exists to keep
out of quant_core. What's ported is the actual temporal-arithmetic
decision that survives once a caller has already told this module which
series to look at.

``check_survivorship_bias``'s embedded IC-comparison sub-feature
(``ic_all``/``ic_active``/``ic_diff_pct``, via its private
``_compute_ic_comparison`` helper) is deliberately **not** reproduced
here: it duplicates cross-sectional IC math already ported in B3
(``quant_core.evaluation.ic.cross_sectional_ic``), and composing this
module's ``potentially_delisted_symbols`` output with that existing
function reproduces the same comparison (full-sample IC vs.
active-only-sample IC) without a second implementation of IC to keep in
sync. ``compute_tradable_mask`` (ST/suspension/limit-up-limit-down/
delisting-period detection) is excluded entirely, not just trimmed: per
docs/migration/inventory.md section 4, "what counts as tradable" is
semantics-determined (ADR-0005, still Proposed) and stays in the
consuming repository -- this module's ``trading_days_since_first_seen``
only supplies the one sub-piece of that decision (new-listing tenure)
that is genuinely a deterministic count, not a business judgment call.
"""

from __future__ import annotations

import pandas as pd

from quant_core._validate import require_series


def trading_days_since_first_seen(dates: pd.Series, symbols: pd.Series) -> pd.Series:
    """Count of dataset trading-day observations since each row's symbol
    first appeared, per row.

    Not calendar days: this counts positions in the sorted set of unique
    values in ``dates``, so a symbol present on the dataset's first
    observed date has tenure 0 on that date, 1 on the next observed date,
    and so on. A gap in a symbol's history (e.g. a suspension) does not
    reset this count -- only first appearance matters, matching
    pit_panel.py::_count_trading_days_since_listing exactly.

    ``dates`` and ``symbols`` must be the same length and aligned
    row-for-row (long-format PIT panel convention: one row per
    ``(date, symbol)`` observation, not a wide date x symbol panel).
    """
    require_series(dates, "dates")
    require_series(symbols, "symbols")
    if len(dates) != len(symbols):
        raise ValueError(
            f"dates and symbols must be the same length, got {len(dates)} and {len(symbols)}"
        )

    all_dates_sorted = sorted(dates.unique())
    date_to_rank = {d: i for i, d in enumerate(all_dates_sorted)}

    first_date_per_symbol = (
        pd.Series(dates.to_numpy(), index=symbols.to_numpy()).groupby(level=0).min()
    )
    first_rank_per_symbol = first_date_per_symbol.map(date_to_rank)

    current_rank = dates.map(date_to_rank)
    first_rank_per_row = symbols.map(first_rank_per_symbol)

    tenure = (current_rank.to_numpy() - first_rank_per_row.to_numpy()).astype(int)
    return pd.Series(tenure, index=dates.index)


def mask_before_disclosure(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    as_of: pd.Series,
    disclosure_date: pd.Series,
    disclosure_nan_policy: str = "permissive",
) -> pd.DataFrame:
    """Set ``columns`` to NaN on every row where ``disclosure_date >
    as_of`` -- i.e. where the value would not yet have been publicly
    known at that row's decision date.

    Returns a new DataFrame; ``frame`` is not modified in place. Rows
    where ``disclosure_date`` is NaT are left unmasked (an unparseable or
    missing disclosure date means "cannot prove this leaks the future",
    not "assume it does") -- matching the source's conservative-on-A,
    permissive-on-unparseable behavior in
    pit_panel.py::apply_disclosure_lag's path A exactly.

    disclosure_nan_policy : {"permissive", "mask"}
        When ``"permissive"`` (default), rows with ``disclosure_date`` NaT
        are left unmasked. When ``"mask"``, NaT disclosure dates are
        treated as not yet disclosed and ``columns`` are set to NaN.

    Only the masking rule itself is ported; the source's column-name
    guessing (finding which of several candidate columns holds the
    disclosure date), ``UserWarning``s, structured logging, and
    ``df.attrs`` audit metadata are caller concerns, not this function's
    -- see the module docstring's scope note.
    """
    if disclosure_nan_policy not in {"permissive", "mask"}:
        raise ValueError(
            "mask_before_disclosure: disclosure_nan_policy must be 'permissive' or 'mask'"
        )
    require_series(as_of, "as_of")
    require_series(disclosure_date, "disclosure_date")
    future_disclosure_mask = disclosure_date > as_of
    if disclosure_nan_policy == "mask":
        future_disclosure_mask = future_disclosure_mask | disclosure_date.isna()
    result = frame.copy()
    result.loc[future_disclosure_mask.fillna(False), columns] = float("nan")
    return result


def survivorship_summary(
    dates: pd.Series,
    symbols: pd.Series,
    *,
    returns: pd.Series | None = None,
    medium_risk_threshold: float,
    high_risk_threshold: float,
) -> dict:
    """Identify potentially-delisted symbols (present in the dataset but
    absent from its last observed date) and classify the survivorship-bias
    risk this implies.

    A symbol is "potentially delisted" if its last observed date is not
    the dataset's overall last date -- this covers genuine delisting,
    long suspension without recovery, and plain data gaps alike (the
    source function does not, and this port does not, distinguish
    between them; see pit_panel.py::check_survivorship_bias's own
    docstring on this point).

    If ``returns`` is given, each potentially-delisted symbol's
    last-observed return is checked for being non-null
    (``last_return_captured``); a captured last return is some evidence
    the delisting-day price move was recorded rather than silently
    dropped. ``pct_last_returns_captured`` is the percentage of
    potentially-delisted symbols with a captured last return (``0.0`` if
    there are none, or if ``returns`` is not given).

    ``medium_risk_threshold``/``high_risk_threshold`` (fractions of total
    symbols potentially delisted) never have defaults: the source
    hardcoded 5%/10% with no stated rationale for those specific cutoffs
    -- callers must decide them explicitly, same as B14's ADV-tier table.
    ``risk`` is ``"high"`` if the delisted ratio exceeds
    ``high_risk_threshold``, ``"medium"`` if it exceeds
    ``medium_risk_threshold``, else ``"low"``.

    Does not compute the source's IC-comparison sub-feature -- see the
    module docstring's scope note. Raises ``ValueError`` on empty input
    (the source instead returns a placeholder all-zero/"low"-risk report
    for this case; this port treats it as a caller error instead, since a
    survivorship check on no data is not a meaningful "low risk" finding
    -- a deliberate, documented divergence, not an oversight).
    """
    require_series(dates, "dates")
    require_series(symbols, "symbols")
    if len(dates) != len(symbols):
        raise ValueError(
            f"dates and symbols must be the same length, got {len(dates)} and {len(symbols)}"
        )
    if len(dates) == 0:
        raise ValueError("dates/symbols must be non-empty")

    all_symbols = sorted(symbols.unique().tolist())
    n_total_symbols = len(all_symbols)

    last_date = dates.max()
    last_date_per_symbol = (
        pd.Series(dates.to_numpy(), index=symbols.to_numpy()).groupby(level=0).max()
    )

    active_symbols = sorted(last_date_per_symbol[last_date_per_symbol == last_date].index.tolist())
    n_active_symbols = len(active_symbols)

    potentially_delisted_symbols = sorted(
        last_date_per_symbol[last_date_per_symbol != last_date].index.tolist()
    )
    n_potentially_delisted = len(potentially_delisted_symbols)

    last_return_captured: dict = {}
    pct_last_returns_captured = 0.0
    if returns is not None and n_potentially_delisted > 0:
        require_series(returns, "returns")
        by_symbol = pd.DataFrame(
            {"symbol": symbols.to_numpy(), "date": dates.to_numpy(), "return": returns.to_numpy()}
        )
        for symbol in potentially_delisted_symbols:
            rows = by_symbol[by_symbol["symbol"] == symbol]
            last_row = rows.loc[rows["date"].idxmax()]
            last_return = last_row["return"]
            last_return_captured[symbol] = bool(pd.notna(last_return))
        n_captured = sum(last_return_captured.values())
        pct_last_returns_captured = 100.0 * n_captured / n_potentially_delisted
    elif n_potentially_delisted > 0:
        for symbol in potentially_delisted_symbols:
            last_return_captured[symbol] = None

    delisted_ratio = n_potentially_delisted / n_total_symbols
    if delisted_ratio > high_risk_threshold:
        risk = "high"
    elif delisted_ratio > medium_risk_threshold:
        risk = "medium"
    else:
        risk = "low"

    return {
        "n_total_symbols": n_total_symbols,
        "n_active_symbols": n_active_symbols,
        "n_potentially_delisted": n_potentially_delisted,
        "potentially_delisted_symbols": potentially_delisted_symbols,
        "last_return_captured": last_return_captured,
        "pct_last_returns_captured": pct_last_returns_captured,
        "risk": risk,
    }
