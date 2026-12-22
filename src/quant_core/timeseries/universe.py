"""Point-in-time dynamic universe membership and corporate-action price
adjustment.

Membership events, split ratios, and dividend amounts are all supplied by
the caller (dates and values) -- this module never fetches or infers any
of them, and never guesses which index/universe a symbol belongs to.
"""

from __future__ import annotations

import pandas as pd


def dynamic_universe_mask(
    memberships: list[tuple[str, object, object | None]], dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Boolean (dates x symbol) membership mask from a list of
    ``(symbol, start_date, end_date)`` membership intervals.

    ``end_date=None`` means "still a member at the last date in ``dates``"
    (an open interval, not a magic sentinel date). Both bounds are
    inclusive. A symbol may appear in multiple, non-overlapping intervals
    (e.g. added, removed, re-added to an index).
    """
    symbols = sorted({symbol for symbol, _, _ in memberships})
    mask = pd.DataFrame(False, index=dates, columns=symbols)
    for symbol, start, end in memberships:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end) if end is not None else dates.max()
        mask.loc[(dates >= start_ts) & (dates <= end_ts), symbol] = True
    return mask


def adjust_for_splits(prices: pd.Series, splits: dict) -> pd.Series:
    """Backward-adjust ``prices`` for splits: ``splits`` maps ex-date ->
    ratio (new-shares-per-old-share, e.g. ``2.0`` for a 2-for-1 split).

    Standard backward multiplicative adjustment: every price *before* an
    ex-date is divided by that split's cumulative ratio, so the adjusted
    series is continuous across the split -- prices at or after the most
    recent split are unchanged (matches the common "current-price-anchored"
    backward-adjustment convention; a forward/dividend-anchored
    convention is a legitimate alternative this function does not
    provide).

    Raises
    ------
    ValueError
        If any ``ratio`` in ``splits`` is not strictly positive -- a
        ``0`` ratio would divide by zero (producing ``inf``), and a
        negative ratio would flip the adjusted price's sign, neither of
        which is a real split.
    """
    if not splits:
        return prices.copy()
    for ex_date, ratio in splits.items():
        if ratio <= 0:
            raise ValueError(
                f"adjust_for_splits: split ratio must be positive, got {ratio!r} for {ex_date!r}"
            )
    factor = pd.Series(1.0, index=prices.index)
    for ex_date, ratio in splits.items():
        ex_ts = pd.Timestamp(ex_date)
        factor.loc[prices.index < ex_ts] /= ratio
    return prices * factor


def adjust_for_dividends(prices: pd.Series, dividends: dict) -> pd.Series:
    """Backward-adjust ``prices`` for cash dividends (total-return style):
    ``dividends`` maps ex-date -> cash amount per share.

    Each dividend's backward adjustment factor is
    ``1 - amount / price_on_the_day_before_ex_date`` (the standard
    total-return adjustment, e.g. as used by CRSP-style adjusted-close
    series); factors compound multiplicatively across multiple dividends,
    applied to every price strictly before that ex-date.
    """
    if not dividends:
        return prices.copy()
    factor = pd.Series(1.0, index=prices.index)
    for ex_date, amount in sorted(dividends.items(), key=lambda kv: pd.Timestamp(kv[0])):
        ex_ts = pd.Timestamp(ex_date)
        prior = prices.index[prices.index < ex_ts]
        if len(prior) == 0:
            continue
        reference_price = prices.loc[prior[-1]]
        if reference_price <= 0:
            raise ValueError(f"adjust_for_dividends: non-positive reference price before {ex_date}")
        if amount >= reference_price:
            raise ValueError(
                f"adjust_for_dividends: dividend {amount} >= reference price "
                f"{reference_price} before {ex_date}"
            )
        this_factor = 1.0 - amount / reference_price
        factor.loc[prices.index < ex_ts] *= this_factor
    return prices * factor


def delisting_return(*, recovery_rate: float) -> float:
    """The single-period return realized when a holding is delisted:
    ``recovery_rate - 1.0``.

    ``recovery_rate`` has no default (a fraction of the last observed
    price recovered, e.g. ``0.0`` for a total loss, ``1.0`` for a clean
    buyout at the last price) -- this is a business/market convention
    with no universal value, not a constant this module could pick for
    every caller (docs/versioning.md section 7).
    """
    if recovery_rate < 0:
        raise ValueError(f"recovery_rate must be non-negative, got {recovery_rate}")
    return recovery_rate - 1.0
