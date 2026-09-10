# Changelog

## 0.1.0.dev0 (unreleased)

### Batch 30 — release-blocking correctness and input-validation fixes (P0)

A dozen release-blocking defects, found by direct reproduction against
this repo's actual behavior (not assumed from a defect list) and each
confirmed with a failing-then-passing test:

1. **`rebalance_backtest`'s NAV base silently excluded cash and broke
   market-neutral books.** The "held with drift" mechanism computed
   ``portfolio_value_prev``/``segment_end_value`` as the invested legs'
   own dollar value (``sum(target_weight * cum_growth)``) and used that
   as the weight-normalization denominator. For a fully-invested
   long-only target (weights sum to 1) this is harmless, but for a
   partially-invested or dollar-neutral long/short target (e.g. 50% long
   / -50% short, net exposure ~0) that denominator passes through zero,
   and the existing ``.replace(0.0, np.nan).fillna(0.0)`` guard silently
   collapsed every subsequent drifted weight -- and every realized
   return -- to 0, for the rest of the segment. A daily-rebalanced 50/-50
   book reproduced this as a flat 0.0 return and NAV=1.0 every single
   day, when the correct answer tracks ``0.5*rA - 0.5*rB``. Fixed by
   including the uninvested/borrowed remainder (``1 - sum(target
   weights)``, assumed to earn a flat 0% as cash) in the value base, and
   by raising instead of silently zeroing if that total value base still
   drops to zero or below (a genuine wipeout, not a normal construction).
2. `backtest_weights`: NaN in `weights` is now rejected (previously
   `.fillna(0.0)` silently reinterpreted a bad/missing signal as "no
   position"); NaN in `returns` is now rejected *only* when the
   corresponding shifted weight is nonzero (a held position with an
   unknown return was previously summed via pandas' `skipna` default as
   if it were a real zero return; an unheld asset's NaN return is
   harmless and still doesn't raise). `lag` must now be non-negative
   (`lag=-1` previously applied a future weight to today's return with
   no validation at all).
3. `rebalance_backtest`: a `target_weights` column absent from `prices`
   (a typo, delisting, or missing price feed) is now a `ValueError`
   instead of being silently dropped via `.reindex(columns=prices
   .columns)`, which understated the intended exposure without any
   signal that it had happened.
4. Both backtest functions now reject empty `weights`/`returns`/`prices`/
   `target_weights` with a clear `ValueError` instead of an incidental
   `TypeError`/`IndexError` from whatever pandas operation happened to
   run into the empty frame first.
5. `cost_model` output (a caller-supplied callable) is now validated in
   both functions: must be a `pd.Series` sharing the turnover series's
   index, with finite, non-negative values. Previously an unvalidated
   negative "cost" silently inflated returns, a NaN cost NaN'd every
   downstream NAV point, and a mismatched index silently misaligned.
6. **Accounting ledger now rejects non-finite values everywhere they can
   enter**: `Fill.price`/`quantity`, `apply_fill`'s `fee`,
   `Dividend.amount_per_share`, `Split.ratio`, and `Position`/
   `AccountState`'s own fields all reject NaN/inf at construction, rather
   than one bad event silently turning cash and every position into NaN.
7. `execution.fills.fill_at_price`/`participation_fill` reject NaN/inf
   `quantity`/`price`/`available_quantity`/`bar_volume` -- previously a
   NaN `available_quantity` (or price) passed the existing `< 0`/`<= 0`
   guards (a NaN comparison is always `False`) and, combined with
   Python's `min()` keeping its first argument on a NaN comparison,
   produced a fill result no caller would expect (e.g. reporting "fully
   filled" for a NaN available quantity).
8. `market_rules.settlement.settlement_date` rejects a negative
   `settlement_days` (previously silently walked *backward* from the
   trade date -- settling before the trade happened).
9. `execution.sizing` (`target_quantities`, `round_lots`,
   `filter_minimum_notional`) and `market_rules.sizing.meets_minimum` now
   reject NaN/inf in `equity`/`weights`/`lot_sizes`/`trades`/`prices` and
   a negative `minimum`/`minimum_value`, instead of quietly propagating
   NaN through to a share-quantity result.
10. `portfolio.scaling.volatility_target_weights` and every
    `portfolio.optimization` solver entry point now reject a non-finite
    `covariance`/`expected_returns`/`budgets`/`benchmark_weights` via a
    shared `covariance` check, instead of handing an optimizer a matrix
    with a NaN entry.
11. **Positive-integer contracts are now enforced at two public
    boundaries** that previously only had a type *hint*, not a runtime
    check: `AlphaOutput.horizon` (a fractional or NaN horizon is
    rejected; `0` remains valid) and `signals.holding.hold_signal`'s
    `periods` (must be a positive integer when given -- `0`, a negative
    count, and a fractional bar count are all rejected).

New shared validators (`require_finite`, `require_positive`,
`require_non_negative`, `require_positive_integer`, `require_non_empty`)
added to the internal `quant_core._validate` module so future callers
don't hand-roll their own NaN/inf/shape checks.

Requested as a pre-migration verification pass, one tier stronger than
anything F1–F4 (Batch 24–27) did. Every existing differential test in
this repo compares quant_core against analysis_v2's *pure function*
modules (`quant_lab`, `expression/functions.py`, `expression/
phase2_ops.py`, `core/utils.py`) — genuine independent implementations,
but not necessarily the exact code path any real, registered factor
calls. `tests/differential/end_to_end/test_real_analysis_v2_factors.py`
goes one tier further: it imports the actual
`@FactorRegistry.register`-decorated `FactorBase` subclass, drives its
real `compute()` through `analysis_v2`'s own `DataSourceContext` +
`MockDataSource` exactly as a production run would, and only then
compares the result against quant_core fed the identical underlying data.
A new `require_analysis_v2_mock_data_source()` helper in
`tests/differential/_oracles.py` sets that up (`MockDataSource` verified
deterministic per symbol: a larger fetch's tail exactly reproduces a
smaller fetch's values).

**Survey**: a systematic scan of `analysis_v2/factors/` for registered
factor classes computing one of 20 formula categories (the ones F1–F4
ported) with no extra business logic layered on top found clean matches
for 18 of them and confirmed one has no registered consumer at all
(Parabolic SAR — `indicators.sar()` exists but nothing in `factors/`
calls it). 18 end-to-end tests now run the real factor and compare:
`MA5`/`MA20`/`MA60`, `EMA12`/`EMA26`, `RSI6`/`RSI14`, `MACD`, `ATR14`,
`BOLL`, `KDJ`, `ROC6`, `BIAS5` (all `factors/technical.py`, all call
`analysis_v2/indicators/indicators.py` directly — the exact module F1's
`indicators` was originally ported from, now verified through a real
registered caller rather than just the module itself), `reversal_5y`
(`factors/momentum.py::Reversal5YTrueFactor`, an unmodified
`-close.pct_change(504)`), `liquidity_amihud_ma20`
(`factors/defense_liquidity_ext.py`, a two-class composition — the daily
leg and the rolling mean are two separate registered factors chained
together), `cpv_pv_corr` (`factors/jk2bt.py::CPVPVCorrFactor` — its
`compute()` body is a plain rolling correlation; a cross-sectional
rank+negation mentioned only in its docstring is not actually in the
method), `total_operating_revenue_ttm`
(`factors/financials/profitability.py`, delegates to `core/utils.py::
calc_ttm` — the exact function `cumulative_to_quarterly` +
`trailing_twelve_months` were split out of), and `inc_revenue_yoy`
(`factors/financials/growth.py`, delegates to `financials/_utils.py::
_calc_yoy_growth`).

**Two real artifacts this surfaced, worked around rather than papered
over with a looser tolerance**:

1. EMA-family functions (`ema`, `macd`, `atr`, `kdj` — anything built on
   `.ewm()`) are not comparable across two *different-length* fetch
   windows even though both computations are correct: an EMA's value at
   a given date technically depends, with exponentially decaying but
   never-zero weight, on every bar before it, so seeding the recursion
   from a different starting point than the real factor used produces a
   small but real numerical difference (observed: EMA ~1e-7 relative,
   Wilder-smoothed ATR ~0.65% relative — small, but well outside a tight
   tolerance, and *not* a formula bug in either implementation). Fixed by
   fetching the *exact* window the real factor's own `fetch_count`
   formula computes (`analysis_v2/core/config.py::WARMUP_MARGIN = 50`,
   `max(count + 50, 250)`) rather than a generous superset — once both
   recursions start from the identical seed, they match to `rtol=1e-8`.
2. `LiquidityAmihudMa20Factor.compute()` passes its own `count` down into
   the inner `LiquidityAmihudExtFactor.compute(..., count=count)` *before*
   taking the rolling mean, so the daily `|ret|/amount` leg is trimmed to
   `count` rows first and the `rolling(20, min_periods=5)` then runs over
   that already-trimmed series — for the leading `window - min_periods =
   15` rows of the output, that rolling window is edge-truncated by the
   trim boundary rather than reaching into fuller history. A real artifact
   of the composed factor's own implementation (trim-then-roll instead of
   roll-then-trim), not a quant_core question; those 15 rows are excluded
   from the comparison, documented at the call site.

Every other quantity compared to `rtol=1e-8` on the full overlap (no
special-casing needed) — `ma`, `rsi`, `boll`, `roc`, `bias`, `ts_corr`,
`reversal`, `cumulative_to_quarterly`+`trailing_twelve_months`, and
`year_over_year` are all built from plain rolling/shift operations with
no cross-window-dependence, so an over-fetched superset window reproduces
the real factor's own (shorter) window's values exactly wherever both
have one.

No source changes; no new public functions. 349 differential tests pass
(331 existing + 18 new) against a real `analysis_v2` checkout; the full
unit/property/golden suite (1603 tests), ruff, mypy and the
dependency-leak probe all pass unmodified.

### Batch 28 (F6) — closing audit and doc backfill for the factor-core plan

No source changes. `docs/migration/factor-core-plan.md`'s batches F1–F4
(Batch 24–27) each already updated `docs/api-snapshot.txt` and
`docs/migration/catalog.yaml` in their own commit rather than deferring
it to this closing batch, so F6's only remaining substance is: confirm
nothing drifted, and backfill the two domain docs that predate the plan.

**Audit** (all green; the four pre-existing failures noted below are not
new): `ruff`, `mypy`, the full `unit`/`property`/`golden` suite, the
dependency-leak probe, the full `differential` suite against a real
`analysis_v2` checkout (331 passed), `check_api_snapshot.py`,
`check_catalog.py`'s checks A/D (always-on) and B (source paths, run
against the real `analysis_v2` checkout) and E (golden-coverage mapping,
run against a fresh `QUANT_CORE_GOLDEN_COVERAGE` manifest). Check E
surfaces 4 pre-existing gaps unrelated to this plan (`portfolio.
optimization.{maximum_sharpe_weights,mean_variance_weights,
minimum_variance_weights,tracking_error_weights}`'s golden anchors were
never called by name from a golden test, predating Batch 24) — flagged
here since this was the first time this batch of checks was run since
that gap was introduced, not fixed as out of scope for this plan.

**Docs**: `docs/domains/02-indicators.md` and `03-factors.md` — both
predate the plan and still described the pre-B24 state (Series-only
functions, "候选/部分实现" framing). Updated to name the actual current
functions and axis-polymorphism contract, and `03-factors.md` now says
precisely which of its 40 functions are axis-polymorphic (17, all F2–F4
additions) versus DataFrame-mandatory (`cross_section.py`/`neutralize.py`,
6) versus still Series-only (`group_ops.py` and the pre-F3 half of
`transforms.py`, 17 — B1/B8 legacy, not in F1–F4's scope). `docs/
roadmap.md` gains a paragraph recording B24–B27. `factor-core-plan.md`'s
own header now says F1–F4 are done and F5 is decided against, and its
section 8 "three things to confirm" is rewritten as a record of the
answers the user gave (2026-09-09) rather than an open question — R6 (no
real `analysis_v2` consumer yet) stays flagged open, since that is
explicitly section 9's out-of-scope follow-up, not something this plan's
own batches were meant to close.

### Batch 27 (F4) — report-period arithmetic: cumulative_to_quarterly, trailing_twelve_months, year_over_year

Fourth and, per `docs/migration/factor-core-plan.md`, final batch before
handing the migration back to `analysis_v2` (F5 -- the 292 named
Alpha101/Alpha191 formulas -- was decided against in that plan's D3: ship
the operators, leave the named formulas in the business repo, since
`analysis_v2`'s own implementation cannot serve as their oracle). Three
new functions in a new module, `quant_core.factors.fundamental`, covering
the one determinstic slice of financial-statement handling the plan's
section 3.3 carved out: **the arithmetic of report-period accounting is
Tier 1 (given which rows start a new cumulative cycle, or how many
periods make a year, the computation has one answer); which rows those
are is Tier 2** (PIT field semantics, left to the caller/`analysis_v2`).

- `cumulative_to_quarterly(cumulative, *, is_period_start)` — de-cumulates
  a within-fiscal-year cumulative series (the China A-share convention:
  Q1 standalone, Q2 = H1-to-date, Q3 = 9M-to-date, Q4 = full-year) into
  each period's own discrete contribution. Extracted from
  `analysis_v2/core/utils.py::calc_ttm`'s internal de-cumulation step,
  with one deliberate change: the source infers "Q1" from
  `report_date.month == 3`; this function takes an explicit
  `is_period_start` boolean mask instead, so the diff-with-reset
  arithmetic carries no hardcoded fiscal-calendar assumption (a
  non-calendar fiscal year, or a non-quarterly report cadence, both just
  need a different mask). Since the source does not expose this step on
  its own, it is differential-tested via the composition
  `trailing_twelve_months(cumulative_to_quarterly(x, is_period_start=is_q1))`
  against `calc_ttm(x)` directly — and, as a property test in its own
  right, checked to exactly recover synthetic discrete quarterly values
  from their own running sum, for every symbol and every year
  (`tests/property/factors/test_fundamental_properties.py`).
- `trailing_twelve_months(quarterly)` — the other half of `calc_ttm`: a
  strict rolling 4-quarter sum of already-discrete values. Not
  parameterized (no `min_periods` override, unlike most rolling functions
  in this package) — a partial-window sum is not a trailing-twelve-months
  figure, and the window is 4 by definition, not a choice.
- `year_over_year(values, *, periods_per_year, zero_denominator="nan")` —
  growth versus the same period one year ago, ported from
  `analysis_v2/factors/financials/_utils.py::_calc_yoy_growth`.
  `periods_per_year` has no default (the source hardcoded `shift(4)`
  without saying so). The division delegates to
  `factors.construction.value_ratio`, reusing its `zero_denominator`
  policy rather than inventing a second one — the one documented
  divergence from the source is that this compares the shifted value to
  *exactly* zero, not `safe_divide`'s `abs(x) <= 1e-12` near-zero
  threshold; real financial data essentially never lands in that gap.

`tests/conftest.py` gains `quarterly_panel_factory`, building a
synthetic China-A-share-style report panel (`discrete`, `cumulative`,
`is_q1`, each date x symbol) reused across all three functions' unit,
property, differential and golden tests. All three differential-test
against the real `analysis_v2` source; axis-polymorphism
(`f(panel)[col] == f(panel[col])`) is covered the same way as every batch
since B24. `docs/api-snapshot.txt` gains 3 signatures;
`docs/migration/catalog.yaml` gains 3 entries under batch B27, each with a
golden anchor.

### Batch 26 (F3) — remaining Tonghuashun/WorldQuant operators: dma, ts_zscore, ts_argmax/argmin, ts_corr/cov, decay_linear, ts_product, ts_av_diff, quantile, vec_avg/sum/min/max

Third batch of `docs/migration/factor-core-plan.md`. A full scan of
`analysis_v2/factors/expression/functions.py` (901 lines) and
`phase2_ops.py` (304 lines) — the two files B7/B8/B24/B25 have already
drawn most of `quant_core.indicators.ts_ops` and
`quant_core.factors.transforms`/`group_ops` from — turned up 14 more
functions with no existing equivalent. Everything else in those two files
is either already ported under a different name (`SMA`/`MA` → `moving.ma`,
`HHV`/`LLV` → `channel.hhv`/`llv`, `RSI`/`MACD`/`ATR`/`OBV`/`BBANDS`/`CCI`/
`ADX`/`KDJ`/`WR`/`WMA`/`VWMA` → the matching `quant_core.indicators`
function, `rank`/`zscore`/`group_rank`/`group_zscore` → `cross_section`/
`group_ops`, `boll_upper`/`_lower`/`_mid` → `channel.boll`), a one-line
numpy wrap not worth a dedicated public function (`MAX`/`MIN`/`ABS`/
`SQRT`/`LN`/`POW`/`sign`/`exp`/`tanh`/`sigmoid`/`clip`/`where`/
`sign_power`/`power`/`IF`/`BETWEEN`/`UP`/`DOWN`), or out of scope
(`trade_when` is a strategy-construction rule, not a math primitive).

New, all axis-polymorphic (`Panel`, decision D1):

- `indicators.ts_ops.dma(series, *, alpha)` — dynamic/time-varying-alpha
  EMA. A scalar `alpha` delegates to `series.ewm()`; a Panel `alpha` runs
  the row-by-row recursion vectorized over `(n_rows, n_symbols)` arrays,
  same treatment as `kama`/`sar` in B24 (checked element-for-element
  against the source before adopting). One deliberate divergence: a Panel
  `alpha` must match `series`'s shape exactly (`require_aligned`) — the
  source indexed a same-length-assumed array with no shape check at all,
  silently misaligning or index-erroring on a mismatch instead of raising.
- `indicators.ts_ops.ts_zscore(series, *, window)`,
  `ts_argmax`/`ts_argmin(series, *, window)`,
  `ts_corr`/`ts_cov(x, y, *, window)` — straightforward rolling ops; `pandas`
  already generalizes `.rolling().corr()`/`.cov()` and
  `.rolling().apply(..., raw=True)` per column, so these needed no
  rewrite beyond widened types. `ts_argmax`/`ts_argmin` keep the source's
  own indexing convention (position from the start of the window) rather
  than the more common WorldQuant "bars since the extreme" convention —
  documented explicitly since the two are easy to confuse.
- `factors.transforms.decay_linear(series, *, window)` (WorldQuant linear
  decay), `ts_product(series, *, window)`, `ts_av_diff(series, *, window)`,
  `quantile(series, *, q, window=None)` — the last has two modes:
  `window=None` (default) is a single per-column threshold over the whole
  series broadcast down every row, `window=<int>` is a rolling quantile.
- `factors.combine.vec_avg/vec_sum/vec_min/vec_max(*series_args)` — a
  variadic elementwise reduce across N aligned Series/DataFrames. The
  source computed all four as
  `pd.concat(args, axis=1).{mean,sum,min,max}(axis=1)`, which is *only*
  correct when every argument is a plain Series — for two or more
  DataFrame arguments it flattens their columns together instead of
  reducing position-wise, the exact hazard already fixed for
  `true_range` and the candle shadow-ratio functions in B24. Reimplemented
  as a genuine N-ary stack-and-reduce (`combine._stack` + `np.nanmean`/
  `nansum`/`nanmin`/`nanmax` along the new leading axis), verified to
  reproduce the source's formula exactly on the Series inputs it was
  written for. One numpy wrinkle handled explicitly: `np.nanmin`/`nanmax`
  raise a `RuntimeWarning` on an all-NaN slice that `np.errstate` does
  *not* suppress (it is emitted via Python's `warnings` module, not the
  C-level floating-point-error mechanism) — an all-NaN position is an
  expected input here (every argument missing for one symbol on one
  date), not a warning-worthy anomaly, so it is suppressed via
  `warnings.catch_warnings()` instead.

All 14 differential-test against the real `analysis_v2` source
(`tests/differential/indicators/test_ts_ops_vs_analysis_v2.py`,
`tests/differential/factors/test_phase2_vs_analysis_v2.py`,
`tests/differential/factors/test_transforms_f3_vs_analysis_v2.py`), and
carry the same axis-polymorphism property coverage as every batch since
B24 (`tests/property/indicators/test_axis_polymorphism.py`'s CASES table
and coverage guard now include all 6 `ts_ops` additions, plus a dedicated
test for `dma`'s Panel-alpha path since CASES only carries static kwargs;
`tests/property/factors/test_f3_axis_polymorphism.py` covers the other 8).
`docs/api-snapshot.txt` gains 14 signatures; `docs/migration/catalog.yaml`
gains 14 entries under batch B26, each with a golden anchor.

### Batch 25 (F2) — factor construction primitives: momentum, reversal, realized_volatility, amihud_illiquidity, value_ratio, combine_factors

Second batch of `docs/migration/factor-core-plan.md`. `quant_core.factors`
had cross-sectional operators (rank/zscore/winsorize/neutralize) and
time-series transforms, but none of the actual factor-construction
primitives `docs/domains/03-factors.md` lists as candidates. Six new
public functions, all axis-polymorphic (`Panel`, decision D1) like
`quant_core.indicators`:

- `factors.construction.momentum(close, *, window, skip=0)` — an N-period
  return factor, with an optional "skip the most recent N bars" parameter
  for the academic 12-1 convention. At `skip=0` this matches
  `quant_lab.momentum.momentum` (analysis_v2, `close.pct_change(window)`)
  exactly, differentially verified — with one deliberate, documented
  divergence: a zero price `window` bars ago produces NaN here rather
  than `pct_change`'s `inf`, since nothing downstream can use an infinity
  and every other function in this module already treats a zero
  denominator as "not a valid ratio" (see `value_ratio` below). This
  never fires on real (positive) price data. `skip` has no source
  counterpart and is verified by hand-computed samples only.
- `factors.construction.reversal(close, *, window)` —
  `-momentum(close, window=window)`. Matches `quant_lab.momentum.reversal`.
- `factors.construction.realized_volatility(returns, *, window, ddof,
  periods_per_year)` — rolling `returns.std(ddof=ddof)`, optionally
  annualized. Takes already-computed returns (composable with any return
  definition) rather than deriving them from a price series itself, unlike
  the source. Matches `quant_lab.volatility.volatility(close, n)` when fed
  `close.pct_change()` with `ddof=1, periods_per_year=None` (the source's
  own choices — pandas' default ddof, and it never annualizes this
  factor).
- `factors.construction.amihud_illiquidity(returns, turnover_value, *,
  window)` — Amihud (2002) illiquidity: rolling mean of `|return| /
  turnover_value`, scaled by 1e9 to match the source's convenient range
  for a CNY-denominated `amount`. Matches
  `quant_lab.volatility.amihud_illiquidity`.
- `factors.construction.value_ratio(numerator, denominator, *,
  zero_denominator="nan")` — the shared shape behind value factors like
  earnings yield or book-to-market: a plain ratio with an explicit
  zero-denominator policy (`"nan"` / `"zero"` / `"raise"`, a new
  `ZeroDenominatorPolicy` type alias — the same nan/zero/raise shape as
  `cross_zscore`'s existing `ZeroVariancePolicy`, but named separately
  since "zero variance" and "zero denominator" are different questions
  that happen to share an answer shape). No source counterpart (first-tier
  deterministic arithmetic per ADR-0006); verified by hand-computed
  samples covering all three policies.
- `factors.combine.combine_factors(factors, *, weights=None,
  normalize=True)` — a pure weighted-sum primitive
  (`docs/domains/03-factors.md`: "只计算组合值，不根据历史效果自动选择权重").
  No source counterpart; verified by hand-computed samples.

All four ported functions (`momentum`, `reversal`, `realized_volatility`,
`amihud_illiquidity`) differential-test cleanly against
`analysis_v2/factors/quant_lab/{momentum,volatility}.py` with no per-symbol
adapter, because `quant_lab` is already wide-panel-native — unlike the rest
of `analysis_v2`'s `factors/` (one `FactorBase` subclass per named factor,
see `docs/migration/factor-core-plan.md` section 2.1/2.2), it is exactly
the kind of small, dependency-free, panel-in-panel-out module this batch is
meant to absorb.

Every function's axis-polymorphism (`f(panel)[col] == f(panel[col])`) is
covered in `tests/property/factors/test_construction_properties.py`,
alongside the differential and hand-computed unit tests. `docs/api-
snapshot.txt` gains the 6 new signatures; `docs/migration/catalog.yaml`
gains 6 entries under batch B25, each with a golden anchor
(`docs/versioning.md` section 5).

### Batch 24 (F1) — axis-polymorphic indicators: panel support without a parallel API

The first batch of `docs/migration/factor-core-plan.md` (the stateless
factor-core plan, decision D1). Factors are panel (date x symbol)
computations; every existing `quant_core.indicators` function was
single-series only. Rather than add a parallel panel-shaped API (doubling
the surface, and risking the two paths silently disagreeing the way
`analysis_v2`'s `compute()`/`compute_batch()` split does today, see that
plan's section 3), all 58 public `indicators` functions now accept a wide
(date x symbol) `pd.DataFrame` wherever they previously required a
`pd.Series` — same function, same code path, column-independent by
construction: `f(panel)[col] == f(panel[col])` for every column. That
invariant is now a standing test,
`tests/property/indicators/test_axis_polymorphism.py`, run against all 58
functions (2 seeds each) plus a coverage guard that fails if a future
indicator is added without an entry there. A new `panel_ohlc_factory`
fixture in `tests/conftest.py` builds the multi-symbol OHLCV panels it
uses.

**Interface change, not a numerical-semantics one, for every existing
Series caller** (docs/versioning.md section 2): 39 of the 58 functions
needed no logic change at all — `.rolling()`, `.ewm()`, elementwise
arithmetic, `.where()`, `.shift()` and `.rolling().apply(..., raw=True)`
already operate per column on a DataFrame — only their type annotations
widened from `pd.Series` to the new `quant_core._typing.Panel` alias
(`pd.Series | pd.DataFrame`). Every unit, property, golden and (against a
real `analysis_v2` checkout) differential test that existed before this
batch still passes unmodified, confirming the Series path is untouched.
Per the versioning table this is still recorded as an interface change
(a required parameter's accepted type changed) rather than a patch, since
the table's "implementation-only, patch" row is reserved for changes with
no observable difference in what a caller may legally pass in.

**A new internal module, `quant_core/_panel.py`**, collects the handful of
spots pandas does not already generalize on its own: wrapping a raw
ndarray computed via `.to_numpy()` back into the caller's shape
(`wrap_like`), a constant-filled result matching a panel's shape
(`full_like`), a 0..n-1 row-position panel for functions like `bars_since`
that need to compare row indices (`row_positions_like`), elementwise
max/min across several inputs that ignore NaN unless every argument is
NaN at that position (`elementwise_max`/`elementwise_min` — this is *not*
`np.maximum`/`np.minimum`, which propagate NaN, and *not*
`pd.concat(..., axis=1).max(axis=1)`, which is what the source functions
actually used and which silently flattens a DataFrame argument's columns
together instead of comparing panels position-wise), and broadcasting a
per-column boolean reduction like `close.isna().all()` back across every
row (`broadcast_column_reduction`). `_validate.py` gains
`require_series_or_dataframe` and `require_aligned` — the latter is new
safety net, not a widened existing check: nothing previously verified
that e.g. `mfi`'s four Series arguments shared an index before combining
them, and every multi-argument indicator now calls it.

**19 of the 58 needed a real rewrite** because they used `.iloc[i]` scalar
indexing, an explicit Python loop, or a 1-d-only `np.diff`/`np.cumsum`
call:

- `moving.kama` and `trend.sar`'s row-by-row recursions now run as one
  vectorized step per row over `(n_rows, n_symbols)` arrays instead of a
  Python call per symbol (a bare Series is treated as a single-column
  panel and squeezed back at the end). Both were checked element-for-
  element against the prior scalar implementation on random synthetic
  data before being adopted, in addition to the existing unit/golden/
  differential suites passing unmodified.
- `ts_ops.bars_since` and `ts_ops.bars_since_count` were rewritten as
  pandas method chains (`.where()`/`.ffill()`/`.cumsum()`) instead of a
  `np.maximum.accumulate` 1-d-only trick and an explicit Python loop,
  respectively — both naturally column-independent, and faster even on
  the single-series path.
- `candle.upper_shadow_ratio`/`lower_shadow_ratio` and
  `volatility.true_range` used `pd.concat([...], axis=1).max(axis=1)` to
  take an elementwise max/min of two or three *inputs* — meaningless once
  more than one of those inputs can itself be a multi-column panel. These
  now use `elementwise_max`/`elementwise_min` from `_panel.py` above.
- `macd`, `rsi`, `kdj`, `wr`, `roc`, `adx` and `ma_multi_align` each built
  their result via `pd.Series(np.where(...), index=...)` or
  `pd.Series(value, index=...)`, which is wrong-shaped for a DataFrame
  input; they now use `wrap_like`/`full_like`.
- `volatility.parkinson_volatility`/`garman_klass_volatility`/
  `rogers_satchell_volatility` validated `(high < low).any()` as a plain
  Python `if` — for a DataFrame this raises `ValueError: The truth value
  of a Series is ambiguous` instead of checking anything, since `.any()`
  without an axis reduces to one bool per column, not one bool overall.
  Now `_panel.reduce_any`.

**One narrow, deliberate numerical-semantics change**, inside that last
group: `volume.obv` previously checked `close.isna().all() or
volume.isna().all()` (returning an all-NaN Series with no validation at
all) *before* checking `(volume < 0).any()` (raising `ValueError`) — so an
input with `close` entirely NaN and `volume` containing a genuine negative
value silently returned all-NaN instead of raising. That ordering cannot
be preserved column-independently for a panel (a column-by-column early
return is not a vectorizable short-circuit), and the natural
NaN-propagating computation already reproduces the *return value* of the
old early return once the negative-volume check is out of the way (a
signed cumulative sum over an all-NaN column is itself all-NaN — verified
empirically, not just by construction), so the early return was dropped
and the negative-volume check now always runs first. No existing test
exercised this combination; `volume.mfi` and `volume.force_index` have the
same-looking early-return removed too, but were confirmed to have no
observable behavior difference for *any* input (`force_index`'s check
order was already negative-then-nan, so nothing changed there; `mfi` has
no negative check to reorder against, and its NaN early return is
reproduced by natural propagation for every input, not just the untested
corner case).

**Not a numerical-semantics change, despite touching the same lines**:
`elementwise_max`/`elementwise_min` use `np.fmax`/`np.fmin` rather than
`np.maximum`/`np.minimum` specifically *because* the original
`pd.concat(...).max(axis=1)` skips NaN (ignores a NaN argument unless
every argument is NaN at that position) — `np.fmax`/`fmin` reproduce that
skip-NaN behavior exactly; `np.maximum`/`np.minimum` would have silently
changed `true_range`'s and the two candle shadow-ratio functions' output
on every row where `close.shift(1)` (or `open_`/`close`) is NaN, which the
existing golden/differential suite caught immediately during development.

No public function was added, renamed, or removed — `docs/api-snapshot.txt`
changes only in the 58 widened parameter/return-type annotations (recorded
in the same commit, as this section's own rule requires), and
`docs/migration/catalog.yaml`'s 222 entries are unaffected.

### Batch 23 — first real consumer for B18/B19: an A-share ledger backtest, and what it found

Batch 18 admitted `signals`, `market_rules`, `accounting` and `backtest` as
an explicit, acknowledged exception to ADR-0004's two-real-consumer rule:
they are Tier 2 (semantic-convention) modules whose conventions were
chosen from reading two source implementations rather than from a
consumer actually depending on them. That exception is now partly
discharged. `investment-platform`'s `research/01_stock_reversal_tplus1`
is a complete A-share daily strategy — point-in-time data, target
weights, and *two* execution paths: an idealized
`backtest_weights` path and an event-driven ledger that replays every
session through `fold_events` + `accounting` + `market_rules`, with
T+1 settlement, 100-share lots, board-specific price limits, suspension,
dividends, splits, ST designation and a delisting. The two paths are
reconciled with `reconcile_vectorized_and_event_results`.

`docs/migration/catalog.yaml` now records `investment-platform` as a
consumer of 25 functions, and CI's `full-oracle` job checks that claim
against a real checkout (check C) the same way it already checks source
paths — a consumer entry nobody verifies is worth no more than the
Tier 2 exception it is meant to retire.

**Ten conventions the consumer confirms** (recorded in that project's
README, not repeated here): T+N over a trading calendar; the
parameterized seal tolerance; keeping price-limit percentages *out* of
core (a single A-share universe mixes 10%, 20% and 5% limits, so any
built-in default would be wrong); average-cost basis; split
cost-conservation; `portfolio_equity` raising on a missing price (this
contract caught a real bug in the consumer — a position taken in a stock
that delisted the next day); `fold_events` having no financial semantics
of its own; `backtest_weights`' `lag`; `hold_signal`'s
entry-is-a-no-op-while-held rule; and `top_k_signal`'s `ties="first"`.

**Four findings for core.** No behaviour is changed in this batch — these
are Tier 2 semantics, so they are reported for a decision rather than
quietly altered:

1. `market_rules.settlement.sellable_quantity` raises at the calendar
   edge instead of answering. It computes a T+N settlement date for
   *every* lot including one bought today; when `as_of` is the last
   session in `sessions`, `settlement_date` cannot walk forward and
   raises `ValueError` — but "today's lot is not sellable yet" is the
   most common correct answer. The consumer works around it by padding
   the calendar it hands core by ten sessions, which is a caller
   compensating for core. Suggested: treat a lot whose settlement date
   falls past the end of `sessions` as unsettled (contributing 0), and
   keep the exception for a `trade_date` that is genuinely not a session.
2. `accounting.apply_dividend` has no `fee` parameter, though
   `apply_fill` does. A-share dividend withholding depends on the holding
   period (20% under a month, 10% under a year, 0% beyond), so the
   consumer has to construct a replacement `AccountState` by hand to
   deduct it — going around the transition function and getting no
   `LedgerEntry` for the deduction. Suggested: a `withholding` parameter,
   or a general `apply_cash_adjustment`.
3. `accounting.apply_dividend` reports the whole cash dividend as
   `realized_pnl`. On the ex-date the price gaps down by roughly the
   dividend, so unrealized P&L falls by the same amount; booking the full
   dividend as realized while leaving `avg_cost` untouched makes
   "realized + unrealized" read as a windfall plus a loss. The consumer
   therefore does not use the dividend event's `realized_pnl` at all.
   Suggested: either document the consequence explicitly, or book
   `realized_pnl=0.0` and treat a dividend as income rather than a
   realized capital gain.
4. `market_rules.tradability`'s first parameter is named `close`, but its
   semantics are "the reference price being judged" — the consumer trades
   at the open and therefore passes `open` into a parameter called
   `close` on every call. Suggested: rename to `price` (a pure signature
   change, which `docs/api-snapshot.txt` would record as one).

One non-defect worth recording: `backtest_weights`' cost model cannot
express a per-order minimum commission, because it receives only
per-period turnover and not an order count. That is inherent to the
vectorized abstraction and should not be "fixed" — but it does mean the
idealized path systematically understates costs for a small account,
which is one of the reasons the consumer runs a second path at all.

### Batch 22 — golden coverage becomes a measured, gated fact; API signature snapshot

`docs/versioning.md` section 5 has promised "每个公共数值函数至少一个锚点"
since B0. Nothing checked it, and nothing could: anchor names are
free-form strings (`indicators.ma`, `evaluation.ann_ret_geo`) with no
mechanical relationship to function names, so the only visible numbers
were "about 100 anchor files" against "222 public functions" — a ratio,
not a coverage map. This batch replaces the promise with a measurement,
then gates the measurement. It adds no public functions and changes no
existing numerical semantics.

(Naming note: the Batch 20 entry below documents fixes that
`backtest/vectorized.py` and `tests/unit/backtest/test_vectorized.py`
refer to in prose as "B21". That off-by-one predates this batch; this one
is numbered 22 so it collides with neither name.)

1. **The coverage map is derived from the test run, not maintained by
   hand.** `tests/golden/_coverage.py` records, per golden test, which
   public `quant_core` functions the *test body itself* called and which
   anchors `assert_golden` froze immediately after, then attributes each
   run of calls to the run of anchors that follows it. Calls made from
   inside another `quant_core` function are deliberately not recorded: a
   helper being reached through `backtest_weights` is not evidence that
   the helper's own output is frozen anywhere. Multi-output functions
   work naturally (`macd` → dif/dea/hist). Active only when
   `QUANT_CORE_GOLDEN_COVERAGE` names an output file, so the normal test
   run carries no profiler overhead.
2. **The measured answer was 123 of 222.** The 99 uncovered functions
   were not a random tail: they included *every* public function in
   `signals`, `accounting`, `market_rules` and `backtest` (all of B18),
   plus `timeseries.universe`'s corporate-action helpers
   (`adjust_for_splits`, `adjust_for_dividends`, `delisting_return`) —
   that is, precisely the Tier 2 semantic-convention modules where a
   silent change is hardest to notice and there is no textbook to fall
   back on. All 99 now have anchors, with fixtures chosen to make the
   documented convention visible in the frozen value rather than to
   exercise a happy path: `hold_signal`'s exit-beats-entry priority,
   `top_k_signal`'s `ties="first"` guarantee, `market_rules`' tolerance
   band and its "NaN threshold means cannot-evaluate, not blocked" rule,
   `accounting`'s full open→add→dividend→split→partial-close→flip path.
   Coverage is 222 of 222.
3. **Two existing anchors were frozen over degenerate values and could
   never have failed.** `indicators.bars_since` used `series_factory(...)
   > 0` as its condition — synthetic prices are positive at every bar, so
   the condition was constantly true and the anchor was a column of
   zeros. `indicators.cross` compared two independent random walks that
   happened never to cross in 60 bars, freezing an all-False series. Both
   fixtures now use a series against its own moving average. The anchor
   *files* changed (new inputs, new digest), but no function's behaviour
   did. Separately, `evaluation.legacy_treynor`'s new anchor initially
   froze `0.0` because the fixture's beta was negative and the function
   short-circuits on `beta <= 0`; the fixture now makes the strategy
   genuinely correlated with the benchmark, so the anchor pins the
   formula the function exists to preserve rather than its guard clause.
4. **`docs/migration/catalog.yaml` gains a `golden` field** (one or more
   anchor names per entry), generated from the coverage map. Like every
   other field in that file it is checked, not trusted:
   `scripts/check_catalog.py` grows two checks. **D** (always runs, needs
   only this checkout) requires every entry to name at least one anchor,
   every anchor to have a frozen file, every frozen file to be claimed by
   some entry, and no frozen value to be degenerate — all-NaN, or a
   multi-element result whose every element is identical. **E** (needs
   `--golden-manifest`) requires the declared map to *equal* the one
   observed while the tests ran, so the declaration cannot drift away
   from the fact. Two explicit, documented exemptions live in the script:
   `UNOWNED_ANCHORS` (anchors over `evaluation._stats`, a private helper
   with no public owner) and `CONSTANT_ANCHOR_OK` (`portfolio.equal_weight`
   is 1/n in every slot by construction).
5. **`docs/api-snapshot.txt` freezes the public signature surface** — 234
   lines covering every public function's parameters, defaults,
   keyword-only boundary and return annotation, plus each package's
   `__all__`. Golden anchors catch changed *numbers* and CHANGELOG
   entries catch changed *semantics*; neither notices a renamed parameter,
   a flipped default, or a name quietly dropped from an export list, all
   of which break a business repository that calls quant_core by keyword
   instead of copying it. Generated from the AST, so it needs no imports
   and cannot be fooled by a decorator that rewrites `__signature__`.
   `python scripts/check_api_snapshot.py --update` regenerates it; the
   update must share a commit with its CHANGELOG entry.
6. **CI.** The `core` job gains the API-snapshot check. Golden coverage
   gets its own `golden-coverage` job because the map is only complete if
   no golden test was skipped, and `core` deliberately never installs
   cvxpy (it proves the zero-dependency import path), which would skip the
   solver-backed portfolio anchors and make check E report them as
   unobserved.

### Batch 20 — hardening: boundary-condition bugs across signals/accounting/timeseries/portfolio/backtest, plus an end-to-end pipeline test

A user audit of Batches 18-19's output found eight substantive defects by
exercising boundary conditions no existing unit test covered, and asked
for all of them fixed. No new public functions were added; every change
here is a correctness fix, a validation addition, or a test to an
already-admitted function.

1. **`backtest.vectorized.rebalance_backtest` had two real bugs.** A
   resampled rebalance label (e.g. a calendar month-end from `"ME"`) that
   isn't itself a trading day (a weekend) was reindexed straight onto
   `prices.index` and silently dropped, leaving the *old* target in
   effect until the next label that happened to land on a trading day --
   concretely, a target set effective "2024-08-31" (Saturday) would not
   take effect until October if September's label also missed a trading
   day, missing whatever rally the new target was meant to capture in
   between. Separately, the function's docstring claimed "held with
   drift" but the implementation fed the same constant target weight
   into `backtest_weights` every day of the holding period, which is
   daily re-rebalancing to that target, not drift -- a winning asset's
   weight never actually grew between rebalances. Both fixed: the label
   is folded into the union of `prices.index` and the rebalance
   schedule's own index before forward-filling (so it still carries onto
   the next real trading day instead of being lost), and the function
   now tracks each asset's cumulative growth since its own rebalance
   point to compute the weight *actually* held each day (constant only
   at the moment of rebalancing, drifting afterward); turnover is
   recomputed against that drifted weight (not a naive day-over-day diff,
   which would count passive drift as a trade) and is now correctly
   nonzero when a periodic schedule reasserts a numerically identical
   target after the position has drifted away from it.
2. **`signals.holding.hold_signal` turned a missing observation into a
   phantom entry.** `entries.to_numpy(dtype=bool)` relies on
   `bool(float("nan"))`, which is `True` in Python/NumPy -- `[NaN,
   False]` produced `[True, True]` instead of treating the missing value
   as "no event". Fixed by `.fillna(False)` before the cast, on both
   `entries` and `exits`.
3. **`signals.ranking.long_short_quantiles` collapsed a 50/50 long/short
   split to all-short under ties.** When the long and short cutoffs
   coincide (a degenerate/tied score distribution), a score can satisfy
   both the `>=` long condition and the `<=` short condition; applying
   the two `.where()` calls sequentially let the short assignment
   silently overwrite every long one. Fixed by computing both boolean
   masks first and assigning `0.0` (neutral) wherever they overlap --
   there is no real separation in tied data, so no side should be
   fabricated.
4. **`AlphaOutput` had no validation and wasn't importable from
   `quant_core.signals`.** A caller could construct one with
   `direction=7`, negative `horizon`, out-of-range `confidence`, or
   `valid_until` before `known_at`, and only discover the problem (if at
   all) deep inside whatever function later consumed it -- and even then
   had to reach into the private `quant_core._results` module to build
   one at all, since it was never re-exported from the public
   `quant_core.signals` package it conceptually belongs to. Fixed:
   validation moved to `AlphaOutput.__post_init__` (fails at
   construction, once, rather than being re-checked -- or not -- by
   every consumer), and `AlphaOutput` is now in `quant_core.signals.__all__`.
   `combine_alpha_outputs`'s now-redundant confidence check was removed
   (the invariant is guaranteed by construction).
5. **`accounting.ledger.apply_fill` accepted a negative price and a
   negative fee.** `Fill("AAA", 1, -10)` with `fee=-5` increased cash by
   buying stock, since `cash_delta = -quantity*price - fee` treats a
   negative price as free money and a negative fee as a rebate. Fixed:
   `Fill.price` is validated positive at construction (`accounting.types`),
   and `apply_fill` rejects a negative `fee`.
6. **`timeseries.universe.adjust_for_splits` divided by a zero split
   ratio.** A `0.0` ratio in the `splits` dict produced `inf` (division
   by zero) rather than being rejected; a negative ratio would have
   flipped the adjusted price's sign. Fixed: every ratio is validated
   positive before any division.
7. **`portfolio.scaling.volatility_target_weights` could flip every
   weight's sign.** `scale = min(scale, max_leverage)` with a *negative*
   `max_leverage` floors `scale` below zero (since the unconstrained
   `scale` is always positive), silently turning a long portfolio short.
   Fixed: `max_leverage` is validated positive when given.
8. **No test exercised the full pipeline end to end.** Added
   `tests/integration/test_end_to_end_pipeline.py`, chaining PIT universe
   -> Alpha (`AlphaOutput` + `combine_alpha_outputs`) -> Signal
   (`long_short_quantiles`) -> Weight (`zscore_weights`) -> Market Rule
   (`is_buyable`, blocking a limit-up entry) -> Fill (`fill_at_price`) ->
   Accounting (`apply_fill`) -> Backtest -> Attribution
   (`brinson_attribution`) on one small, deterministic, hand-followable
   scenario. Unlike the unit suite, it does not re-verify each stage's
   own formula (each already has hand-computed unit tests) -- its point
   is the two things no single-function test can check: that a
   vectorized backtest and a fill-by-fill event/accounting backtest of
   the *same* realized weight path agree on NAV to floating-point
   tolerance (built from disjoint code paths, so agreement is real
   evidence the two ways of computing "what holding this weight path
   means in dollars" are consistent), and that the PIT-universe and
   market-rule stages visibly change the outcome rather than being
   silently bypassed by the wiring. `tests/integration` was added to the
   `core` CI job's test command alongside `tests/unit`/`tests/property`/
   `tests/golden`.

1366 unit/property/golden/integration tests (was 1345), 325 differential
tests (unchanged -- no oracle-relevant behavior changed), all green
against all three oracle repos. `ruff`/`mypy` clean. `docs/domains/10-backtest.md`
updated with the `rebalance_backtest` fix; no `catalog.yaml` changes (no
new public functions, no batch-taggable API surface change to any
existing entry's signature that check_catalog.py tracks).

**What this batch does not do**: it does not build the broader hardening
program suggested alongside the bug report (a full A-share long-only
reference strategy exercised across weekend/month-end, suspension,
limit-up/limit-down, T+1, dividend, split, and delisting scenarios,
synced against `analysis_v2`/`short-alpha-admission`/`factor-portfolio-engine`)
-- that is a substantial new-feature-building initiative in its own
right, not a fix to a found defect, and is left as a scoped follow-up
decision rather than silently absorbed here.

### Batch 19 — PIT universe/calendar, AlphaOutput contract, expected-returns/score-to-weight family, cost-aware and long-short optimization, liquidity/ADV constraints, HRP, volatility targeting, attribution

Follows up on the broader strategy-infrastructure scope Batch 18 explicitly
deferred ("point-in-time universes, an Alpha/Insight output contract,
expected-returns estimators, cost-aware/long-short portfolio optimization,
attribution"), raised by the user as an unsolicited strategic gap analysis
against a P0/P1/P2 priority list. The user's final instruction was to
implement every item from that list not yet touched, with no further
prioritization needed, keeping the already-completed `hold_signal`/
`debounce_signal` conflict-resolution rules from Batch 18 unchanged.

**`quant_core.timeseries`** (new): `calendar.shift_sessions` (shift a date
by N trading sessions against a caller-supplied session calendar via
`np.searchsorted`; raises rather than silently clamping on an
out-of-calendar date or shift) and `universe.dynamic_universe_mask`/
`adjust_for_splits`/`adjust_for_dividends`/`delisting_return` (point-in-time
membership, backward corporate-action price adjustment, and an explicit,
no-default delisting-return assumption rather than silently zeroing a
delisted symbol's final-period return).

**`quant_core.signals.alpha`** (new): `AlphaOutput` (new frozen dataclass in
`_results.py` -- LEAN Algorithm Framework style: score, direction, horizon,
confidence, known_at, valid_until) and `combine_alpha_outputs`
(confidence-weighted score averaging). A Tier 2 exception under the same
Batch 18 user-directed admission as the rest of `quant_core.signals` -- the
weighting convention is a business choice.

**`quant_core.portfolio.expected_returns`** (new): `historical_mean_return`,
`ewma_expected_return`, `black_litterman_posterior` (standard closed-form
posterior, verified against the textbook matrix identity and the
no-views-reduces-to-prior degenerate case). `periods_per_year`/`halflife`/
`tau`/`views_uncertainty` all have no default (docs/versioning.md section 7).

**`quant_core.portfolio.scoring`** (new): `rank_weights`, `zscore_weights`,
`softmax_weights` -- three explicitly named score-to-weight conventions,
*not* one vague `score_weights` default, directly per the user's explicit
warning against providing an ambiguous single formula.

**`quant_core.portfolio.hrp`** (new): `hierarchical_risk_parity_weights`
(Lopez de Prado 2016) -- pure-NumPy single-linkage clustering (no scipy
runtime dependency, so it stays usable without the `solver`/`oracle`
extras) plus quasi-diagonalization and top-down recursive bisection.
Differential-tested against `scipy.cluster.hierarchy`'s single-linkage +
dendrogram leaf order across randomized cases; identical every time.

**`quant_core.portfolio.scaling`** (new): `volatility_target_weights` --
post-hoc uniform leverage/de-leverage of an already-solved weight vector to
hit a volatility target, without re-solving; raises rather than silently
producing infinite leverage from exactly-zero current volatility.

**`quant_core.portfolio.optimization`** (extended): `minimum_variance_weights`,
`mean_variance_weights`, `maximum_sharpe_weights`, and
`tracking_error_weights` all gained `exposure_matrix`/`exposure_bounds`
(continuous per-factor exposure bounds -- beta, style loadings -- via the
same `_extra_constraints` mechanism as `group_membership`/`turnover_limit`)
and `max_weights` (a per-asset liquidity/ADV cap on `|w|`, standalone since
it has no paired counterpart). `mean_variance_weights` additionally gained
`turnover_penalty` (a soft cost-in-the-objective alternative/complement to
the hard `turnover_limit` cap, requiring only `previous_weights` alongside
it) -- this is the "cost-aware optimization" item from the user's list.
Long-short was already expressible via a negative `weight_bounds` lower
bound (Batch 17); this batch's docstrings call that out explicitly rather
than adding a redundant separate flag.

**`quant_core.execution.liquidity`** (new): `max_participation_weights` --
per-asset weight cap implied by a participation-rate budget
(`max_participation * adv / aum`), feeding directly into the optimizers'
new `max_weights` parameter. `max_participation` has no default.

**`quant_core.attribution`** (new package): `brinson.brinson_attribution`
(Brinson-Hood-Beebower allocation/selection/interaction decomposition) and
`factor.factor_return_attribution` (time-series OLS factor-return
attribution, solved via `np.linalg.lstsq` rather than a statsmodels
dependency -- the same treatment already given to
`evaluation.benchmark.alpha_beta`). Both Tier 1 under ADR-0006: deterministic
formulas ported from `analysis_v2/backtesting/attribution.py` and
differential-tested against it directly (not a Tier 2 exception like
signals/accounting/market_rules/backtest -- an independent oracle already
existed). `factor_return_attribution` does not reproduce the source's
`_MIN_OBS_FOR_REGRESSION=20` threshold or its all-zero-on-failure fallback
(docs/versioning.md section 7); an underdetermined regression raises
instead.

Added 17 new public functions to `docs/migration/catalog.yaml` (222 entries
total; `minimum_variance_weights`/`mean_variance_weights`/
`maximum_sharpe_weights`/`tracking_error_weights`'s existing entries'
notes updated in place for their new parameters, not re-counted as new
entries). 1345 unit/property/golden tests (was 1257), 325 differential
tests (was 304, +6 for the new attribution oracle comparisons), all green.
`ruff`/`mypy` clean.

**What this batch does not do**: it does not implement a full multi-strategy
capital-allocation module or a separate benchmark-relative "active risk"
function beyond what `tracking_error_weights`/`risk.exposure.tracking_error`
already provide (assessed as already covered, not duplicated); it does not
add new capacity or stability/robustness-diagnostics functions beyond the
existing `execution.cost.estimate_capacity` and
`evaluation.significance`/`evaluation.resampling` (same reasoning); and it
does not touch `hold_signal`/`debounce_signal`'s conflict-resolution rules,
per the user's explicit instruction to keep Batch 18's version as-is.

### Batch 18 — signals, market_rules, accounting, backtest: all 11 candidate module directories now have public functions

Before this batch, 4 of the 11 module directories docs/architecture.md's
candidate map names (`signals`, `accounting`, `market_rules`, `backtest`)
had no source at all -- not an oversight, but ADR-0004/ADR-0006's
explicit Tier 2 gate: semantic conventions (no single mathematically
correct answer) need two real business consumers before admission, and
none of these four had any.

**This batch is an explicit, user-directed exception to that gate, not a
change to it.** Asked directly whether to (a) wait for real consumers,
(b) pick conventions unilaterally, or (c) narrow scope, the user chose
"我自己拍板写出来" (pick the conventions myself) for `accounting`/
`backtest`, and separately asked to attempt adding `jk2bt` repository
access for `market_rules`'s three-way oracle comparison. ADR-0004/0006
remain the default policy for any *future* semantic addition; this batch
does not revise them. Every provisional choice below is called out in its
own function's docstring (searchable for "provisional" / "explicit
exception" / "user-directed"), specifically so a real consumer showing up
later reads as "go verify this," not as silent, unquestioned truth.

**`quant_core.signals`** (new): `cross_above`/`cross_below` (thin wrappers
over the already-Tier-1 `indicators.ts_ops.cross`, no new convention),
`threshold_signal` (nan_policy has only `propagate`/`raise`, not this
package's usual `omit`, since dropping rows would break index alignment
for a same-shape transform), `top_k_signal` (`ties="first"` default,
*not* this package's usual `"average"`, because average-rank ties can't
guarantee exactly k members are selected -- see the function's own
rationale), `long_short_quantiles`, `hold_signal` (the genuinely
undetermined one: no exit/no periods holds forever, reentry-while-held is
a no-op, exit beats a simultaneous entry -- three separate provisional
calls), `debounce_signal`, `combine_signals` (`"vote"`/`"mean"`, equal
default weights).

**`quant_core.market_rules`** (new): `is_buyable`/`is_sellable`/
`tradable_mask` (`tradability.py` -- takes a limit *price* as a bar field,
never infers one from a percentage, per ADR-0005's own explicit
exclusion; verified against `short-alpha-admission/execution/
accounting.py::_exit_tradable` exactly, both hand-picked and 250
randomized cases, all passing -- see
`tests/differential/market_rules/test_tradability_vs_short_alpha_admission.py`).
ADR-0005 names three oracle implementations
(`analysis_v2`, `short-alpha-admission`, `jk2bt`); `analysis_v2/
indicators/price_limit.py` takes a percentage rather than a limit price,
so it is not a comparable oracle for this function's input shape
regardless of consumer evidence; `jk2bt` was checked directly (cloned,
not assumed) and found to be a public but **completely empty** GitHub
repository -- no commits at all. Two of three real oracles compared, one
confirmed unavailable, documented in `tradability.py`'s module docstring
rather than silently worked around. Also new: `settlement_date`/
`sellable_quantity` (T+N calendar arithmetic over a caller-supplied
session calendar), `meets_minimum`, `in_session`/`session_of`.
`round_to_lot` is a re-export of `execution.sizing.round_lots` (same
rounding math, different semantic name per docs/domains/11-market-rules.md's
own note that the two "实现可共享").

**`quant_core.accounting`** (new): `apply_fill`/`apply_dividend`/
`apply_split`/`realized_pnl` (`ledger.py`, pure state transitions) and
`unrealized_pnl`/`mark_to_market`/`portfolio_equity` (`valuation.py`,
read-only queries). Three real choices among several docs/domains/09-
accounting.md explicitly left open, documented in `accounting/types.py`'s
module docstring: **average-cost costing** (not FIFO -- simpler, one
running average per position, no per-lot queue; FIFO remains a
legitimate alternative this module doesn't provide), **plain `float`**
(matching every other numeric type in this package; no `Decimal`
anywhere in quant_core), and **signed `quantity`** for position direction
(positive = long, negative = short, no separate side field). `apply_fill`
handles opening, adding, reducing, exact-closing, and flipping a position
through zero, realizing P&L on whatever portion of an opposite-direction
existing position a fill closes. `AccountState.positions` is a
`MappingProxyType` so accidental in-place mutation raises immediately.
Conservation identities (cash delta matches old-to-new cash exactly; a
split conserves `quantity * avg_cost` and, separately, `quantity * price`
at any price) verified as properties, not just examples.

**`quant_core.backtest`** (new): `fold_events` (a generic left-fold with
zero financial semantics -- pure combinator, no provisional choice to
make) and `compare_paths`/`reconcile_vectorized_and_event_results`
(alignment/comparison utilities, also convention-free). `backtest_weights`
(shifts weights by `lag` periods, default `1`, before applying to
returns -- no look-ahead by default; turnover uses the same one-way
`sum(|delta|)/2` convention as `evaluation.performance.turnover`,
*including* that function's choice to treat the first period's turnover
as undefined (0), not a diff from an assumed all-cash start) and
`rebalance_backtest` (resamples sparse `target_weights` to `frequency`,
forward-fills, delegates to `backtest_weights` with `lag=0` since the
forward-fill already encodes "currently held").

**CI**: `full-oracle` job now also checks out `short-alpha-admission` as
an oracle (gated on a new `SHORT_ALPHA_ADMISSION_CHECKOUT_TOKEN` repo
secret, same secret-name-never-in-an-`if:`-directly pattern as the
existing `analysis_v2` checkout) so the new market_rules differential
test can run for real in CI; the "fail if any oracle test still skipped"
check now only fires when *every* known oracle token is present, so a
repo with only `ANALYSIS_V2_CHECKOUT_TOKEN` configured doesn't spuriously
fail over the (expected, not-yet-configured) short-alpha-admission gap.

Added 28 new public functions to `docs/migration/catalog.yaml` (205
entries total; `check_catalog.py --require source consumers` clean).
1257 unit/property/golden tests (was 1084), 304 differential tests (was
288, +16 for the new market_rules oracle comparison), all green, 0
skipped with all four oracle repos (`analysis_v2`, `factor-portfolio-engine`,
`short-alpha-admission`, and now `jk2bt`'s absence confirmed rather than
assumed) available. `ruff`/`mypy` clean across all 62 source files.

**What this batch does not do**: it does not add real consumers for any
of these four modules (none exist yet -- that is the whole point of the
exception being explicit), it does not implement FIFO costing or
Decimal-precision accounting as alternatives, and it does not attempt
the broader strategy-infrastructure scope (point-in-time universes,
an Alpha/Insight output contract, expected-returns estimators,
cost-aware/long-short portfolio optimization, attribution) raised in the
same conversation as a follow-on question -- that is new, unscoped work
requiring its own prioritization discussion, not something this batch
silently absorbed.

### Batch 17 (continued) — remaining Tier 1 candidates across risk, portfolio, execution, evaluation

Closes out essentially every remaining Tier 1 (ADR-0006: deterministic,
independent-oracle-verifiable, no consumer needed) candidate named in
docs/domains/06-risk.md, 07-portfolio.md and 08-execution.md, plus one
from evaluation. 16 new public functions, all with unit + property tests
and (where a genuine independent oracle exists) golden anchors and
differential tests. `docs/domains/06/07/08-*.md` updated in place to
mark each candidate signature as implemented (or explain why not).

**`quant_core.risk.exposure`** (new module): `historical_var`,
`historical_cvar` (empirical VaR/CVaR as a positive loss magnitude;
`level` keeps a default of `0.95` since it's a statistical-convention
default like alpha=0.05, not a business one -- see docstrings),
`factor_exposure` (`weights @ exposures`), `tracking_error` (ex-ante,
risk-model tracking error from a covariance matrix -- distinct from
`evaluation.benchmark.information_ratio`'s ex-post realized-return-series
tracking error; same name, different question, both kept), `stress_pnl`
and `scenario_returns` (linear scenario/factor-shock projection).
VaR/CVaR verified by Monte Carlo convergence to the closed-form analytic
VaR/CVaR of a known normal distribution (scipy.stats.norm) -- no repo has
these as standalone functions to diff against.

**`quant_core.portfolio.optimization`**: two new solvers,
`maximum_sharpe_weights` (the Cornuejols & Tutuncu 2007 SOCP change-of-
variables reformulation of the non-convex Sharpe-ratio objective; `objective_value`
reports the realized Sharpe, not the SOCP's own y-space objective) and
`tracking_error_weights` (mean-variance applied to the active weight
`w - benchmark_weights`). Both are new code (analysis_v2 has neither).
`minimum_variance_weights`, `mean_variance_weights`, and the two new
solvers all gained matching optional keyword-pairs: `group_membership`/
`group_bounds` (per-group exposure bounds) and `previous_weights`/
`turnover_limit` (one-way turnover cap, same `sum(|delta|)/2` convention
as `evaluation.performance.turnover`) -- each pair required together, a
shared private `_extra_constraints` helper builds the cvxpy constraints
for all four. `risk_budget_weights` does not gain these: its coordinate-
descent solver has no general extra-linear-constraint mechanism the way
a QP solver does.

**`quant_core.portfolio.diagnostics`** (new module): `validate_weights`,
the "约束残差" (constraint residual) diagnostic docs/domains/07-portfolio.md
calls for -- works on any weights vector, not just this package's own
solver output, since it's a standalone post-hoc check (budget residual,
bounds violation, per-group violation, turnover violation, `is_feasible`).

**`quant_core.execution.sizing`** (new module): the "目标到交易" family
docs/domains/08-execution.md named but B14 didn't implement --
`target_quantities`, `trade_deltas`, `round_lots` (three explicit
methods; `"toward_zero"` is the default because it can never cause a
trade larger than the unrounded target, unlike `"nearest"`), and
`filter_minimum_notional` (`minimum` has no default -- the algorithm is
Tier 1, the threshold is a broker/exchange convention, per ADR-0006's
formula-vs-value split).

**`quant_core.execution.fills`** (new module): `fill_at_price` and
`participation_fill`, a deliberately narrowed reading of
docs/domains/08-execution.md's own reference signatures. That doc's
preamble warns order type, side, bid/ask/OHLC, and partial-fill semantics
are all unresolved -- rather than guess, both functions take plain signed
floats (no `Order` object) and `participation_fill` takes `bar_volume`
directly rather than an OHLCV bar, so it carries no "which price field"
ambiguity at all. `fill_at_price` returns a new `FillResult` (filled
quantity + notional); price does not affect the clamp itself but is
validated and used to compute notional -- a real, non-decorative use of
the parameter given the module's no-price-band-logic scope.

**`quant_core.evaluation.resampling.permutation_test_mean`**: a sign-flip
permutation test for a sample mean of zero -- the "置换检验" ADR-0006
names alongside block bootstrap. analysis_v2 has one
(`anti_overfit.py::_placebo_permutation`), but it's embedded in a
specific cross-sectional-factor-panel workflow (per-date IC recomputation
via `scipy.stats.spearmanr`), not extractable as a standalone function --
this is a from-the-textbook implementation instead, differentially
checked against `scipy.stats.permutation_test(permutation_type="samples")`
directly (an exact-match check, not a convergence one, since both sample
the same sign-flip space).

**Not done, and deliberately not attempted this batch**: `score_weights`
(docs/domains/07-portfolio.md's direct-allocation candidate) -- mapping
scores to weights (proportional? rank-based? softmax?) has enough
business-convention flavor that it didn't feel safe to pick one
unilaterally; left open, noted in 07-portfolio.md. `market_rules`
(ADR-0005) is unstarted: its own pre-conditions require a three-way
differential comparison against `analysis_v2`, `short-alpha-admission`,
and `jk2bt`, and `jk2bt` is not among the repositories this session has
access to. `signals`, `accounting`, and `backtest` remain untouched --
Tier 2 under ADR-0004/0006, gated on two real consumers each, not a
gap to fill unilaterally.

177 catalog.yaml entries (`check_catalog.py --require source consumers`
clean); 1084 unit/property/golden tests (up from 915), 288 differential
tests (up from 267), all passing, 0 skipped with all three oracle repos
available.

Three new public functions in a new module, `quant_core.portfolio.optimization`:
`minimum_variance_weights`, `mean_variance_weights`, `risk_budget_weights`.
These are exactly the three allocations `portfolio/weights.py`'s module
docstring named as deliberately deferred out of Batch 6 ("Solver-based
allocations ... are deliberately not ported in this batch"), and the
first item on docs/roadmap.md's B17 priority list.

`minimum_variance_weights` and `mean_variance_weights` are long-only
convex QPs solved via the optional `solver` extra (cvxpy, already
declared in `pyproject.toml` but unused until now); without that extra
they raise `NumericalError` naming it, never silently falling back to
equal weights (docs/migration/technical-spec.md section 2's explicit
rule). cvxpy is imported lazily inside each function body so importing
`quant_core` itself still never touches it -- the dependency-leak probe
stays clean. `risk_budget_weights` (equal risk contribution when
`budgets=None`) needs no such dependency: it solves Spinu's convex
reformulation by cyclical coordinate descent (Roncalli & Weisang 2012;
Griveau-Billiotte 2013), where each coordinate update is the positive
root of a univariate quadratic.

`risk_aversion` (mean-variance) has no default, unlike the source's
`risk_aversion: float = 1.0` -- a risk-preference choice is exactly the
kind of business-semantic constant docs/versioning.md section 7 says must
never default silently.

**No differential test against analysis_v2**, unlike most prior batches --
and this is itself the notable finding. Building the oracle comparison
surfaced that `analysis_v2/backtesting/optimization.py`'s SLSQP solver
silently under-converges on realistic daily-return covariance scales:
`risk_parity_optimization` returned `converged=True` after a single
iteration with per-asset risk contributions still ~20% apart (not
actually at parity), and `mean_variance_optimization` landed on a
materially suboptimal corner relative to this batch's cvxpy solution on
identical inputs -- both reported success while visibly failing their own
optimality condition. An oracle that reports false confidence is worse
than no oracle, so none is used here; `oracle: none` in catalog.yaml notes
why for each function. Correctness instead rests on closed-form analytic
checks (diagonal-covariance minimum-variance equals inverse-variance
weighting exactly; the unconstrained mean-variance Lagrangian solution;
equal/custom-budget risk contributions independently re-verified via the
existing, separately-tested `risk.contribution.risk_contribution`) in
`tests/unit/portfolio/test_optimization.py` and
`tests/property/portfolio/test_optimization_properties.py`, plus golden
anchors in `tests/golden/test_portfolio.py`.

Added a `run solver-dependent portfolio tests` step to the `full-oracle`
CI job (with `solver` added to its pip install) so `minimum_variance_weights`/
`mean_variance_weights` actually get exercised somewhere in CI --
`tests/unit`, `tests/property` and `tests/golden`'s cvxpy-gated tests
`importorskip("cvxpy")`, and the `core` job deliberately never installs
it (that job's whole purpose is proving the zero-dependency path works).

Added the three functions to `docs/migration/catalog.yaml` (161 entries);
`scripts/check_catalog.py --require source consumers` clean.

### CI: fix workflow being silently rejected at schedule time since B15

All three of quant-core's own CI runs on `main` and this branch had shown
`conclusion: "failure"` with **zero jobs created and zero billed compute
time** since Batch 15 -- not a test failure, GitHub rejecting the entire
workflow file before scheduling anything. `check-jsonschema
--builtin-schema vendor.github-workflows` found the file fully
schema-valid, so this was not a YAML/schema problem.

Root-caused by bisection on a disposable branch: a step-level `if:` that
references an **unconfigured** secret name directly
(`if: ${{ secrets.ANALYSIS_V2_CHECKOUT_TOKEN != '' }}`) makes GitHub
reject the whole workflow file at schedule time when that secret does not
exist as a repo secret -- confirmed by removing just that condition
(real scheduling resumed immediately) and by reproducing the identical
zero-job signature on a trivial single-step repro. Fixed by computing the
same boolean into `$GITHUB_OUTPUT` from a separate step's `run:` block
(referencing `secrets.*` inside `run:` is unaffected) and gating
subsequent steps on `steps.<id>.outputs.value == 'true'` instead of the
secret directly. The `full-oracle` job's "checkout analysis_v2 oracle"
step now uses this pattern.

This meant **no CI had genuinely executed on GitHub since Batch 15** --
every batch's verification during that period was real but entirely
local (`pytest`, `ruff`, `mypy`, `check_catalog.py` run directly, never
through the Actions pipeline). The code itself was never wrong; only the
CI plumbing was silently broken. Confirmed via the GitHub Actions API
that `main`'s post-merge run now genuinely schedules and passes both
jobs. The same `if:`-references-a-secret-directly pattern was independently
found to affect factor-portfolio-engine's and short-alpha-admission's CI
(a plain `run:`-step variant, not tied to `actions/checkout` specifically)
and fixed there the same way.

### Merge: reconcile B17 with main's independent correctness remediation

`main` received a substantial, independently-developed "Correctness and
release-readiness remediation" (see that section below) while this
branch's B15-B17 work was in flight -- both descended from the same
commit but diverged. Merged main in; git auto-merged every source and
test file cleanly (this branch's `project_psd` addition and their
`ledoit_wolf_shrinkage`/`constant_correlation_shrinkage` split sit in
different regions of the same file). Only prose files conflicted
(CHANGELOG.md, docs/roadmap.md, pyproject.toml's dependency lists) and
were resolved by keeping both sides' content.

**Running the full suite after the merge caught one real gap the
remediation left behind, not introduced by this merge**:
`tests/differential/evaluation/test_benchmark_vs_analysis_v2.py::
test_capture_ratios_matches_source` still asserted the new, corrected
`capture_ratios` matched analysis_v2 exactly -- but the remediation
deliberately changed `capture_ratios`'s down-capture formula to preserve
sign (no longer matching the source's `abs()`-on-both-sides bug), while
correctly repointing the *other* corrected functions' differential tests
to their new `legacy_*` counterparts (e.g. `legacy_alpha_beta`,
`legacy_treynor_ratio`) and evidently missing this one. Added
`legacy_capture_ratios` (the exact source formula, for historical result
reproduction, mirroring the existing `legacy_*` pattern) and repointed
the test to it; 3/3 previously-failing seeds now pass.

**Extended `docs/migration/catalog.yaml`** for the eight functions the
remediation added or re-pointed to a new oracle, none of which had
catalog entries yet (`scripts/check_catalog.py`'s check A caught all
eight immediately): `legacy_alpha_beta`, `legacy_treynor_ratio`,
`legacy_capture_ratios`, `legacy_benjamini_hochberg`,
`legacy_deflated_sharpe_significance`, `legacy_newey_west_tstat`,
`split_bootstrap_overfit_probability`, `constant_correlation_shrinkage`.
Updated the catalog entries for the functions whose *oracle* changed
underneath the same name (`alpha_beta`, `treynor_ratio`,
`capture_ratios`, `newey_west_tstat`, `deflated_sharpe_ratio`,
`benjamini_hochberg`, `probability_of_backtest_overfitting`,
`ledoit_wolf_shrinkage`) to point at their new independent oracles
(statsmodels, scipy, sklearn, or none) instead of the stale analysis_v2
reference, and to cross-reference the `legacy_*`/renamed function that
now carries the original analysis_v2-matching behavior. Extended the
catalog's `oracle` field vocabulary (`statsmodels`, `sklearn`,
`factor-portfolio-engine`) to match. Relocked `uv.lock` against the
merged `pyproject.toml`'s dependency set. Full suite after all of this:
1133 passed, 0 skipped, 0 failed with all three oracle repos
(`analysis_v2`, `factor-portfolio-engine`, `short-alpha-admission`)
available; `scripts/check_catalog.py --require source consumers` clean
at 158 entries.

### Batch 17 (started) — `project_psd`: promote and reconnect a duplicate

One new public function: `quant_core.risk.covariance.project_psd`. Not
new code -- it was `_project_psd`, private to that module since Batch 6,
used only inside `ewma_covariance`. Promoted to public API because the
identical formula (symmetrize, eigendecompose, clip eigenvalues to
`1e-12`, reconstruct) was found duplicated **twice, independently,
inside factor-portfolio-engine itself**: `packs/strategy_budget_v1/
model.py::_nearest_psd` and `packs/stock_target_v1/solver.py::
_nearest_psd`, byte-identical, with no shared source between them or
with quant-core before this. This is the first B17 (risk/portfolio)
function and follows docs/roadmap.md's priority list item "PSD 修正"
from factor-portfolio-engine.

Differentially verified against both FPE copies on 5 random seeds each,
plus a test confirming the two FPE copies already agreed with each
other exactly, in a test file that existed only long enough to prove
this (see below -- it was removed in the same batch, once reconnection
deleted both copies it compared against). `1e-12`'s default is kept
(not made a required no-default parameter like most other constants in
this package): it is a numerical-stability epsilon against
floating-point noise on an already-PSD-in-theory matrix, not a
regulatory or business convention -- see the function's own docstring
and docs/versioning.md section 7's distinction between the two.

Generalized `tests/differential/_oracles.py::require_analysis_v2_module`
into `require_module_from_env(env_var, relative_path)` so a second oracle
repo (factor-portfolio-engine, and any future one) can use the same
ancestor-package-stubbing technique without repo-specific duplication of
that logic; `require_analysis_v2_module` is now a one-line wrapper over
it. `scripts/check_catalog.py`'s `SOURCE_REPO_ENV` gained a
`factor-portfolio-engine` entry (checked against
`FACTOR_PORTFOLIO_ENGINE_PATH`) alongside `analysis_v2`.

Reconnected in factor-portfolio-engine: both `_nearest_psd` copies now
import `project_psd` instead (that repo's own commit on
`claude/quant-core-algorithms-kp0l8y`, pinned by commit SHA and relocked
with `uv lock`). Its full 206-test suite passes before and after.
`docs/migration/catalog.yaml`'s entry for `project_psd` lists
`factor-portfolio-engine` under `consumers` and `status: adopted`,
independently confirmed by `scripts/check_catalog.py --require
consumers` grepping that repo's source rather than trusting the catalog
edit -- the second entry in the catalog with a non-empty `consumers`
after short-alpha-admission's in Batch 16.

**A gotcha worth naming for future reconnections**: the reconnection
commit deleted the very two functions
`tests/differential/risk/test_covariance_vs_factor_portfolio_engine.py`
diffed `project_psd` against, since there was no third, independent
oracle for this particular algorithm (unlike every analysis_v2-sourced
function, where the source repo stays untouched and keeps serving as
the oracle after a consumer reconnects). Ran that differential suite
first (11/11 passing, all exact matches), recorded the result here and
in the golden anchor, then deleted the test file rather than leave
behind tests that could only ever skip or fail from that point forward.
When a function's *only* oracle lives in the same repo being
reconnected, the differential test's lifetime is bounded by the
reconnection itself -- the golden anchor is what has to carry the
regression guard afterward, not a lingering differential file.

### Batch 16 (started) — First real consumer: short-alpha-admission

No new public functions. `short-alpha-admission`'s `review/overlap.py`
duplicated a returns-to-NAV-to-drawdown calculation
(`_drawdown`: `nav = (1+values.fillna(0)).cumprod(); nav/nav.cummax()-1`)
that is exactly `cumulative_nav` composed with `drawdown_series.series`
(Batch 2). Pinned `quant-core @ git+https://github.com/yuping322/quant-core.git@d343350`
(this repo's Batch 15 commit) in that repo's `pyproject.toml` (no tagged
release exists yet -- tag push is outside this session's write access, so
pin by commit until one exists) and replaced `_drawdown`'s body with the
two-call composition.
Output verified unchanged against that repo's own
`test_drawdown_correlation_is_rebuilt_on_common_active_days` (which
hand-computes the same formula) and its full
manifest/output-hash/review-schema/overlap suite (89 tests, before and
after). `docs/migration/catalog.yaml`'s entries for `cumulative_nav` and
`drawdown_series` now list `short-alpha-admission` under `consumers` and
`status: adopted`; `scripts/check_catalog.py --require consumers`
independently confirms this by grepping that repo's source for the
import, not by trusting the catalog edit.

`overlap.py`'s other duplicated-looking helper, `_pair_corr` (a
length/constant-guarded Pearson correlation), was deliberately **not**
touched: quant-core has no counterpart today, and creating one now would
mean admitting a new public function on the strength of a single
consumer, one short of the two Batch 15's own catalog discipline and
ADR-0004 require. Left local; revisit once a second real caller exists.

This is the first entry in `docs/migration/catalog.yaml` where
`consumers` is not `[]` — see Batch 15's note that it started at zero
for all 149 functions.

### Batch 15 — Close out B0-B14 as a dependable product (infra, no new API)

No new public functions. This batch turns the already-migrated B0–B14
surface (149 public functions) into something a business repo can actually
depend on, per docs/migration/plan.md's "把已经完成的能力变成唯一实现" framing.

**CI was not actually protecting anything.** The `differential` job never
set `ANALYSIS_V2_PATH`, so all ~245 tests in `tests/differential` skipped on
every run, and `continue-on-error: true` meant a real failure would not have
blocked a merge either way. Fixed:
- Renamed to `full-oracle`; it now checks out `analysis_v2` via the
  `ANALYSIS_V2_CHECKOUT_TOKEN` repo secret (a PAT/App token with read access
  to that private sibling repo) and runs `tests/differential` against it for
  real. Without the secret (forks, external PRs) the job still runs and
  passes on an all-skip result, so it never blocks unrelated contributions.
  With the secret, `continue-on-error` is gone and a step explicitly fails
  the job if anything still skips — see the job's own comment in
  `.github/workflows/ci.yml`.
- `tests/differential/_oracles.py::require_analysis_v2_module` could not
  actually load a target file that used a relative import within its own
  package (e.g. `analysis_v2/backtesting/metrics.py`'s
  `from ..backtesting.types import ...`), because a relative import needs
  `__package__` to resolve, which needs the ancestor packages present in
  `sys.modules` -- but executing those ancestors' real `__init__.py` to get
  them there is exactly what this function exists to avoid (it drags in the
  full production dependency chain). Fixed by registering bare stub package
  objects for the ancestor chain (real `__path__`, no executed `__init__.py`)
  before loading the target file, and removing them again afterward so they
  cannot leak into a later `require_analysis_v2()` call that needs the real
  package.
- The `oracle` extra was missing five packages (`python-dotenv`, `pydantic`,
  `duckdb`, `pyarrow`, `scikit-learn`) that several `analysis_v2` oracle
  modules pull in as import-time side effects even when the leaf function
  under test has no such dependency itself. Without them, differential
  coverage silently degraded to skips with no CI signal. Combined with the
  loader fix above, `ANALYSIS_V2_PATH=<checkout> pytest tests/differential`
  now reports **0 skipped** (previously 75 in an unconfigured environment,
  1 after just installing the five packages) -- verified locally against a
  real `analysis_v2` checkout as part of this batch.
- `pyproject.toml`'s `pythonpath = ["."]` never worked (the package lives
  under `src/`) -- CI's `pip install -e .` masked this. Fixed to
  `pythonpath = ["src"]`; `pytest` now works bare, with no editable install,
  which is what a batch claiming "this is a dependable product" requires.
- `tests/unit/timeseries/test_validate.py` had a pre-existing
  `ruff check` failure (`== False` instead of `not ...`, rule E712) that
  meant the `core` CI job's lint step was red on every push to `main` before
  this batch. Fixed; unrelated to the test's own assertions.

**New: `docs/migration/catalog.yaml`**, a machine-readable, one-entry-per-
function record (source file, batch, oracle, oracle test file, consumers,
status) for all 149 public functions, generated from CHANGELOG.md's own
per-batch text cross-checked against every `tests/differential/**` file's
actual `from quant_core.X import (...)` list function-by-function (not just
against the batch's prose, which turned out to overstate coverage in a few
places -- see below). Enforced by `scripts/check_catalog.py` in CI (the
`core` job's "migration catalog is in sync with the public API" step, and
`full-oracle`'s check-B step once the oracle is checked out): every public
function must have exactly one entry, every entry's `source` path must
exist in the origin repo (when checked out), and no stale entries for
renamed/removed functions. This is the mechanism `docs/roadmap.md` now
points to as the authority on per-function status, replacing
`docs/migration/inventory.md` (which stops at B6 and was never updated for
B7-B14) as the thing that can drift.

**Catalog construction surfaced three real, previously undocumented
coverage gaps** (recorded as `oracle: none` with a `note` in catalog.yaml,
not fixed by adding new tests in this batch, since that's separate work):
- `quant_core.factors.neutralize.neutralize`: CHANGELOG's Batch 1 text
  claims this "ports `ind_neutralize` unchanged," but no differential test
  anywhere actually imports or exercises it. The claim is unverified.
- `quant_core.factors.group_ops.group_vector_neut`: no differential test
  covers it, despite living in the same module and batch as five sibling
  functions that are all covered.
- A three-way source-path error in `quant_core.evaluation.significance`'s
  catalog entries was caught by `check_catalog.py --require source` itself
  against a real `analysis_v2` checkout during construction (a placeholder
  path for `probability_of_backtest_overfitting` pointed at a nonexistent
  `evaluation/robustness/pbo.py`; the real file is
  `evaluation/statistics/robustness/pbo.py`) -- corrected by reading the
  actual differential test fixtures' `require_analysis_v2_module(...)`
  arguments rather than reconstructing paths from memory.

**Confirmed, not changed: zero real consumers.** `docs/migration/plan.md`
section 9 describes `investment-platform/templates/account-skeleton` as a
planned first adopter; as of this batch that directory and any quant-core
dependency do not exist in that repository (checked directly). Every
`consumers` field in catalog.yaml is `[]`. This is the actual starting
condition for Batch 16 (large-scale reconnection to real consumers), not
something to be corrected by rewriting the catalog to match the plan.

### Correctness and release-readiness remediation

- Fast-forwarded the nine post-merge batches that had remained only on the
  feature branch, bringing `timeseries`, `risk`, `portfolio`, `execution`, and
  the extended factor/evaluation functions onto `main`.
- Added the previously missing tracked golden corpus and narrowed the root
  `/data/` ignore rule so `tests/golden/data/` is included in the package
  validation workflow.
- Fixed Wilder ATR seeding when input length is exactly one window, one-point
  drawdown recovery detection, deterministic tie-breaking in
  `quantile_bucket`, and the ambiguous insufficient-sample contract in
  `neutralize` (`on_insufficient="nan"|"passthrough"|"raise"`).
- `benjamini_hochberg` now applies the standard reverse cumulative minimum;
  the migrated non-monotone adjustment remains available as
  `legacy_benjamini_hochberg`.
- `deflated_sharpe_ratio` now includes the paper-defined skewness, kurtosis,
  and selection-benchmark terms. The old approximation is available as
  `legacy_deflated_sharpe_significance`.
- `probability_of_backtest_overfitting` now implements CSCV over a matrix of
  strategy paths. The former single-series bootstrap heuristic is available
  as `split_bootstrap_overfit_probability`.
- Corrected Newey-West lag normalization and preserved the migrated result as
  `legacy_newey_west_tstat`.
- Corrected OLS alpha/beta covariance normalization and preserved the migrated
  mixed-ddof result as `legacy_alpha_beta`; Treynor now uses the corrected beta,
  while `legacy_treynor_ratio` preserves historical source output.
- `ledoit_wolf_shrinkage` now matches scikit-learn's scaled-identity estimator.
  The migrated constant-correlation estimator is available as
  `constant_correlation_shrinkage`.
- Corrected signed downside capture, aligned package metadata with
  `quant_core.__version__`, and added reproducible build/type/oracle tooling.
- Added independent SciPy, statsmodels, and scikit-learn differential tests for
  the corrected statistical and covariance estimators.

### Batch 5 — Technical indicators (`quant_core.indicators`)

Migrated from `analysis_v2/analysis_v2/indicators/indicators.py` per
[docs/migration/inventory.md](docs/migration/inventory.md) B5 and
[docs/migration/technical-spec.md](docs/migration/technical-spec.md) section 5.
46 public functions across `moving.py`, `oscillator.py`, `trend.py`, `volatility.py`,
`channel.py`, `volume.py`, `candle.py`. 23 of them verified byte-for-byte
identical to the source implementation via differential tests
(`tests/differential/indicators/test_vs_analysis_v2.py`, requires
`ANALYSIS_V2_PATH`); the remainder are aliases or straightforward transforms
of already-verified functions.

**Numerical-semantics changes vs. the source** (none of these affect any
function that was differentially verified above — they only apply where the
signature itself changed):

- `parkinson_volatility`, `garman_klass_volatility`, `rogers_satchell_volatility`:
  the `annualize: bool = True` parameter (with a hardcoded `* sqrt(252)`) is
  replaced by a required keyword-only `periods_per_year: float | None`. Callers
  who previously got 252-annualized output by default must now pass
  `periods_per_year=252` explicitly; passing `None` yields the unannualized
  estimate. No default is provided — see docs/versioning.md section 7 and
  docs/migration/inventory.md's discussion of the nine hardcoded `252`s.
  **Who is affected**: any historical result that relied on the implicit
  default annualization.
- `atr_norm`: the source's related `* sqrt(252)` annualization on ATR-derived
  ratios is **not** reproduced. ATR normalized by price is already a ratio;
  re-annualizing it has no clear mathematical meaning. This is flagged as a
  known discrepancy from the source, not fixed during migration (extraction
  discipline forbids fixing bugs while characterizing behavior — see
  docs/migration/plan.md section 3, technique C). Recorded here for when it
  is revisited.
- `sortino_ratio`, `max_drawdown` (rolling form), `downside_risk`, `var_95`
  are intentionally **not** present in `quant_core.indicators` — they are
  performance/risk statistics, not indicators, and are deferred to Batch 2
  (`quant_core.evaluation`).
- `cross_up`, `cross_down` are deferred to Batch 7 (`quant_core.signals`) —
  they produce a direction, not an indicator value.
- All rolling-window functions require `window` (or `span`) as a
  keyword-only argument; no function accepts it positionally past the
  primary data argument.

No dependency other than `numpy` and `pandas` was introduced. TA-Lib is
referenced as a second oracle in the technical spec but is not installed in
this environment; those differential tests are written but will report
`SKIPPED` until the `oracle` extra environment provides it.

### Batch 1 — Cross-sectional operators (`quant_core.factors`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B1.
Consolidates four independent source implementations
(`factors/cross_section_ops.py`, `indicators/kernels/cross_sectional.py`,
`core/preprocess.py`, `factors/expression/cross_sectional_ops.py`) that had
diverged on tie-breaking, `ddof`, zero-variance handling, and winsorization
method. `cross_rank` and `cross_zscore` (default settings) are differentially
verified exact matches against `analysis_v2.factors.cross_section_ops`.

**Numerical-semantics decisions** (all four sources disagreed; each is now
an explicit, no-default parameter rather than a silent choice):

- `winsorize(panel, *, method, ...)`: `method` has **no default**. The
  source split 8 ways between quantile-clip and MAD-based clipping, which
  give materially different results on heavy-tailed data (verified in
  `test_winsorize_quantile_vs_mad_differ_on_heavy_tail`). Callers must
  choose. The "mad" method's clip boundary formula
  (`median +/- n * MAD * 1.4826`) matches
  `factors/preprocess.py::winsorize_series` and the numba kernel exactly.
- `cross_zscore(panel, *, zero_variance, ...)`: default `"nan"`. Source
  behaviors on a zero-variance cross-section were NaN (cross_section_ops.py),
  a huge-but-finite value from dividing by `eps` (the numba kernel), and 0.0
  (`core/preprocess.py::standardize_panel`). All three are now selectable
  via `zero_variance="nan"|"zero"|"raise"`; the source's silent
  inconsistency is gone. **Who is affected**: any historical result computed
  on an all-equal or single-symbol cross-section, most plausibly a thinly
  covered date early in a factor's history.
- `cross_zscore(panel, *, ddof, ...)`: default `ddof=1` (pandas' own
  default; the numba kernel also used ddof=1, though some
  `cross_section_ops.py` call sites elsewhere used ddof=0).
- `cross_rank(panel, *, clip, ...)`: default `clip=None` (unclipped, matching
  `cross_rank`'s own source behavior). Passing `clip=(0.01, 0.99)` reproduces
  `safe_rank` exactly (differentially verified).
- `core/preprocess.py::standardize_panel` mutated its input DataFrame in
  place (`panel[col] = ...; return panel`), violating docs/api-design.md
  section 2. `cross_zscore` returns a new object; a "does not mutate input"
  test is included for every function in this batch.

`neutralize()` ports `factors/cross_section_ops.py::ind_neutralize`'s
per-date OLS-residual-against-industry-dummies algorithm unchanged,
including its (perhaps surprising) behavior of passing a row through
unmodified when fewer than 2 distinct industries are present, rather than
blanking it to NaN -- this is the source behavior, not a new decision, and
is covered by `test_neutralize_single_industry_passes_through_unchanged`.

Testing (48 new tests, 180 total in the suite):
- 19 unit tests covering hand-computed values, zero-variance policies,
  method-required/unknown-method errors, and non-mutation.
- 22 property tests: rank boundedness, permutation invariance, zscore
  shift/scale invariance, winsorize never widening the value range,
  winsorize preserving NaN positions.
- 4 differential tests against `analysis_v2.factors.cross_section_ops`,
  loaded via direct file import (`tests/differential/_oracles.py::
  require_analysis_v2_module`) to bypass that package's `__init__.py`
  dependency chain (pydantic, duckdb, ...) which is irrelevant to the leaf
  module under test.
- 7 golden anchors.

### Batch 2 — Return and performance statistics (`quant_core.evaluation`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B2.
Consolidates `analysis_v2/core/metrics.py` and
`analysis_v2/evaluation/robustness/metrics_daily.py`, which disagreed on
the compounding convention for annualized return -- a real, material
difference (verified in `test_annualized_return_arithmetic_vs_geometric_differ`),
not a rounding-level one.

**Numerical-semantics decisions:**

- `annualized_return(returns, *, periods_per_year, method)`: `method` has
  **no default**. `"arithmetic"` is `mean(returns) * periods_per_year`
  (`core/metrics.py`); `"geometric"` is
  `(1+returns).prod() ** (periods_per_year/n) - 1`
  (`metrics_daily.py`). Both differentially verified exact matches against
  their respective sources.
- `max_drawdown(returns, *, method="geometric")`: `"geometric"` computes
  drawdown on compounded wealth (both sources' primary path);
  `"arithmetic"` on cumulative-summed returns (`core/metrics.py`'s
  alternate path). Both verified.
- `sharpe_ratio(..., method="arithmetic")`: `"arithmetic"` matches
  `core/metrics.py::sharpe_ratio` exactly (mean/std of per-period excess
  returns, then annualize the ratio). `"geometric"` matches
  `metrics_daily.py::compute_sharpe` (divide geometric annualized return by
  annualized volatility).
- **A ddof mismatch was caught by the differential harness, not by
  reading the source carefully enough the first time**: an initial port
  assumed both sources used population std (ddof=0) for volatility, since
  `core/metrics.py::annualized_vol` explicitly does
  (`np.std(...)`, ddof=0). But `metrics_daily.py::compute_annualized_vol`
  uses `returns.std()` -- pandas' *default* ddof=1, silently different from
  numpy's default. This was invisible in review and only surfaced as a
  ~0.5% numerical mismatch in
  `test_sharpe_geometric_matches_metrics_daily` and
  `test_sortino_matches_metrics_daily`. Fixed by hardcoding `ddof=1` inside
  `sharpe_ratio`'s `"geometric"` path and `sortino_ratio` (both port
  `metrics_daily.py` formulas specifically), while
  `annualized_volatility`'s own default stays `ddof=0` to match
  `core/metrics.py`. This is exactly the class of bug
  docs/migration/plan.md's differential-testing requirement exists to
  catch, and it worked as designed.
- `turnover()` ports `backtesting/metrics.py::calculate_turnover`
  unchanged. Differential test against that source is written but
  **skipped in this environment** -- reaching it via normal package import
  pulls in `analysis_v2.backtesting`'s full dependency chain
  (pydantic, duckdb, pyarrow, statsmodels, scikit-learn, ...), and its use
  of relative imports (`from ..backtesting.types import ...`) makes the
  direct-file-loading approach used elsewhere in this batch inapplicable.
  Confidence instead comes from a hand-computed unit test
  (`test_turnover_hand_computed`) reproducing the source formula by
  inspection.

`drawdown_series()` is new (not a direct port): returns a `DrawdownResult`
with the full drawdown path, trough date, and recovery time, since several
call sites in the source recomputed these ad hoc.

Testing (51 new tests, 231 total): 27 unit tests, 16 property tests
(drawdown non-positivity, win-rate boundedness, NAV monotonicity under
all-positive returns, return/price round-trip), 10 of 11 differential tests
passing against `core/metrics.py` and `metrics_daily.py` (1 skipped per
above), 8 golden anchors.

### Batch 3 — Cross-sectional IC (`quant_core.evaluation.ic`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B3.
Consolidates `core/ic_core.py::cross_sectional_ic` and
`core/_ic_kernels.py::cross_sectional_ic_fast`, which disagreed on the
default minimum-observations threshold (5 vs. 10).

**Numerical-semantics decisions:**

- `cross_sectional_ic(..., *, min_observations)`: **no default**. The two
  sources disagreed (5 vs. 10); `test_cross_sectional_ic_min_stocks_default_mismatch_is_real`
  demonstrates they can produce different NaN patterns on the same panel.
- Rank IC is computed via `pandas.Series.rank()` + Pearson correlation on
  the ranks, **not** `scipy.stats.spearmanr` -- this keeps scipy out of the
  runtime dependency set (docs/migration/technical-spec.md section 2).
  `test_cross_sectional_ic_rank_matches_legacy_min_stocks_5` differentially
  verifies this reimplementation is exact, not approximate, against the
  scipy-based source on the same random panels.
- `ic_std` exposes `ddof` (default 1, pandas' own default) rather than
  hardcoding it, since Batch 1 and Batch 2 both found the source
  inconsistent about ddof elsewhere.

Not yet migrated (deferred, tracked for a future batch continuation):
`ic_significance`, `ic_half_life` (curve-fit-based, needs scipy as an
oracle even to design the interface), `ic_newey_west_tstat`,
`ic_confidence_interval`, `block_bootstrap_ic_test`. These belong to
Batch 4 (statistical significance and resampling) per
docs/migration/technical-spec.md and were intentionally left for that
batch rather than half-migrated here.

Testing (26 new tests, 257 total): 14 unit tests, 12 property tests
(IC boundedness in [-1,1], invariance to monotonic factor transforms since
rank correlation only depends on order, IC-IR sign matching mean sign),
6 differential tests against `core/ic_core.py` (all passing, including
the numpy-vs-scipy rank correlation equivalence check), 2 golden anchors.

### Batch 3 continuation + Batch 4 — Significance tests and resampling (`quant_core.evaluation`)

Migrated the functions deferred from Batch 3 (`ic_significance`,
`newey_west_tstat`) plus Batch 4 per
[docs/migration/inventory.md](docs/migration/inventory.md):
`deflated_sharpe_ratio`, `probability_of_backtest_overfitting`,
`benjamini_hochberg` (`evaluation/significance.py`), `block_bootstrap_mean`,
`block_bootstrap_ic_test` (`evaluation/resampling.py`).

**New internal module `evaluation/_stats.py`**: pure-numpy reimplementations
of the normal CDF/PPF and Student-t CDF/SF, since every function in this
batch needs one of them and scipy is not a runtime dependency. Normal PPF
uses Acklam's rational approximation refined by one Halley step; the t
distribution is computed via the regularized incomplete beta function using
the Numerical Recipes continued-fraction algorithm (the same general
approach scipy itself uses). Differentially verified against
`scipy.stats.norm`/`scipy.stats.t` to rtol 1e-9..1e-12 across df in
{1,2,5,10,30,100} and the full support -- this is the load-bearing
verification for the entire batch, since none of the higher-level
functions have their own scipy-free ground truth otherwise.

**A same-name, two-file duplicate turned out to be a true duplicate**:
`analysis_v2/core/ic_core.py::block_bootstrap_ic_test` and
`analysis_v2/evaluation/robustness/bootstrap.py::block_bootstrap_ic_test`
were flagged in the inventory as needing "line-by-line comparison before
merging, not assuming they're equivalent." They turned out to be the same
algorithm verbatim (`test_block_bootstrap_ic_test_parametric_part_matches_both_legacy_copies`
confirms their parametric halves agree with each other to full precision) --
one port, not a reconciliation.

**A real numerical divergence was found and *not* silently corrected**:
`benjamini_hochberg`'s `adjusted_p_values` initially used the textbook BH
formula (running minimum of `p_(k) * n / k` from the top, guaranteeing
monotonicity in sorted order). The source instead applies
`p_(i) * n / i` elementwise with no monotonicity enforcement. Differential
testing caught the mismatch immediately (28/30 elements differed). Per the
migration's extraction discipline, the port now matches the source exactly
and the difference is documented in the function's docstring rather than
"fixed" -- `rejected` (which hypotheses are significant) is correct either
way since it comes from a separate, correct threshold step; only the
*reported* adjusted p-value for individual hypotheses can read as
non-monotone if the source formula is used, which is now explicit rather
than silently improved-upon.

`probability_of_backtest_overfitting` takes an already-computed `ic_series`
rather than raw factor/return panels (unlike the source's `compute_pbo`,
which called `cross_sectional_ic` internally) -- IC computation is
`quant_core.evaluation.ic`'s job, not this function's; composing them is
the caller's responsibility.

Testing (42 new tests, 299 total): 22 unit tests, 12 property tests
(p-values bounded in [0,1], BH rejection is a subset of individually
significant p-values, more trials never increases DSR's z-score), 13
differential tests against scipy (the `_stats` foundation) plus 6 against
`analysis_v2` (5 exact matches, 1 exposing and documenting the BH
divergence above), 8 golden anchors.

### Batch 7 — Time-series operators (`quant_core.indicators.ts_ops`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B7:
`ref`, `ts_diff`, `ts_sum`, `ts_std`, `ts_slope`, `ts_rank`, `ts_count`,
`ts_all`, `ts_any`, `bars_since`, `bars_since_count`, `cross`, ported from
`analysis_v2/factors/expression/functions.py`.

**Preserved rather than fixed: the source's two-tier warm-up convention.**
The source's own module docstring documents a deliberate inconsistency:
`SMA`/`HHV`/`LLV`/`SUM`/`COUNT` use `min_periods=1` (a partial window still
produces a value), while `ts_mean`/`ts_sum`/`ts_std`/`ts_max`/`ts_min`/`SLOPE`
use pandas' strict default (`min_periods=window`). The source explains why
this was never unified: doing so changes historical output for every
downstream factor panel, and the fix requires a scoped recompute, not a
drive-by patch. This port keeps the same split and makes it a parameter
instead of a hidden default: `ts_sum`/`ts_std` take an explicit
`min_periods` (defaulting to the strict `ts_*`-family behavior);
`ts_count`/`ts_all`/`ts_any` default to the loose `COUNT`/`EVERY`/`EXIST`
behavior. `ma`/`highest`/`lowest` (Batch 5) already carry the strict
convention matching `analysis_v2/indicators/indicators.py`'s originals, so
this batch does not introduce `SMA`/`HHV`/`LLV` aliases -- they already
exist under those names with compatible semantics.

`bars_since` (BARSLAST) treats NaN in the condition as False, not
"unknown" -- matches the source's explicit choice, documented in its
comments as avoiding numpy's truthy-NaN footgun (`bool(nan)` is `True`).
Bars before any True has ever occurred return `len(condition)`, not NaN,
so downstream threshold comparisons behave identically to the source.

Extended `tests/differential/_oracles.py` with
`require_analysis_v2_dotted`: `factors/expression/functions.py` itself
uses relative imports (`from ...indicators import adx as _ind_adx`), which
only resolve under real package import, not the direct-file-loading
approach used for Batches 1-4's oracles. This variant accepts the cost of
pulling in `analysis_v2.factors.__init__.py`'s full dependency chain
(pydantic, duckdb, pyarrow, statsmodels, scikit-learn -- all now installed
in this environment's oracle extras) since there's no way around it for a
file with relative imports; skips cleanly when that chain is unmet.

Testing (45 new tests, 337 total): 21 unit tests (including exact
hand-computed BARSLAST/BARSLASTCOUNT/CROSS traces), 12 property tests
(ts_rank boundedness, bars_since non-negativity, ts_all implies ts_any),
12 differential tests against `analysis_v2/factors/expression/functions.py`
-- all 12 exact matches, 5 golden anchors.

### Batch 8 — WorldQuant-style transforms and group operators (`quant_core.factors`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B8,
from `analysis_v2/factors/expression/phase2_ops.py`: `ts_skewness`,
`ts_kurtosis`, `ts_ir`, `ts_backfill`, `ts_regression`, `normalize`,
`pasteurize`, `bucket`, `days_from_last_change`, `last_diff_value`,
`humpdecay` (`factors/transforms.py`); `vector_neut`, `group_neutralize`,
`group_mean`, `group_vector_neut`, `group_rank`, `group_zscore`
(`factors/group_ops.py`).

**Two near-duplicate-looking function pairs are documented as legitimately
different, not merged:**

- `pasteurize` (this batch: quantile-clip a whole time series against its
  own quantiles, computed once) vs. `winsorize(method="quantile")`
  (Batch 1: quantile-clip one date's cross-section, per date). Same
  mathematical idea, different axis -- keeping them separate means neither
  has to guess which axis a caller means.
- `bucket` (this batch: rank a static series once with
  `method="first"` tie-breaking, divide into `n_buckets` equal-width rank
  bins) vs. `quantile_bucket` (Batch 1: per-date cross-sectional
  equal-frequency `qcut`). Different formula, not just a different axis --
  `bucket` does not guarantee equal-frequency buckets under ties, documented
  explicitly in its docstring so it isn't mistaken for the qcut version.
- `group_neutralize`/`group_rank`/`group_zscore` (this batch: flat Series +
  a same-length group-label Series, via pandas `groupby`) vs.
  `neutralize` (Batch 1: wide date x symbol panel regressed against
  one-hot industry dummies per date). Different input shape for a related
  purpose -- which one to reach for depends on what shape the caller's data
  is already in, not on which is "more correct."

`ts_regression`'s `rettype` has no default (0=residual, 1=slope,
2=intercept, 3=R-squared) -- a wrong default here would silently return the
wrong statistic with no error.

Testing (37 new tests, 383 total): 24 unit tests, 16 property tests
(normalize's L1 property, pasteurize never widening the range, bucket
bounds, group-rank boundedness, group-neutralize's per-group zero-mean
guarantee), 16 differential tests against
`analysis_v2/factors/expression/phase2_ops.py` -- all 16 exact matches,
6 golden anchors.

### Batch 12 — Benchmark-relative statistics (`quant_core.evaluation.benchmark`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B12,
from `analysis_v2/backtesting/risk_benchmark.py` (`alpha_beta`,
`information_ratio`, `capture_ratios`, `treynor_ratio`, `rolling_beta`,
`relative_drawdown`), `analysis_v2/backtesting/risk_drawdown.py`
(`ulcer_index`, `recovery_time`), and
`analysis_v2/backtesting/risk_volatility.py` (`tail_ratio`,
`downside_deviation`).

`min_observations` never has a default on `alpha_beta`/`treynor_ratio`: the
source hardcoded `10` inside `calculate_alpha_beta` with no stated
rationale for that specific threshold -- callers must decide it explicitly
rather than silently inherit an unexplained constant, matching the same
no-default rule already applied to `cross_sectional_ic`'s
`min_observations`. `periods_per_year` never has a default, per the
project-wide rule (docs/versioning.md section 7).

`alpha_beta` preserves a real numerical quirk of the source rather than
"fixing" it: `beta = cov(x_excess, y_excess)[0,1] / var(x_excess)` uses
`np.cov`'s default `ddof=1` for the covariance numerator over `np.var`'s
default `ddof=0` for the variance denominator. This means beta for two
identical return series is `n/(n-1)`, not exactly `1.0` -- confirmed by a
differential test and documented in a unit test rather than silently
using a consistent ddof that would diverge from the source's numbers.

`alpha_beta`/`information_ratio` keep the source's price-level guard:
if `benchmark_returns.iloc[0]` has `abs > 2`, the series is treated as
price levels and converted via `pct_change()` before use. This protects
against a documented historical bug (alpha=-1.0 from passing price levels
where returns were expected) and is preserved as behavior, not a
divergence to resolve.

`downside_deviation` uses pandas' `Series.std()` default (`ddof=1`) on the
below-threshold subset, matching `risk_volatility.py::
calculate_downside_deviation` exactly -- no `ddof` parameter was added
since the source has only one path.

Testing (100 new tests, 575 total): 27 unit tests (including the beta
`n/(n-1)` non-obviousness and the price-level-guard equivalence), 33
property tests (non-negativity of relative_drawdown/downside_deviation/
ulcer_index/tail_ratio, IR==0 when strategy==benchmark, capture-ratio
linearity), 30 differential tests against `analysis_v2/backtesting/
risk_benchmark.py`, `risk_drawdown.py`, and `risk_volatility.py` -- all
30 exact/near-exact matches, 10 golden anchors (2 tuple-returning
functions serialized as lists; the harness's `_to_jsonable` only handles
scalars/Series/DataFrame, not bare ndarrays).

### Batch 13 — Walk-forward and purged-K-fold splitting (`quant_core.evaluation.splitting`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B13.
A Carve extraction, not a Lift: neither source function exposed the fold
arithmetic on its own. `walk_forward_split` extracts the window/train/test
geometry from `analysis_v2/backtesting/walk_forward.py::
walk_forward_backtest` (which fuses that geometry with actually running
`backtest_fn` on each fold); `purged_kfold_split` extracts the
embargo+purge geometry from the same file's `purged_walk_forward_backtest`
(same fusion, plus optional per-fold grid search). Both now return the
splitting decision alone, as a list of `SplitFold(train_start, train_end,
test_start, test_end)` -- a new frozen dataclass in `_results.py`, added
because a leakage bug from swapping `train_end`/`test_start` in a bare
tuple is exactly the mistake explicit field names exist to prevent.

`min_train`/`min_test` (`walk_forward_split`) and `n_train`/`n_test`/
`embargo` (`purged_kfold_split`) never have defaults: these are the
parameters that directly decide whether a fold leaks future information
into training, so inheriting an unexamined default here would be the
exact kind of silent decision the no-default convention
(docs/versioning.md section 7) exists to prevent. `n_windows`,
`train_ratio`, `n_splits`, `purge`, and `expanding` keep the source's
defaults since they don't carry that same leakage risk.

Both splitters preserve source quirks rather than "fixing" them:
`purged_kfold_split` keeps the source's hardcoded minimums of 10 training
and 5 test positions per fold (below which the fold is silently skipped,
not raised) -- these thresholds have no stated rationale in the source
either, but changing them would be a behavior change, not a port.

Testing (86 new tests, 661 total): 16 unit tests (hand-computed fold
boundaries, embargo/purge arithmetic, expanding-vs-rolling, skip
conditions), 60 property tests across randomized `(n, min_train, min_test,
n_windows, train_ratio, expanding)` / `(n, n_train, n_test, embargo,
purge, n_splits, expanding)` combinations asserting the core leakage
invariant (`train_end <= test_start`, with the purge gap enforced
explicitly) plus fold-monotonicity and in-bounds checks -- this is the
batch whose entire purpose is the leakage guarantee, so it gets 20-seed
randomized coverage per property rather than a handful of fixed cases, 8
differential tests that drive the actual source functions
(`walk_forward_backtest`, `purged_walk_forward_backtest`) with a stub
`backtest_fn` recording which integer positions it was called with, then
compare those recorded fold boundaries against quant_core's standalone
splitters -- all 8 exact matches, 2 golden anchors.

**B13 scope note**: `docs/migration/technical-spec.md` section 7 also
listed `sensitivity_analysis` under B13. Deliberately not ported:
`analysis_v2/backtesting/statistical_tests.py::sensitivity_analysis` is a
generic parameter-sweep harness -- it takes an arbitrary caller-supplied
`base_returns_fn` callable, loops over parameter values calling it, and
aggregates via `calculate_metrics`. It has no numerical algorithm of its
own to port (the actual math is `calculate_metrics`, already covered by
`quant_core.evaluation.performance`) and it shapes execution around a
caller's callback rather than transforming arrays/panels, which doesn't
fit the stateless-functional-core shape the rest of `quant_core` follows
(ADR-0002). A thin sweep loop like this belongs in each consuming
repository, not in quant-core.

### Batch 11 — Factor/strategy similarity and redundancy (`quant_core.evaluation.similarity`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B11,
from `analysis_v2/evaluation/robustness/redundancy.py`
(`effective_dimension`, `redundant_pairs`),
`analysis_v2/core/factor_correlation.py` (`effective_number_of_bets`), and
`analysis_v2/evaluation/statistics/ic/factor_correlation.py`
(`greedy_correlation_dedup`).

**Scope note**: technical-spec.md section 7 named this batch's functions
`pnl_overlap`/`drawdown_overlap`/`holding_overlap`/`effective_dimension` --
the first three were a conceptual placeholder from an earlier scan, not
literal source names; no such functions exist anywhere in analysis_v2.
What the source actually has, and what's ported here instead, is the
concrete correlation-based redundancy machinery it uses to decide which
factors duplicate each other's information. `compute_factor_orthogonality`
(Gram-Schmidt via per-date per-pair OLS, requires statsmodels) was
considered and excluded: it's a different concept (residualizing one
factor against another) adjacent to B1's `neutralize`, with an O(factors^2
x dates) OLS cost that doesn't fit this batch's scope.

**Two independent "effective dimension" formulas on the same correlation
matrix are kept as separate functions, not merged** -- the same pattern as
B2's two `annualized_return` conventions:
- `effective_dimension`: participation ratio,
  `n_eff = (sum(lambda))^2 / sum(lambda^2)`, with near-zero/negative
  eigenvalues (numerical noise, threshold `1e-10`) filtered out first
  (`redundancy.py::compute_effective_dimension`).
- `effective_number_of_bets`: eigenvalue Shannon entropy,
  `ENB = exp(-sum(p_i * log(p_i)))`, no eigenvalue filtering
  (`core/factor_correlation.py::effective_number_of_bets`).
`test_effective_dimension_and_effective_number_of_bets_differ_on_partial_correlation`
confirms they give different numbers on the same matrix.

`redundant_pairs` is a Peel extraction from `detect_redundant_pairs`: it
takes a precomputed correlation matrix rather than raw panel data, since
the source's panel-to-correlation-matrix step (`date`/`stock_id` column
conventions, cross-sectional rank, `min_periods` business gating) is a
different, business-shaped concern from the pure threshold-pair-extraction
logic this function ports.

`greedy_correlation_dedup` generalizes `dedup_by_correlation`: the
source's scored-factor-dict bookkeeping (`factors: list[dict]` with
`"name"`/`"score"` keys) is the caller's responsibility here; this
function takes a pre-ranked `names` sequence directly. Preserves a real
source quirk rather than "fixing" it: the redundancy check is
`corr > threshold`, a **signed** comparison, not `abs(corr) > threshold`
-- a name whose series is strongly *negatively* correlated with an
already-kept one is never flagged redundant
(`test_greedy_correlation_dedup_negative_correlation_not_flagged` and its
differential counterpart both confirm this against the source).

`min_observations` never has a default on `greedy_correlation_dedup`: the
source hardcoded `10` for the minimum overlapping observations required
before two series' correlation is even computed, with no stated rationale
-- same no-default rule as B12's `alpha_beta`.

Testing (84 new tests, 745 total): 19 unit tests (bounds, the two
effective-dimension formulas' divergence, the signed-correlation quirk,
non-comparable-series pass-through), 31 property tests (effective
dimension/ENB bounded in `[1, K]` across randomized correlation matrices,
redundant-pairs descending-sort invariant, dedup's selected/redundant
partition covering every input name exactly once), 30 differential tests
against `redundancy.py`, `core/factor_correlation.py`, and
`evaluation/statistics/ic/factor_correlation.py` -- all 30 exact matches
(the `redundant_pairs` differential test reproduces the source's own
pair-extraction loop on a precomputed matrix, since the ported function
intentionally does not include the source's panel-to-matrix step), 4
golden anchors.

### Batch 6 — Risk and portfolio (`quant_core.risk`, `quant_core.portfolio`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B6,
from `analysis_v2/factors/risk_model/covariance.py` (`ewma_covariance`,
`newey_west_adjust`, `eigenfactor_adjust`, `effective_sample_size`,
`estimate_factor_cov`), `analysis_v2/backtesting/optimization.py`
(`ledoit_wolf_shrinkage`, and the inline inverse-volatility formula used
as `risk_parity_optimization`'s solver seed), and
`analysis_v2/backtesting/risk_decomp.py::decompose_risk`
(`risk_contribution`). First batch to populate the previously-empty
`quant_core.risk` / `quant_core.portfolio` package scaffolding from B0.

**Scope note**: this batch deliberately excludes the solver-based weight
functions the inventory also names --
`min_variance_weights`/`mean_variance_weights` (CVXPY-based
`_mvo_solve`/`mean_variance_optimization`) and the full
`risk_parity_weights` convergence loop
(`risk_parity_optimization`, `scipy.optimize.minimize` SLSQP). What's
ported instead is the pure input-preparation math around them: the
covariance estimators the solvers consume
(`ewma_covariance`/`newey_west_adjust`/`eigenfactor_adjust`/
`ledoit_wolf_shrinkage`), the diversified starting-point heuristics
(`equal_weight`, `inverse_volatility_weights` -- the latter a verbatim
Lift of `risk_parity_optimization`'s own `x0` line), and the risk-
decomposition formula used to *evaluate* any resulting weight vector
(`risk_contribution`) -- matching the inventory's own framing: "求解器后端
作为可选 extra，核心提供输入整理与结果校验，不自研 solver" (solver backends
are an optional extra; the core prepares inputs and validates results, it
does not implement its own solver). `analysis_v2/backtesting/
portfolio/constraints.py`'s 11 functions (also referenced in the
inventory as "约束投影 bounds/budget/group") were read and excluded for
the same reason as B13's `sensitivity_analysis`: they are a declarative
validation schema (`ConstraintSet`, `validate_constraint_set`) specific to
this system's nine product-line managers, not projection/clipping
primitives -- there is no portable numerical algorithm to extract.
`black_litterman_optimization` and `compute_efficient_frontier` were
already flagged not-to-migrate in the inventory itself (subjective-view
input and a visualization helper, respectively).

`eigenfactor_adjust`'s `rng` parameter has no default, unlike the
source's `seed: int | None = 0` -- silently reusing seed 0 across
independent Monte Carlo estimation runs is exactly the
accidental-determinism trap docs/versioning.md section 7 warns about for
randomized numerical functions. `estimate_factor_cov` (which calls it
internally) inherits the same no-default `rng` requirement.

`ledoit_wolf_shrinkage` keeps the source's O(p^2) double-loop
implementation of the asymptotic pi/rho terms verbatim rather than
vectorizing it -- extraction discipline forbids "improving" an algorithm
mid-port; a vectorized rewrite is a separate, reviewable change.

`risk_contribution` takes plain `np.ndarray` weights/covariance and
returns a bare tuple rather than the source's asset-name-keyed dicts plus
`RiskDecomposition` dataclass -- that label bookkeeping is left to the
caller, matching this port's array-in/array-out convention (consistent
with B12/B11's preference for arrays/Series over dicts).

Testing (115 new tests, 860 total): 28 unit tests (PSD/symmetry checks,
shrinkage bounds, zero-portfolio-vol edge case, equal-vol/equal-weight
equivalence), 53 property tests (EWMA/Newey-West covariance always PSD
across randomized factor counts, shrinkage bounded in `[0,1]`, risk
contributions summing exactly to portfolio vol/1.0, inverse-volatility
weights monotonic in vol), 26 differential tests against
`factors/risk_model/covariance.py`, `backtesting/optimization.py`, and
`backtesting/risk_decomp.py` -- including a Monte Carlo differential test
(`eigenfactor_adjust` with the same `rng`/`seed` reproduces the source's
random simulation bit-for-bit) and a monkeypatch-based differential test
that intercepts the actual `x0` array `risk_parity_optimization` passes
to `scipy.optimize.minimize` internally, rather than re-deriving the
formula by hand -- all 26 exact matches, 8 golden anchors.

### Batch 14 — Trading cost and market-impact formulas (`quant_core.execution`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B14,
from `analysis_v2/backtesting/market_impact.py`
(`estimate_market_impact` -> `participation_impact`,
`estimate_market_impact_series` -> `participation_impact_series`,
`almgren_chriss_impact_bps` -> `almgren_chriss_impact`,
`compute_turnover_cost` -> `turnover_cost`, `estimate_capacity`) and the
pure-formula half of `analysis_v2/backtesting/cost_model.py::
_adv_tier_slippage_bps` (-> `tiered_slippage`). First batch to populate
the previously-empty `quant_core.execution` package scaffolding from B0.

`tiered_slippage`'s `tiers`/`default_bps` never have defaults: the source
hardcoded a specific five-tier A-share table
(`>=0.9->15, >=0.7->25, >=0.5->35, >=0.3->50, else->80`) that is a business
convention, not a universal formula. Per docs/migration/inventory.md
section 4's split principle -- "拆分原则：公式归确定型，口径归语义型"
(formulas are deterministic and belong in core; which table to use is
semantics-determined and stays with the caller) -- this port keeps the
lookup *mechanism* (highest matching threshold wins, tiers need not be
pre-sorted) but requires the caller to supply the table.

`participation_impact`/`participation_impact_series` generalize the
source's hardcoded `sqrt(252)` daily-vol conversion into a required
`periods_per_year` parameter -- the same no-default treatment already
applied to every other annualization site in quant_core
(docs/versioning.md section 7), and specifically what the batch's own
grep gate (`grep -rn "252\|365\|ddof=1\|min_stocks" src/`) is designed to
catch. Pass `periods_per_year=252` to reproduce the source's numbers
exactly.

`turnover_cost` keeps `compute_turnover_cost`'s exact signature, including
a `prices` parameter the source itself never reads in the function body --
kept rather than dropped, per extraction discipline: silently trimming
even clearly-dead parameters during a port is a separate, reviewable
decision, not something to fold into the copy step.

`participation_impact_series` preserves a genuine scalar/series
disagreement already present in the source: the scalar form treats
non-positive `adv` as "return 0.0", while the series form treats an
`adv` of exactly 0 as missing data (NaN result) via
`.replace(0, np.nan)` -- not a divergence introduced by this port.

Testing (80 new tests, 940 total): 18 unit tests (hand-computed impact
formulas, tiered-slippage boundary/order-independence, capacity
interpolation and no-breach cases), 35 property tests (impact
non-negativity and monotonicity in participation, tiered-slippage output
always drawn from the supplied table, non-increasing in ADV percentile),
22 differential tests against `market_impact.py` and
`cost_model.py::_adv_tier_slippage_bps` -- all 22 exact matches, 5 golden
anchors.

### Batch 9 — Point-in-time panel primitives (`quant_core.timeseries`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B9,
a Carve extraction (docs/migration/plan.md section 2.3, extraction
technique C -- characterization tests first, never fix bugs mid-port)
from `analysis_v2/ml/platform/data/pit_panel.py`'s three highest-risk
functions: `_count_trading_days_since_listing` (->
`trading_days_since_first_seen`), `apply_disclosure_lag` (->
`mask_before_disclosure`), and `check_survivorship_bias` (->
`survivorship_summary`). First batch to populate the previously-empty
`quant_core.timeseries` scaffolding from B0.

**This is a narrow slice of a ~1500-line source file, by design.** The
batch's own acceptance criterion (docs/migration/plan.md section 7) is
"字段语义参数化，core 不认识任何具体字段名" (field semantics must be
parametrized -- core must not know any specific column name). The source
functions hardcode candidate column names (`["is_st", "st_status"]`,
`["ann_date", "announcement_date", "disclosure_date"]`, ...), emit
Chinese-language `UserWarning`s and structured log messages, and attach
audit metadata via `df.attrs` -- none of that is ported; only the
temporal-arithmetic decision that survives once a caller has already
identified which series to look at. Three further exclusions, all
documented in the module docstring:

- `compute_tradable_mask` (ST/suspension/limit-up-limit-down/
  delisting-period detection) is excluded entirely, not trimmed: per
  docs/migration/inventory.md section 4, "what counts as tradable" is
  semantics-determined (ADR-0005, still Proposed) and stays in the
  consuming repository.
- `check_survivorship_bias`'s embedded IC-comparison sub-feature
  (`ic_all`/`ic_active`/`ic_diff_pct`) is not reproduced: it duplicates
  cross-sectional IC math already ported in B3
  (`quant_core.evaluation.ic.cross_sectional_ic`); composing this
  module's `potentially_delisted_symbols` output with that existing
  function reproduces the same comparison without a second IC
  implementation to keep in sync.
- `build_pit_panel` (495 lines) and `compute_tradable_mask` (623 lines)
  are largely I/O and column-name-resolution pipelines with little
  reusable pure computation once those two concerns are stripped; not
  ported.

`medium_risk_threshold`/`high_risk_threshold` never have defaults: the
source hardcoded 5%/10% delisted-ratio cutoffs with no stated rationale --
same treatment as B14's ADV-tier table.

`survivorship_summary` raises `ValueError` on empty input rather than the
source's placeholder all-zero/"low"-risk report -- a deliberate,
documented divergence (a survivorship check on no data is a caller error,
not a meaningful "low risk" finding), not an oversight; flagged explicitly
in the docstring per this batch's "record don't fix" discipline applying
only to bugs found in the *ported* logic, not to a fresh decision about
this port's own error-handling boundary.

`mask_before_disclosure` preserves the source's NaT-handling exactly:
rows with an unparseable/missing disclosure date are left unmasked
(pandas' own `NaT > date` evaluates to `False`, not NaN) -- verified
directly against the source in
`test_mask_before_disclosure_matches_source_with_nat_disclosures`.

Testing (69 new tests, 1009 total): 15 unit tests (hand-computed tenure
counts including a listing-gap-does-not-reset case, disclosure masking
edge cases, survivorship risk-level boundaries), 30 property tests
(tenure always non-negative and zero at first appearance, disclosure
masking never un-masks pre-existing NaN and masks exactly the rows the
mask predicate says it should, active+delisted always partitions the
total symbol count), 21 differential tests against the actual
`pit_panel.py` source functions on randomized long-format panels -- all
21 exact matches (this batch's defining acceptance bar, per
docs/migration/plan.md section 7: "表征测试全程逐位通过"), 3 golden
anchors.

### Batch 10 — Data validation primitives (`quant_core.timeseries.validate`)

Migrated per [docs/migration/inventory.md](docs/migration/inventory.md) B10,
a Peel extraction from `analysis_v2/core/store/quality_gate.py`'s private
per-check functions (`_check_ohlc` -> `validate_ohlc`, `_check_pk` ->
`null_key_mask` + `duplicate_key_mask`, `_check_null_ratio` ->
`null_ratio`, `_check_date_range` -> `date_range_mask`,
`_check_unit_sanity` -> `unit_sanity_mask`) and
`analysis_v2/data_quality/comparator.py`'s `compare_field`/
`FieldRule.within` (-> `field_discrepancy`). Fills in
docs/domains/01-timeseries.md's `validate_ohlc` entry, which had a name
and no implementation prior to this batch. Last of the 15 planned
batches.

Every source check this ports is a small pure boolean-mask or scalar
computation wrapped in a much larger function that also decides which
table/schema-specific column to look at (by hardcoded name or a candidate
list), what severity to assign, and how to format a bilingual message.
None of that wrapping is ported, per the same field-semantics rule B9 and
B14 already established: every function here takes the series to check
directly, never a DataFrame plus a hardcoded or guessed column name.

`unit_sanity_mask`'s `floor` and `date_range_mask`'s `min_date`/
`max_date` never have defaults: the source hardcoded a different
magnitude floor per column (`amount`: 1.0, `volume`: 100.0,
`market_cap`: 1e4, no shared formula between them) and fixed date bounds
(1990-01-01, "tomorrow") that are data-source-specific conventions, not
universal constants. `date_range_mask` additionally never reads the
current wall-clock time itself (unlike the source's "tomorrow" bound) --
docs/domains/01-timeseries.md's "无状态要求" (statelessness requirement)
explicitly bars this domain from reading the current date; a caller
wanting the source's not-in-the-future check passes
`max_date=pd.Timestamp.now().normalize() + pd.Timedelta(days=1)` itself.

`field_discrepancy` preserves a real source quirk: the one-NaN case
returns `abs(a - b)` as `abs_diff`, which is itself NaN when one operand
is NaN -- not "fixed" to return e.g. `inf`, because every real caller in
the source only reads the accompanying `within_tolerance=False`, and a
NaN `abs_diff` still correctly signals disagreement.

Testing (88 new tests, 1097 total): 17 unit tests (hand-computed OHLC/key/
date-range/unit-sanity cases, all four `field_discrepancy` branches), 35
property tests (valid synthetic OHLC bars never flagged, null ratio
bounded and exact, duplicate mask never overlaps null mask,
`field_discrepancy` symmetry), 30 differential tests against the actual
`quality_gate.py` `_check_*` functions and `comparator.py::compare_field`
(driven via their real `QualityIssue`-list side channel, matching counts
exactly) -- all 30 exact matches, 6 golden anchors.

This completes all 15 batches planned in
[docs/migration/technical-spec.md](docs/migration/technical-spec.md)
section 7.
