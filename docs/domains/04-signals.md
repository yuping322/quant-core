# Signals：`quant_core.signals`

> 状态：B18 已实现全部候选函数（见 [`migration/catalog.yaml`](../migration/catalog.yaml)），
> 但这是在 ADR-0004 的两消费者证据**未齐备**时的显式例外准入（用户 2026-09-08 拍板），不是
> 门槛被取消——`hold_signal`/`debounce_signal`/`combine_signals` 的冲突处理、tie-break、反手
> 优先级等选择都标注在各自函数文档字符串里，视为待真实消费者验证的开放问题，见
> CHANGELOG.md Batch 18 条目——B19 未改动这些规则，用户明确要求"按已完成的版本继续"。
> dense 状态数组、独立 entry/exit 数组和稀疏事件流
> 是不同契约；详见[领域实现调研](../research/domain-implementation-survey.md#4-signals)。
> B19 新增 `signals.alpha`（`AlphaOutput` 契约 + `combine_alpha_outputs`，LEAN
> Algorithm Framework 风格的置信度加权组合），同一例外准入下的 Tier 2 函数，见
> CHANGELOG.md Batch 19 条目。

## 定义

信号是从指标、因子或预测中得到的方向、入场、退出、持有或目标强度表达。它比因子更接近交易意图，但还不是订单。

该命名与 `analysis_v2.signals`、vectorbt `signals` 和 LEAN Alpha/Insight 层的职责接近。

## 已实现公共 API

以下函数已随 1.0 发布（权威列表见 [`migration/catalog.yaml`](../migration/catalog.yaml)）。
冲突、反手、tie-break 等语义以各函数文档字符串为准。

```python
cross_above(left, right)
cross_below(left, right)
threshold_signal(values, lower=None, upper=None)
top_k_signal(scores, k, *, long=True)
long_short_quantiles(scores, long_quantile, short_quantile)
hold_signal(entries, exits=None, periods=None)
debounce_signal(signal, min_gap)
combine_signals(signals, weights=None, method="vote")
```

## 对象边界

```text
Factor/Indicator → Signal → Target Weight → Trade/Order
```

- Signal 可以是 bool、方向值 `{-1, 0, 1}` 或连续强度；
- Position sizing 属于 portfolio；
- 目标到交易差额属于 execution；
- 策略负责选择并组合这些函数。

## 不包含

- 命名策略；
- 信号调度和实时扫描；
- Signal Registry；
- 组合权重与风险预算；
- 订单提交和账户状态。

## 无状态要求

需要持有期或去抖时，状态通过完整序列计算，或显式作为参数传入并返回。函数不保存上次信号。

## 测试重点

- cross 的边界和 NaN；
- top-k 并列值；
- entry/exit 冲突；
- 持有期 off-by-one；
- 不使用未来 observation；
- bool、方向和连续强度类型稳定。
