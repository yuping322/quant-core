# Backtest：`quant_core.backtest`

> 状态：B18 已实现 `backtest_weights`/`rebalance_backtest`/`compare_paths`/
> `reconcile_vectorized_and_event_results`（见 [`migration/catalog.yaml`](../migration/catalog.yaml)），
> 在 ADR-0004 两消费者证据**未齐备**时的显式例外准入下（用户 2026-09-08 拍板）。
> **1.0**：`fold_events` 已移出公共 API（事件折叠由上层框架承担）。
> `compare_paths`/`reconcile_vectorized_and_event_results` 本身是确定型组合子，
> 无业务口径；`backtest_weights`/`rebalance_backtest` 的 `lag=1` 默认与换手口径选择见
> CHANGELOG.md Batch 18 条目。`lag=1` 仍不能替代 decision/order/fill/valuation 的
> 完整时间线，向量化与事件回测也只在限定条件下等价；详见[领域实现调研](../research/domain-implementation-survey.md#10-backtest)。
> **B20 修复**：`rebalance_backtest` 之前把 resample 标签（如自然月末）直接 reindex 到
> `prices.index`，标签落在非交易日（如周末）时会被静默丢弃，导致新目标要等到下一个恰好落在
> 交易日的标签才生效；同时它把同一个常数目标权重逐日重新喂给 `backtest_weights`，实际是"每日
> 再平衡到目标"而不是文档声称的"held with drift"（换仓间隔期内权重从不随价格漂移）。两者均已
> 修复：标签先并入 `prices.index` 的并集再前向填充，换仓识别改用调仓事件的序号而非权重数值是否
> 变化（同一数值的重新下达仍算一次真实调仓）。`tests/integration/test_end_to_end_pipeline.py`
> 现在端到端验证向量化路径与逐笔 fill+accounting 事件路径的净值在浮点精度下完全一致——这是
> 上面"限定条件下等价"的一个具体、可复现的证据，不是新的普遍保证。

## 定义

用历史输入按明确的时间顺序组合 `quant-core` 组件，产生可复算的参考回测结果。采用 `backtest` 而不是 `simulation`，因为前者直接表达量化语义，也与 Qlib、NautilusTrader 和常见研究工具一致。

本模块是薄组合层，不是 Runtime 或研究平台。删除它不应影响其他算法模块。

## 已实现能力

向量化回测明确采用：目标权重相对总组合价值（含现金）漂移、现金收益为零、缺失价格拒绝、
首次观察期无历史换手，以及正数交易成本从毛收益中扣除。

### 向量化参考函数

```python
backtest_weights(weights, returns, *, costs=None, lag=1)
rebalance_backtest(prices, target_weights, *, frequency, cost_model=None)
```

### 路径比较

```python
compare_paths(*equity_curves)
reconcile_vectorized_and_event_results(vectorized, event_driven, tolerance)
```

## 输入责任

调用方提供完整、已经加载的数据、日历、信号、目标权重、费用参数和初始状态。回测函数不寻找策略、不下载数据、不读取配置，也不把结果写入 Run 目录。

## 不包含

- Strategy、Runtime、Clock、EventBus 或 Scheduler；
- 数据加载、缓存和 artifact 管理；
- 参数搜索和实验追踪；
- paper/live 运行模式；
- 报表、审批和发布流程。

## 测试重点

- observation、decision、order eligibility、fill 和 valuation 的时间线无 look-ahead；
- 交易成本、现金和持仓守恒；
- 向量化与事件折叠在简化条件下等价；
- 改变未来数据不影响过去结果；
- 空仓、停牌、缺失价格和最后一期处理；
- 相同输入产生逐位一致的结果。
