# ADR-0002：采用单一 Python 包

- 状态：Accepted
- 日期：2026-09-04

## 决策

所有组件作为一个 `quant-core` wheel 发布，import namespace 为 `quant_core`。

```text
quant_core.timeseries
quant_core.indicators
quant_core.factors
quant_core.signals
quant_core.evaluation
quant_core.risk
quant_core.portfolio
quant_core.execution
quant_core.backtest
quant_core.market_rules
quant_core.attribution
```

（`quant_core.accounting` 于 1.0.0 移出公共 API，账务状态转移由上层交易/执行框架承担。）

不为每个组件创建独立 wheel，也不建设 workspace 发布系统。

共享类型不形成 `types` 领域。确有跨模块需要时，使用内部 `_typing`、`_results`，避免调用方先学习一套统一对象模型。

## 原因

- 组件细粒度、无状态、依赖关系简单；
- 当前没有独立团队和发布周期；
- 单一安装体验更像通用工具库；
- 模块边界已经足以控制耦合。

如果未来某个模块形成明显不同的语言、依赖或发布周期，再按实际证据拆包。
