# 组件索引

`quant-core` 是一个 Python 库，不是平台。组件之间只通过普通函数参数、返回值和少量不可变 dataclass 组合。

## 组件文档

1. [Time Series](domains/01-timeseries.md)
2. [Indicators](domains/02-indicators.md)
3. [Factors](domains/03-factors.md)
4. [Signals](domains/04-signals.md)
5. [Evaluation](domains/05-evaluation.md)
6. [Risk](domains/06-risk.md)
7. [Portfolio](domains/07-portfolio.md)
8. [Execution](domains/08-execution.md)
9. [Accounting](domains/09-accounting.md)
10. [Backtest](domains/10-backtest.md)
11. [Market Rules](domains/11-market-rules.md)
12. [Attribution](domains/12-attribution.md)

> **1.0 边界**：`quant_core.accounting`、`quant_core.runtime` 与 `backtest.fold_events` 等事件折叠 API 已移出本库公共面；[Accounting](domains/09-accounting.md) 与 [ADR-0007](decisions/0007-thin-runtime-kernel.md) 文档仅作历史参考。

## 公共设计

- [设计总览](architecture.md)
- [模块命名与边界](naming.md)
- [API 设计](api-design.md)
- [工程质量](quality.md)
- [版本与数值语义](versioning.md)
- [实施路线图](roadmap.md)
- [开源项目对照](references.md)
- [数值口径对照：quant-core vs 公开库](numerical-comparison.md)
- [领域实现调研：先观察，再设计 API](research/domain-implementation-survey.md)
- [迁移清单](migration/inventory.md)
- [迁移技术方案](migration/plan.md)
- [详细技术方案](migration/technical-spec.md)
- [因子无状态核心：技术方案](migration/factor-core-plan.md)

## 架构决策

- [ADR-0001：无状态函数核心](decisions/0001-stateless-functional-core.md)
- [ADR-0002：单一 Python 包](decisions/0002-single-package.md)
- [ADR-0003：I/O 和业务逻辑外置](decisions/0003-io-and-business-outside.md)
- [ADR-0004：消费者驱动的能力准入](decisions/0004-consumer-driven-admission.md)
- [ADR-0005：交易所规则作为独立模块](decisions/0005-market-rules-module.md)
- [ADR-0006：按正确性来源分档的准入](decisions/0006-admission-tiers.md)
- [ADR-0007：薄运行时内核（1.0 已废止）](decisions/0007-thin-runtime-kernel.md)
