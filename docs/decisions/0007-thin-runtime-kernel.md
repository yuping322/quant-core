# ADR-0007：在 quant-core 内允许薄运行时内核

- 状态：Superseded（1.0.0 起 `quant_core.runtime` 已从公共 API 移除；本文档仅作历史记录）
- 日期：2026-09-10
- 关联：[ADR-0003](0003-io-and-business-outside.md)

## 决策

`quant-core` 可以提供 `quant_core.runtime`，但只限于无 I/O、无业务语义的薄内核：

- 校验外部传入的 StrategyBundle 双回执和不可变身份；
- 调用消费者提供的 Adapter loader；
- 将消费者自己的 Request、Context 和 Result 原样传递；
- 为加载和执行异常补充策略身份。

ETF、SAA 和账户应用仍分别拥有自己的 Request、Result、DataView、调度、组合、账本、
paper/live 生命周期和交易执行。`quant_core.runtime` 不 import 这些项目，也不读取 Bundle
文件；Bundle 构建和静态验证仍由独立合同包或消费者侧负责。

## 约束

1. runtime 子包不得依赖 pandas、网络 SDK、数据 provider、broker 或应用仓库；
2. 不在 core 中定义 ETF/SAA 的业务模型；
3. 不在 core 中保存跨调用账户、任务或市场状态；
4. 运行前必须同时检查 `BundleValidationReceipt` 和 `ConsumerIntegrationReceipt`；
5. loader 只在回执通过后调用；
6. 统一的是门禁和调用骨架，不是策略运行协议。

## 后果

应用模板可以复用同一套 fail-closed 运行入口，ETF/SAA 仍可保持业务差异。
原 ADR-0003 中排除的是完整业务运行时；本 ADR 明确了薄协议内核的边界，不引入
Engine、Manager、Service、Scheduler 或 Registry。
