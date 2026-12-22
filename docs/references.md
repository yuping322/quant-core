# 开源项目对照

`quant-core` 不做另一套 Qlib、LEAN 或 NautilusTrader。它定位在这些平台可以共同调用的底层计算层。

> 本页是来源索引，不是 API 或模块边界的证据。相同目录名在不同项目中可能表示纯函数、
> 向量化仿真器或有状态交易引擎。逐项源码观察、版本和对当前候选的修正见
> [领域实现调研](research/domain-implementation-survey.md)。

## NumPy / SciPy / pandas / statsmodels

主要借鉴：

- 普通函数和小型算法对象；
- 调用者持有数据和流程；
- 输入输出可以单独理解；
- 不要求初始化平台；
- 算法与 I/O 分离。

这组项目是 `quant-core` 形态上最重要的参考。

- [NumPy](https://numpy.org/doc/stable/)
- [SciPy](https://docs.scipy.org/doc/scipy/)
- [pandas](https://pandas.pydata.org/docs/)
- [statsmodels](https://www.statsmodels.org/stable/)

## Qlib

参考其数据表达式、ML feature 组织、因子评价和组合算法，但不复制 Workflow、Recorder、数据准备和完整研究平台。Qlib 把 Alpha158/Alpha360 的模型输入字段分组称为 `feature`；这是机器学习数据集语义，不等于 core 应建立一个宽泛的 `features` 模块。

- [Qlib Data Layer](https://qlib.readthedocs.io/en/latest/component/data.html)
- [Qlib package structure](https://github.com/microsoft/qlib/tree/main/qlib)
- [Qlib Alpha handlers](https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/handler.py)

初步定位（不能据此直接准入 API）：

```text
Qlib time/data expressions  → quant_core.timeseries / indicators
Qlib Alpha feature fields   → quant_core.factors 的输出可作为这些输入
Qlib contrib.evaluate       → quant_core.evaluation
Qlib portfolio algorithms   → quant_core.risk / portfolio
Qlib workflow/recorder      → 不属于 quant-core
```

## LEAN

参考 `Indicators` 以及 Algorithm Framework 中 `Alphas / Portfolio / Risk / Execution` 的职责分离，但不实现 Framework 或交易节点。

- [LEAN Algorithm Framework](https://www.quantconnect.com/docs/v2/writing-algorithms/algorithm-framework/overview)
- [LEAN Framework source](https://github.com/QuantConnect/Lean/tree/master/Algorithm.Framework)
- [LEAN Indicators source](https://github.com/QuantConnect/Lean/tree/master/Indicators)

初步定位（LEAN 的 Framework 阶段不等于本项目的纯函数边界）：

```text
Indicators              → quant_core.indicators
Alpha/Insight transforms→ quant_core.signals 的部分纯计算
Risk models/math        → quant_core.risk
Portfolio math/models   → quant_core.portfolio
Fee/slippage models     → quant_core.execution
Holdings/PnL math       → upper-layer execution/accounting frameworks (not quant-core since 1.0)
Algorithm runtime       → 不属于 quant-core
```

## NautilusTrader

其源码和文档使用 `indicators`、`analysis`、`portfolio`、`risk`、`execution` 和 `backtest`
等术语，但这些组件包含持仓状态、订单路由、RiskEngine、ExecutionEngine、Cache 和消息总线。
它能证明术语存在，也能揭示需要外置的状态与基础设施，不能证明同名模块在本项目中应有相同
职责。

- [NautilusTrader Architecture](https://nautilustrader.io/docs/latest/concepts/architecture/)
- [NautilusTrader crates](https://github.com/nautechsystems/nautilus_trader/tree/develop/crates)

## Zipline

Zipline 的 Pipeline 直接使用 `factors`，并在 finance 下区分 execution、ledger、commission 和 slippage。`quant-core` 采用 `factors` 和 `execution`；但使用 `accounting` 而不是 `ledger`，因为核心不持久保存流水。

- [Zipline Pipeline Factors](https://github.com/stefan-jansen/zipline-reloaded/tree/main/src/zipline/pipeline/factors)
- [Zipline Finance](https://github.com/stefan-jansen/zipline-reloaded/tree/main/src/zipline/finance)

## vectorbt

vectorbt 分开组织 `indicators`、`signals`、`portfolio`、`returns` 和 `data`。这支持 indicator、signal 和 portfolio 不是同一种 feature 的判断；其 data 下载能力则不进入本项目。

- [vectorbt package structure](https://github.com/polakowo/vectorbt/tree/master/vectorbt)

## PyPortfolioOpt / empyrical / Alphalens

PyPortfolioOpt 把 `risk_models` 与 expected returns、objectives、efficient frontier 分开，说明
风险估计可作为优化输入独立讨论；但它默认对部分协方差年化并修复 PSD，`max_sharpe` 还会做
变量替换，不能只借目录结构复制函数签名。empyrical 和 Alphalens 是绩效/因子评价的口径
参考，不是默认值的权威来源。

- [PyPortfolioOpt source](https://github.com/robertmartin8/PyPortfolioOpt/tree/main/pypfopt)
- [empyrical source](https://github.com/quantopian/empyrical/tree/master/empyrical)
- [Alphalens source](https://github.com/quantopian/alphalens/tree/master/alphalens)

## CVXPY

CVXPY 等成熟求解器作为 `portfolio` 的可选数值后端。核心提供简单输入整理、结果校验和金融常用目标，不重新开发通用 solver。

- [CVXPY](https://www.cvxpy.org/)

## 不采用的参考方向

- MLflow Run/Artifact/Registry：属于调用方基础设施。
- Airflow/Prefect/Dagster：属于工作流层。
- Kafka/Redis：属于 runtime/infrastructure。
- Feast Feature Store：属于数据服务和注册层。
- Broker SDK：属于 adapter。
