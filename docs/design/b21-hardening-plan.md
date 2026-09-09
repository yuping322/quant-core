# B21 加固批次设计文档：A 股参考策略与端到端场景矩阵

> 状态：**设计提案，未开工**。本文不描述已有实现，描述的是要建什么、为什么这么建、
> 以及如何判定建完了。开工前需要就"开放问题"一节的三个决策点达成一致。
>
> 前置阅读：[ADR-0004 消费者驱动准入](../decisions/0004-consumer-driven-admission.md)、
> [ADR-0005 market_rules](../decisions/0005-market-rules-module.md)、
> [ADR-0006 准入分层](../decisions/0006-admission-tiers.md)、
> [CHANGELOG.md](../../CHANGELOG.md) 的 Batch 18/19/20 条目。

---

## 1. 为什么要做这件事

截至 B20，quant-core 有 **222 个公开函数、1366 个自有测试、325 个跨仓库差分测试**，全绿。
但 [`migration/catalog.yaml`](../migration/catalog.yaml) 里 **只有 3 个函数有真实消费者**：

| 函数 | 消费者 |
|---|---|
| `evaluation.performance.cumulative_nav` | short-alpha-admission |
| `evaluation.performance.drawdown_series` | short-alpha-admission |
| `risk.covariance.project_psd` | factor-portfolio-engine |

剩下 219 个函数，**只被 quant-core 自己写的测试验证过**。这带来两类风险，都不是单函数
单元测试能覆盖的：

**风险一：跨阶段口径冲突。** 单个函数各自正确，串起来结果却是错的。B20 的审计已经证明
这类 bug 真实存在且逃过了 1345 个单元测试——`rebalance_backtest` 的月末标签落在周末就
静默丢失、文档写"持仓漂移"实现却是"每日再平衡"。这两个 bug 单看任何一个函数都"没问题"。

**风险二：语义选择无人验证。** `signals`/`accounting`/`market_rules`/`backtest` 是在
ADR-0004 的"两个真实消费者"证据**未齐备**时显式例外准入的（见 CHANGELOG Batch 18）。
均价法记账、`hold_signal` 的冲突优先级、涨跌停的 tolerance 形式——这些都是拍板定的业务
口径。**拍板本身没问题，问题是至今没有任何真实策略跑过它们。**

B21 的目的不是加功能，是**造一个足够真实的消费者，把这 219 个函数逼到真实使用场景里**，
让口径冲突在我们自己的 CI 里暴露，而不是在别人接入时暴露。

### 已经发现的两个真实冲突（写本文档时核对代码发现的）

这两条不是假设，是现在就存在的、会让迁移者算出不同净值的差异：

**冲突 A：执行延迟的 bar 数不一致。**
`analysis_v2/backtesting/strategy_runner.py::execute_weights` 的实现是：

```python
executed = w.shift(execution_lag).fillna(0.0) if execution_lag else w
gross_returns = (executed.shift(1).fillna(0.0) * r).sum(axis=1)
```

默认 `execution_lag=1` 时，从决策到吃到收益一共延迟 **2 根 bar**（源码注释明确说这是
"intentional double-shift"，自 ADR-0004 起的既定语义）。而 quant-core 的
`backtest.vectorized.backtest_weights(lag=1)` 只延迟 **1 根**。

**后果**：任何人把 analysis_v2 的策略搬到 quant-core，用"看起来对应"的 `lag=1`，会得到
一条系统性错位一天的净值曲线，且不会报错。这必须在 B21 里定论：要么 quant-core 提供
对齐用的参数/文档，要么明确记录两套约定并给出换算规则。

**冲突 B：`side` 参数的语义相反。**
- SAA `_exit_tradable(bar, side="long")` 的 `side` 指**被平掉的持仓方向**，"平多"=卖出，
  查的是**跌停价**。
- quant-core `market_rules.tradable_mask(side="long")` 的 `side` 指**交易方向**，"做多"=买入，
  查的是**涨停价**。

同名参数、同样的取值、相反的含义。现有差分测试
（`tests/differential/market_rules/test_tradability_vs_short_alpha_admission.py`）已经正确处理并
在模块文档字符串里写明了这个映射，**但这个陷阱只在测试注释里，没有在函数签名或
[11-market-rules.md](../domains/11-market-rules.md) 的显著位置警示**。参考策略是第一个会真
正踩到它的调用方。

---

## 2. 目标与非目标

### 目标

1. 在 `tests/` 下建一个 **A 股日频 long-only 参考策略**，完整走通
   `PIT universe → Alpha → Signal → Weight → Market Rule → Fill → Accounting → Backtest → Attribution`，
   全程只调用 quant-core 公开函数，不自己重写任何数学。
2. 同一策略同时走**向量化**与**事件会计**两条独立代码路径，在明确定义的条件下要求净值
   **逐期一致**（判据分层见 §5）。
3. 用一套**合成但精确构造**的数据集，覆盖 7 类 A 股特有场景：周末/月末、停牌、涨停、跌停、
   T+1、分红、拆股、退市。每个场景都有可手算的期望行为和明确断言。
4. 把 analysis_v2 / short-alpha-admission / factor-portfolio-engine 三个仓库拉进同一套
   验证：能对齐的对齐，对不齐的**把差异写成文档并给出换算规则**，不留模糊地带。
5. 产出一份"真实消费者证据"，让 Batch 18 那批 Tier 2 例外准入的语义选择第一次被真实
   使用场景检验。

### 非目标（明确不做）

- **不做真实行情数据依赖**。参考策略用仓库内固化的合成数据，CI 里必须能离线跑（ADR-0003：
  I/O 在核心之外）。真实数据只做可选的本地冒烟层。
- **不做策略收益优化**。参考策略的信号好不好赚钱完全无关，它只是一个"能触发所有代码路径的
  载体"。任何"这个策略夏普太低"的评论都不是本项目要解决的问题。
- **不引入 Runtime/Scheduler/EventBus**。参考策略是测试代码，不是新模块，
  [architecture.md](../architecture.md) 的"backtest 只是参考组合函数，不是 Runtime"约束继续有效。
- **不在本批次做 FIFO/Decimal 记账**。如果场景矩阵证明均价法不够用，那是本项目的**产出结论**，
  实现留给后续批次。

---

## 3. 参考策略规格（RS-1）

设计原则：**简单到可以在纸上手算，复杂到能触发每一个阶段**。

| 项 | 取值 | 理由 |
|---|---|---|
| 标的池 | 20 只合成股票 `S00`–`S19` | 够横截面排序，又能整表打印出来人工核对 |
| 区间 | 2024-01-02 ~ 2024-04-30，约 78 个交易日 | 跨 4 个月末、含春节长假空档、够 3 次调仓 |
| 频率 | 日频 | A 股主流研究频率；也是三个业务仓库的共同频率 |
| 方向 | long-only、满仓（权重和=1） | 避免融券/保证金语义，把复杂度留给市场规则 |
| 信号 | 3 日动量（`indicators` 现成函数）→ 横截面 rank | 确定性、无参数争议、可手算 |
| 选股 | `signals.ranking.top_k_signal(k=5)` | 触发 tie-break 分支 |
| 权重 | `portfolio.weights.equal_weight` | 等权最容易手算；`scoring.*` 留给变体用例 |
| 调仓 | 月末（`frequency="ME"`） | **故意**触发月末落周末场景 |
| 成本 | 佣金 3bp + 印花税 5bp（卖出） | 与 analysis_v2 `DEFAULT_COSTS` 对齐，便于差分 |
| 手数 | 100 股整手（`round_lots(method="toward_zero")`） | A 股实际约束；也触发取整误差 |
| 初始资金 | 1,000,000 | 够买 5 只票的整手，不会因资金太小失真 |

**合成价格的构造方式**：不用随机游走，用**分段确定性函数**（趋势段 + 阶跃 + 平台），
这样每个场景的触发点都落在人为指定的日期上，出错时能一眼定位。价格序列与全部事件表
（停牌/涨跌停/分红/拆股/退市）固化为仓库内的 CSV/JSON fixture，
用与 [golden 测试](../quality.md) 相同的 `QUANT_CORE_UPDATE_GOLDEN=1` 机制再生。

---

## 4. 双路径架构

```text
                          ┌─────────────────────────────┐
        合成数据 fixture ──►│  阶段 1-4（两条路径共用）      │
        (价格/事件/日历)    │  PIT universe → Alpha →      │
                          │  Signal → 目标权重            │
                          └──────────────┬──────────────┘
                                         │ target_weights (date × symbol)
                        ┌────────────────┴────────────────┐
                        ▼                                 ▼
        ┌───────────────────────────┐      ┌──────────────────────────────┐
        │ 路径 A：向量化              │      │ 路径 B：事件会计               │
        │ backtest_weights /        │      │ 逐日循环：                     │
        │ rebalance_backtest        │      │  market_rules 过滤            │
        │                           │      │  → target_quantities         │
        │ 输入：realized_weights     │      │  → round_lots                │
        │ （注意：不是 target！）      │      │  → fill_at_price             │
        │                           │      │  → apply_fill / apply_dividend│
        │ 输出：nav_A               │      │  → portfolio_equity           │
        │                           │      │ 输出：nav_B, realized_weights │
        └───────────────┬───────────┘      └──────────────┬───────────────┘
                        │                                 │
                        └──────────►  一致性判据  ◄────────┘
                                    （见 §5 分层）
```

**关键设计点**：路径 A 消费的是路径 B 产出的 `realized_weights`，**不是**阶段 4 的
`target_weights`。原因见下节。

---

## 5. 一致性判据（本项目最核心的设计）

天真的做法是"两条路径都从 target_weights 出发，要求净值相等"。**这个判据是错的，一旦
引入摩擦就必然失败**，因为向量化路径根本没有"这笔交易被拒绝"的概念——它不知道涨停、
不知道 T+1、不知道整手取整。

所以判据必须分三层：

### L0：无摩擦严格一致（已由 B20 达成）

关闭全部市场规则、手数取整、费用，两条路径从同一 `target_weights` 出发，要求
`nav_A == nav_B` 逐期误差 `< 1e-9`。

现状：[`tests/integration/test_end_to_end_pipeline.py`](../../tests/integration/test_end_to_end_pipeline.py)
已经证明这一层成立（实测最大偏差 2.2e-16）。B21 只需把它扩展到 RS-1 的完整规模。

### L1：有摩擦一致（B21 的主要工作）

打开全部摩擦。路径 B 逐日执行并**输出它实际实现的权重** `realized_weights`
（= 每日收盘持仓市值 / 总权益）。然后把 `realized_weights` 喂给路径 A，要求
`nav_A == nav_B` 逐期误差 `< 1e-9`。

这一层验证的是：**"给定实际持有的权重路径，向量化的收益数学与逐笔记账的收益数学等价"**。
它排除的是收益/成本计算本身的错误，而不掩盖执行差异。

> **这一层会暴露第一个 API 缺口**：目前 quant-core **没有**"把市场规则/T+1/整手约束
> 施加到目标权重上、产出可实现权重"的函数。参考策略必须在测试代码里自己实现这个
> 编排逻辑。这是预期中的发现，不是缺陷——但它是一个明确的 API 候选，见 §9 开放问题 1。

### L2：可解释偏差（target vs realized）

`target_weights` 与 `realized_weights` 的差，必须能**逐笔归因到具体原因**，且每个原因
都有对应的场景用例：

```
target - realized = Σ(涨停拦截) + Σ(跌停拦截) + Σ(停牌拦截)
                  + Σ(T+1 未解禁) + Σ(整手取整) + Σ(最小金额过滤)
```

断言方式：路径 B 每次拒单都记一条 `RejectionRecord(date, symbol, reason, blocked_quantity)`，
测试断言"拒单账本能完整解释权重差"，且**每一种 reason 在整个回测里至少出现一次**
（否则说明场景矩阵没真正触发该分支，测试是假绿）。

---

## 6. 场景矩阵

每个场景：**怎么构造 → 触发哪些代码 → 期望行为 → 断言 → 已知缺口**。

### SC-1 周末 / 月末落非交易日

- **构造**：调仓频率 `"ME"`，让 2024-03-31（周日）成为月末标签；下一交易日 2024-04-01。
- **触发**：`backtest.vectorized.rebalance_backtest` 的标签并集前向填充逻辑（B20 修复点）。
- **期望**：月末目标在 4-01 生效，不被丢弃。
- **断言**：`realized_weights.loc["2024-04-01"]` 等于 3 月末的新目标；4-01 的换手 > 0。
- **缺口**：无（B20 已修）。本场景是**回归保护**，防止修复被改回去。

### SC-2 停牌

- **构造**：`S03` 在 2024-02-05 ~ 02-07 连续 3 日 `volume=0`；期间无价格更新（沿用停牌前收盘价）。
- **触发**：`market_rules.tradability.is_buyable/is_sellable` 的 `block_suspended` 分支。
- **期望**：停牌期间既不能买入也不能卖出；持仓保留、按停牌前价格估值；复牌首日可交易。
- **断言**：停牌 3 日 `S03` 的成交笔数为 0；拒单账本有 3 条 `reason="suspended"`；
  停牌期间 `portfolio_equity` 中 `S03` 的市值不变。
- **缺口**：**停牌期间的收益该记 0 还是记 NaN？** 现在
  `prices.pct_change().fillna(0.0)` 会记 0（视同没波动）。这个口径与三个业务仓库是否一致
  需要在 §8 差分里核对。

### SC-3 涨停（买不进）

- **构造**：`S07` 在 2024-02-20 收盘价 = `up_limit`（触发 `close >= up_limit * (1 - 0.001)`）。
- **触发**：`is_buyable` 的 `block_limit_up` 分支。
- **期望**：当日新增买入被完全拒绝，已有持仓不受影响；次日限制解除后补买。
- **断言**：2-20 `S07` 买入量 = 0，`realized_weights` 保持前一日水平；拒单 `reason="limit_up"`；
  2-21 补齐到目标。
- **缺口**：**补买的时机与数量是策略层决策**（当天放弃 vs 顺延到次日）。参考策略选
  "顺延，按最新目标重算"，并在文档里标注这是 RS-1 的选择而非 quant-core 的规定。

### SC-4 跌停（卖不出）

- **构造**：`S11` 在 2024-03-12 收盘价 = `down_limit`。
- **触发**：`is_sellable` 的 `block_limit_down` 分支。
- **期望**：当日减仓/清仓被拒绝，被迫持有到次日。
- **断言**：3-12 `S11` 卖出量 = 0；组合被动超配 `S11`；`reason="limit_down"`；
  次日完成卖出。
- **缺口**：与 SC-3 同源——**被迫超配期间要不要缩减其他仓位以维持满仓？** RS-1 选"不缩减，
  容忍权重和 < 1（差额记为现金）"，理由是这是最不发明规则的做法。

### SC-5 T+1 当日买入不可卖

- **构造**：某调仓日买入 `S15`，次日目标要求清仓 `S15`（信号反转），再次日才允许卖。
- **触发**：`market_rules.settlement.sellable_quantity`（`settlement_days=1`）。
- **期望**：买入当日 `sellable=0`；T+1 日起可卖。
- **断言**：买入当日尝试卖出被拒（`reason="t1_unsettled"`）；T+1 日成交。
- **缺口（重要）**：**`accounting.Position` 与 `sellable_quantity` 接不上。**
  - `accounting.types.Position` 是 `(quantity, avg_cost)`，**均价法、不带批次日期**；
  - `market_rules.sellable_quantity(lots, ...)` 需要 `[(trade_date, quantity), ...]` 批次列表。
  - 两者之间**没有桥梁**，消费者必须在 `AccountState` 之外自己再维护一份批次台账。
  - 这是 B21 必然暴露的第二个 API 缺口，处理方案见 §9 开放问题 2。

### SC-6 现金分红

- **构造**：`S02` 在 2024-03-05 除息，每股派 0.5 元；同日价格自然下跌约等额。
- **触发**：`accounting.ledger.apply_dividend` + `timeseries.universe.adjust_for_dividends`。
- **期望**：路径 B 现金增加 `quantity × 0.5`，持仓数量不变；路径 A 用复权价，两者净值一致。
- **断言**：除息日现金变动精确等于 `quantity * 0.5`；两路径净值仍满足 L1 判据。
- **缺口（重要）**：这是**最容易出现双算/漏算**的场景——路径 A 用复权价隐含了分红收益，
  路径 B 用未复权价 + 显式现金入账。**两者必须恰好等价，不能既复权又入账。**
  参考策略必须明确：路径 A 喂**后复权价**，路径 B 喂**未复权价 + 分红事件**。
  这个约定要写进 [10-backtest.md](../domains/10-backtest.md)。

### SC-7 拆股

- **构造**：`S05` 在 2024-04-10 执行 2:1 拆股。
- **触发**：`accounting.ledger.apply_split` + `timeseries.universe.adjust_for_splits`。
- **期望**：持仓数量翻倍、均价减半、总成本基不变；净值在拆股日无跳变。
- **断言**：`quantity * avg_cost` 拆股前后严格相等（B18 已有 property 测试，这里是集成层复核）；
  拆股日两路径净值差 < 1e-9；拆股后手数取整仍按 100 股。
- **缺口**：拆股后**零碎股**（如 150 股拆成 300 股没问题，但 1:2 反向拆股会产生 75 股）
  的处理未定义。RS-1 只测正向拆股，反向拆股列为已知未覆盖。

### SC-8 退市

- **构造**：`S18` 在 2024-04-22 退市，最后交易日 04-19，恢复率假设 0.3。
- **触发**：`timeseries.universe.delisting_return` + `dynamic_universe_mask` 的成分退出。
- **期望**：退市日按 `recovery_rate - 1 = -0.7` 记一次性损失，持仓清零，
  资金回到现金；此后 `S18` 不再进入 universe。
- **断言**：退市日组合收益 ≈ `weight_S18 × (-0.7)`；退市后 `S18` 权重恒为 0；
  `AccountState.positions` 不再含 `S18`。
- **缺口（重要）**：**quant-core 目前没有"把退市转成会计事件"的函数。**
  `delisting_return` 只返回一个标量收益率，`accounting.ledger` 里没有 `apply_delisting`。
  参考策略只能用"以 `last_price × recovery_rate` 卖出全部持仓"来模拟。
  是否需要 `apply_delisting` 是 §9 开放问题 3。

### 场景矩阵覆盖检查

测试必须断言：**7 类场景 × 每类至少 1 次触发**，用拒单/事件账本统计。这是防"假绿"的
关键——一个从没触发过涨停分支的测试，绿了也没有意义。

---

## 7. 目录结构与文件清单

```text
tests/
├── reference_strategy/                 # 新增：参考策略与场景矩阵
│   ├── __init__.py
│   ├── data/                           # 固化的合成 fixture（可再生）
│   │   ├── prices.csv                  # date × symbol 未复权收盘价
│   │   ├── prices_adjusted.csv         # 后复权价（路径 A 用）
│   │   ├── volume.csv                  # 含停牌 0 值
│   │   ├── limits.csv                  # up_limit / down_limit
│   │   ├── calendar.csv                # 交易日历（含春节空档）
│   │   ├── universe.csv                # 成分变更（含退市）
│   │   └── corporate_actions.json      # 分红 / 拆股 / 退市事件
│   ├── generate_fixtures.py            # 分段确定性构造，QUANT_CORE_UPDATE_GOLDEN=1 再生
│   ├── strategy.py                     # RS-1 阶段 1-4：universe→alpha→signal→target_weights
│   ├── execution.py                    # 路径 B：市场规则+T+1+整手+fill+accounting
│   ├── rejections.py                   # RejectionRecord 与拒单账本
│   ├── test_l0_frictionless.py         # L0：无摩擦严格一致
│   ├── test_l1_realized.py             # L1：有摩擦、realized 权重一致
│   ├── test_l2_attribution.py          # L2：target-realized 差异归因
│   ├── test_scenarios.py               # SC-1 ~ SC-8 逐场景断言
│   └── test_coverage_guard.py          # 场景触发计数守卫（防假绿）
├── differential/
│   └── reference_strategy/             # 新增：三仓库对齐
│       ├── test_vs_analysis_v2_execute_weights.py
│       ├── test_vs_saa_tradability_sequence.py
│       └── test_vs_fpe_constraints.py
└── golden/
    └── data/reference_strategy/
        └── rs1_nav.json                # RS-1 净值金标准（防未来意外漂移）

docs/
├── design/
│   └── b21-hardening-plan.md           # 本文
└── domains/
    └── 10-backtest.md                  # 需补：复权价 vs 现金入账的二选一约定
```

---

## 8. 三仓库同步验证

### 8.1 analysis_v2

| 对什么 | quant-core | analysis_v2 | 状态 |
|---|---|---|---|
| 执行核心 | `backtest_weights` | `execute_weights` | **已知冲突 A：延迟差 1 bar** |
| 成本假设 | 参考策略自带 | `cost_model.DEFAULT_COSTS` | 需对齐取值 |
| 归因 | `attribution.brinson_attribution` | `backtesting/attribution.py` | 已差分（B19），扩到序列级 |
| 涨跌停 | `market_rules.tradability` | `indicators/price_limit.py` | **输入形状不同**（价格 vs 百分比），不可直接对齐 |

**冲突 A 的处理方案（需拍板）**：
- 方案 1：参考策略调用 `backtest_weights(lag=2)` 对齐 analysis_v2 默认行为，并在
  [10-backtest.md](../domains/10-backtest.md) 写明"analysis_v2 的 `execution_lag=1` ≡
  quant-core 的 `lag=2`"换算表。**推荐**——不改 quant-core 语义，只补文档与换算。
- 方案 2：给 `backtest_weights` 加 `decision_to_return_lag` 参数显式表达两段延迟。
  更清楚，但改了公开 API 形状，需要 catalog 更新。
- 方案 3：认定 analysis_v2 的 double-shift 是历史包袱，不对齐。**不推荐**——它是 ADR-0004
  起的既定语义且仍在生产使用，单方面判定它错会让迁移无从下手。

### 8.2 short-alpha-admission

| 对什么 | 状态 |
|---|---|
| `_exit_tradable` vs `is_buyable`/`is_sellable` | 已有点级差分（B18）。B21 扩展为**整条 bar 序列**逐日对齐 |
| `cumulative_nav` / `drawdown_series` | 已是真实消费者，B21 用参考策略净值再验一次 |
| `side` 语义反转（冲突 B） | 需在 `tradable_mask` 的 docstring 与 11-market-rules.md **显著位置**加警示 |

### 8.3 factor-portfolio-engine

| 对什么 | 状态 |
|---|---|
| `project_psd` | 已是真实消费者 |
| `portfolio.optimization` 的约束族 | FPE `packs/stock_target_v1/solver.py` 有独立约束实现，可作 oracle。B21 用同一组约束/协方差跑两边，对比权重 |
| CI 覆盖 | **FPE 从未在 CI 中 checkout 过**（见 §10 Phase 0） |

---

## 9. 开放问题（开工前需要决策）

### 问题 1：要不要把"目标权重 → 可实现权重"做成 quant-core 函数？

L1 判据需要一个编排层：施加市场规则 + T+1 + 整手 + 最小金额，产出可实现权重。

- **方案 A（推荐先做这个）**：留在参考策略测试代码里，不进 `src/`。
  理由：这个编排的每一步顺序都是业务口径（先整手还是先过滤最小金额？被拒后要不要
  重新分配到其他票？），正是 ADR-0004 要求"两个真实消费者"才能准入的东西。
  B21 的产出恰恰是**第一个**消费者证据，不该在同一批次里既造证据又用它准入。
- **方案 B**：直接加 `execution.feasibility.apply_constraints(...)`。
  快，但会重演 Batch 18 的模式——在证据不足时拍板业务口径。

### 问题 2：T+1 批次台账放哪？

- **方案 A（推荐）**：维持现状。批次台账是消费者责任，但必须在
  [09-accounting.md](../domains/09-accounting.md) 和 `accounting/types.py` 的模块文档字符串里
  **显式写明**"均价法 `Position` 不带批次日期，T+N 约束需要调用方自备台账，
  见 `market_rules.sellable_quantity`"。现在这句话哪里都没有。
- **方案 B**：加 `accounting.lots` 子模块，提供 `LotLedger` 值对象。
- **方案 C**：给 `Position` 加可选 `lots` 字段。**不推荐**——会让均价法和批次法的边界模糊。

### 问题 3：要不要 `apply_delisting`？

退市在会计上是"以某个恢复价强制平仓"，用现有 `apply_fill` 完全能表达
（`Fill(symbol, -quantity, last_price * recovery_rate)`）。

- **方案 A（推荐）**：不加函数，在 09-accounting.md 写明这个惯用法。
- **方案 B**：加 `apply_delisting(account, symbol, *, recovery_rate, last_price)` 语法糖。

> 三个问题的共同倾向都是"**先不加 API，先把缺口写进文档**"。理由是 B21 的价值在于
> **产生证据**，而不是在证据产生的同一刻就消费它。等参考策略跑起来、真实业务仓库接入时，
> 再看哪个缺口是真痛点。

---

## 10. 分阶段实施计划

每个 Phase 一个 PR，各自独立可合并、CI 必须绿。

### Phase 0：基础设施补齐（最小、先做）

- 给 CI 的 `full-oracle` job 加 factor-portfolio-engine 的 checkout（secret +
  步骤），沿用 analysis_v2 / short-alpha-admission 既有的
  "secret 不直接出现在 `if:`" 模式（见 [ci.yml](../../.github/workflows/ci.yml) 注释）。
- 确认 `SHORT_ALPHA_ADMISSION_CHECKOUT_TOKEN` 已配置。
- **验收**：`check_catalog.py --require source consumers` 在 CI 里对三个仓库全部真实执行，
  不再有 SKIP。
- **规模**：小（~半天）

### Phase 1：合成数据集 + RS-1 骨架 + L0

- `generate_fixtures.py` + 7 个 fixture 文件（此阶段只含"干净"数据，无事件）
- `strategy.py`（阶段 1-4）、`execution.py`（阶段 5-8，先关掉全部摩擦）
- `test_l0_frictionless.py`
- **验收**：L0 逐期误差 < 1e-9；78 个交易日 × 20 只票全程跑通
- **规模**：中（~2-3 天）

### Phase 2：场景矩阵（分两个 PR）

- **2a**：SC-1（周末月末）、SC-2（停牌）、SC-3（涨停）、SC-4（跌停）+ 拒单账本 + L2 归因
- **2b**：SC-5（T+1）、SC-6（分红）、SC-7（拆股）、SC-8（退市）+ L1 判据 + 覆盖守卫
- **验收**：8 个场景全部有断言且全部被触发至少一次；L1 逐期误差 < 1e-9；
  L2 权重差 100% 可归因
- **规模**：大（~4-6 天，SC-5/SC-6 最容易出问题）

### Phase 3：三仓库差分与口径定论

- `test_vs_analysis_v2_execute_weights.py`：定论冲突 A，写换算表
- `test_vs_saa_tradability_sequence.py`：序列级对齐 + 冲突 B 警示补文档
- `test_vs_fpe_constraints.py`：约束族对齐
- **验收**：三个仓库的差分测试在 CI（配齐 secret 后）`0 failed / 0 skipped`；
  所有对不齐的差异都有文档条目
- **规模**：中（~2-3 天）

### Phase 4：固化与收尾

- RS-1 净值金标准（golden fixture）
- `tests/reference_strategy` 接进 CI `core` job
- 更新 09-accounting.md / 10-backtest.md / 11-market-rules.md 的缺口与约定
- CHANGELOG B21 条目、roadmap 状态、catalog `consumers` 字段回填
- **验收**：全套检查绿；文档与代码一致
- **规模**：小（~1 天）

**总量估算：约 10–14 个工作日，6 个 PR。** 最大的不确定性在 Phase 2b（分红双算、
T+1 台账缺口）。

---

## 11. 完成判据（Definition of Done）

1. `pytest tests/` 全绿，含新增的 `tests/reference_strategy/`。
2. 三个 oracle 仓库全部配齐 secret 后，`pytest tests/differential` **0 failed / 0 skipped**。
3. L0 / L1 逐期误差 < 1e-9；L2 权重差 100% 归因到具名原因。
4. 8 个场景每个至少触发一次（由覆盖守卫测试强制）。
5. §9 的三个开放问题各有明确结论，写进对应 domain 文档。
6. 冲突 A（延迟 bar 数）与冲突 B（`side` 语义）在文档中有显式换算/警示。
7. `catalog.yaml` 的 `consumers` 字段回填——参考策略实际调用到的函数数量，
   应从 3 显著上升（预期 40+）。
8. `ruff` / `mypy` / `check_docs` / `check_catalog` 全绿。

---

## 12. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| 分红场景双算/漏算 | 净值错，且很隐蔽 | 用"复权价 vs 现金入账二选一"的显式约定 + 单独的守恒断言 |
| 合成数据构造得太"好"，绕开真实边界 | 假绿 | 覆盖守卫测试强制每个分支被触发；场景由人工指定日期而非随机 |
| 三仓库口径差异比预期多 | Phase 3 超期 | 差异**允许存在**，但必须写文档；不强求全部对齐 |
| L1 判据本身设计错误 | 整个项目白做 | Phase 1 先只做 L0（已被 B20 验证过的判据），L1 在 Phase 2b 才引入 |
| 参考策略被误当成"推荐策略" | 外部误用 | 文件头显著声明"仅为测试载体，不构成任何投资建议或策略推荐" |

---

## 13. 本文档的定位

本文是**提案**。批准后，它成为 B21 的执行依据；执行过程中如果 §9 的决策改变，
应回来改这份文档而不是让代码与文档分叉。B21 完成后，本文保留为设计记录，
实际状态以 [CHANGELOG.md](../../CHANGELOG.md) 和
[catalog.yaml](../migration/catalog.yaml) 为准（[roadmap.md](../roadmap.md) 的既定规则）。
