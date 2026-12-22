# 领域实现调研与现状核对（通俗详解版）

- 原调研日期：2026-09-04
- 修复复核日期：2026-09-07
- 当前基线：`quant-core@1.0.x`（2026-12 文档复核）
- 用途：解释分层逻辑、外部项目做法、当前完成度和下一步

## 修复后结论

原审计发现的阻断项已经闭环：远端遗漏的 9 个提交已快进到 `main`，golden 语料已纳入版本
控制，测试包可以由两种 pytest 启动方式稳定导入，ATR、回撤恢复期、分位数组和 neutralize
契约问题均已修复。BH、Newey-West、DSR、PBO、alpha/beta、Treynor 和 Ledoit-Wolf 的标准公共
API 已按独立公式或成熟库校正；旧仓库的非标准结果放在明确的 `legacy_` 或专名 API 中，供历史
结果复现。

1.0 公共 API 覆盖 `timeseries`、`indicators`、`factors`、`signals`、`evaluation`、`risk`、
`portfolio`、`execution`、`backtest`、`market_rules`、`attribution`（见
[`migration/catalog.yaml`](../migration/catalog.yaml)）。`accounting` 与 `runtime` 已于 1.0
移出本库；`backtest.fold_events` 同理。

本次复核（2026-12）以 CI 与 catalog 检查为准，不再沿用下方修复前快照中的模块缺失结论。

## 原始审计记录（修复前快照）

以下正文保留 2026-09-04 在 `6ca5fbe` 上的调查背景和问题发现，便于追溯修复缘由。其中使用
“当前未实现”“需要修复”等现在时的句子描述的是**修复前快照**，不代表上述复核后的状态。

## 一、这套架构到底想解决什么

### 1. `quant-core` 是计算器，不是交易系统

可以把 core 想成科学计算器：输入一段价格和窗口 20，返回 20 日均线。它不应该知道价格来自
哪里、今天是否生产日、某账户能否买 ST、券商是否拒单、结果写到哪个文件、策略是否通过准入。
后面这些需要外部状态或业务政策，应该由账户仓库负责。

### 2. 为什么有些函数可以现在写，有些必须等真实账户

ADR-0006 的判断问题只有一句：

> 两个团队独立实现它，会不会得到不同、但都合理的答案？

第一档是**确定型计算**。例如明确公式的均线、相关系数、最大回撤。团队可能写错，但不应该
各自发明业务口径。这类能力无需等两个消费者，但必须有独立正确答案：手算、论文或成熟库。

第二档是**语义型计算**。例如涨停差一分钱能否买、费用如何进已实现损益、分批买入后卖出使用
FIFO 还是平均成本、财报更正后取首次值还是最新值。它们没有唯一数学答案，必须先有两个真实
业务实现，再抽出真正相同的部分。

### 3. 外部开源项目能证明什么

外部项目可以告诉我们一个问题有哪些容易漏掉的维度，也可给确定型公式提供独立对照；但不能
自动证明本项目该复制对方接口。LEAN、Zipline、NautilusTrader、vectorbt 都有 execution 或
portfolio，但分别偏事件引擎、经纪模型、状态机和向量化仿真器。名字相同不等于边界相同。

### 4. 三个成熟度不要混在一起

| 状态 | 含义 |
|---|---|
| 调研候选 | 可能需要，但契约未定 |
| 已实现候选 | 有代码和部分测试，可继续核对 |
| 稳定公共 API | 公式、边界、独立基准、版本语义和 CI 全部闭环 |

当前 `indicators`、`factors`、`evaluation` 属于第二种，不应仅因已经 re-export 就称为稳定 API。

## 二、最新代码实现了什么

### `quant-core`

| 域 | 当前内容 | 判断 |
|---|---|---|
| `indicators` | 45 个公开指标/算子，包括 MA、EMA、RSI、MACD、ATR、KDJ、波动率和量价指标 | 方向正确；公式变体和边界证据不完整 |
| `factors` | rank、z-score、winsorize、demean、quantile bucket、行业 neutralize | 方向正确；存在文档/行为冲突和 tie 问题 |
| `evaluation` | 收益、年化、Sharpe、Sortino、回撤、IC、bootstrap、HAC、DSR、PBO、BH | 基础绩效较清楚；B4 方法学风险高 |

其余八个领域目前没有生产模块，领域文档中的签名仍只是候选清单。

### `investment-platform`

当前账户骨架的数据流是：

```text
合成行情
→ known_at 截断，只看决策时已知的数据
→ core 计算动量
→ core 做当日截面排名
→ 账户规则选前 N 名并等权
→ 账户的涨跌停、停牌、T+1、费用规则生成 Fill
→ 账户的 FIFO + Decimal 账本入账
→ 账户报告
→ core 计算回测绩效
```

这个依赖方向正确，尤其是账本没有调用 core，符合“语义先留在业务侧”。

## 三、当前实现的主要问题

### 阻断稳定发布

#### 1. Golden 测试没有 golden 值

Golden 相当于把今天认可的正确数字封存。以后公式或依赖升级导致数字变化，CI 会立即报警。
现在有 49 个测试，却没有 `tests/golden/data/`；而 `.gitignore` 又忽略全部 `data/` 目录。因此
CI 按设计一定失败，相当于装了报警器但没有接电。

#### 2. 完整测试不能正常收集

测试使用 `from tests.golden...` 和 `from tests.differential...`，但没有顶层
`tests/__init__.py`。当前环境直接执行 pytest 会先报导入错误。手工加 `PYTHONPATH=.` 能绕过，
但 CI 没有这样配置。

#### 3. 同源差分不是独立正确性证明

与 `analysis_v2` 相等能防止迁移时改变历史结果；如果旧代码本来有 bug，也会把 bug 原样搬来。
当前独立成熟库对照主要覆盖自写的正态/t 分布；指标未实际对照 TA-Lib，绩效未对照 empyrical，
neutralize/HAC/BH 未完成 statsmodels 对照。这不满足迁移清单自己的验收要求。

### 已确认的代码/契约问题

#### 4. ATR 恰好只有一个窗口时种子错误

Wilder ATR 的首个有效值应是前 `window` 个 true range 的平均数。代码只在
`len(data) > window` 时设置平均种子。例：TR 为 `[2, 3, 2]`、窗口 3，正确值 `2.3333`，
当前返回 `2.0`。

#### 5. 回撤只有一个恢复点时误报未恢复

净值 `[100, 90, 100]` 从谷底到恢复前高只需 1 期。当前代码要求找到超过一个恢复点才记录，
所以返回 `None`。

#### 6. `neutralize` 文档和行为相反

文档说“小于最小样本数原样返回”，实现留下全 NaN，测试又明确期待全 NaN。下游丢掉 NaN 与
继续使用原因子会产生完全不同的持仓，必须三者统一。

#### 7. `quantile_bucket` 没有按文档打破并列

文档说并列值按 rank 顺序打散，以得到等频分组；实现直接 `qcut` 原值并允许
`duplicates="drop"`。八个值只有 1 和 2、要求四组时，当前只产生两组，而且不报警。

#### 8. BH 的 adjusted p-value 已知不是标准值

代码没有做标准 BH 所需的反向累计最小值。输入 `[0.01, 0.04, 0.041]` 时，当前得到
`[0.03, 0.06, 0.041]`，排序后反而下降。保留旧结果可叫 `legacy_bh_adjustment`；公开名称叫
`benjamini_hochberg` 会误导使用者。

#### 9. 当前 DSR/PBO 不应直接使用论文标准名称

标准 Deflated Sharpe Ratio 会考虑偏度、峰度、样本长度和多次试验后的期望最大 Sharpe；当前是
简化的“均值/标准差 + 多重试验阈值”。经典 PBO 通常对多条策略路径做 CSCV 组合切分并观察
样本内赢家的样本外排名；当前只把一条 IC 序列前后切开再 bootstrap。

简化方法不是不能用，但应改成不会误导的内部名称，或按论文重做后再使用标准名称。

### 账户骨架需要补清楚

#### 10. 09:00 决策，却用当日收盘 bar 成交

信号确实只使用前一日数据；但之后用当天 close 作为成交价，也用当天收盘是否封板决定能否成交。
如果明确定义为“09:00 生成目标，收盘集合竞价执行，收盘后入账”，它可以是合法的理想化 MOC
模型；现在没有明确 fill timestamp、订单类型和成交假设，容易被误读成开盘成交。

#### 11. 账本只是一个业务选择，不是现金账户通用答案

骨架选择 Decimal、FIFO、long-only lot、T+N。作为教学样例很清楚，但平均成本、红利税、
除权除息、现金替代、部分成交、撤单、融券等都会改变语义。因此“`ledger.py` 一般不用改”太强。
应该保留守恒和不可变模式，但逐项确认 FIFO、T+N、费用与公司行动。

#### 12. 文档状态落后于代码

core README 仍说只有骨架；已实现的三个领域仍标为全部未准入；平台边界文档一处接受两档准入，
另一处又要求所有代码必须有两个消费者。新 agent 会据此作出互相矛盾的决定。

## 四、逐领域解释

### 1. Time Series：先保证“当时真的看得到”

时间序列层负责对齐、收益、重采样、交易日位移、PIT 选择和质量检查，不负责预测。

例如年报 4 月 30 日公布、5 月 10 日更正。回测 5 月 5 日只能用首次值，5 月 15 日才能看到
更正版。财务期间和“何时知道”是两条不同的时间轴。Qlib 因此同时记录期间、发布日期、值和
修订链。[Qlib PIT](https://qlib.readthedocs.io/en/stable/advanced/PIT.html)

`asof join` 还要决定向前/向后、能否同刻匹配、最大时间差。pandas 明确暴露 `direction`、
`tolerance`、`allow_exact_matches`。[pandas merge_asof](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html)

重采样也要说明桶左闭/右闭、标签、起点、午休和空桶，不能只给 `1D`。
[pandas resample](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.resample.html)

当前 core 未实现 timeseries。骨架的 `known_at <= decision_at` 是正确的最小演示，但尚无修订链、
同刻冲突、真实 session 日历和公司行动。连接机制可作为确定型函数；选哪个业务时间戳仍由账户定。

### 2. Indicators：同名不一定同公式

指标把历史价格/成交量变成趋势、波动或超买超卖数值；它不等于买卖信号。

RSI(14) 仍要问：简单滚动还是 Wilder 平滑、首值如何播种、warmup 多长、NaN 是否重启。MACD
也有实际分歧：本地柱为 `(DIF-DEA)×2`，TA-Lib 为 `DIF-signal`。TA-Lib 还给指标定义
lookback，并标记 unstable period。[TA-Lib unstable period](https://ta-lib.github.io/d_api/d_api.html)

当前 EMA 明确 `adjust=False`；RSI 用简单滚动；MACD 柱乘 2；波动率年化参数显式。方向符合
第一档，但需修 ATR、补 golden 和独立 oracle，并把每个公式变体、warmup、NaN 行为写清。

### 3. Factors：关键是“在哪个截面算”

因子层常做排名、标准化、去极值和中性化。输入通常是行=日期、列=资产，每天只能在当天股票池
横向计算。

- rank：当天从低到高排队，tie 决定谁进 top N；
- z-score：减当天均值再除当天标准差，`ddof=0/1` 会改变小样本；
- winsorize：把尾部压到边界，不是删除；分位数法和 MAD 法不同；
- neutralize：用行业/市值解释掉不想要的暴露，返回回归残差；
- bucket：把资产尽量等量分组，用于分组收益。

SciPy 的 `limits=(0.01,0.01)` 表示两端各处理 1%，不是上下分位点。
[SciPy winsorize](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mstats.winsorize.html)
Alphalens 把 date/asset、group、forward return 和最大数据损失一起约束，说明 universe 不是细节。
[Alphalens API](https://quantopian.github.io/alphalens/alphalens.html)

当前 winsorize 强制选方法、z-score 暴露 `ddof` 和零方差策略，做得对。bucket tie、neutralize
小样本需修；当前 neutralize 只支持静态行业，且先 rank 再回归，不应描述为通用中性化。

### 4. Signals：数值、状态、事件、订单意图不是一回事

信号可表示为每日 `-1/0/1` 状态、稀疏入退事件或独立 entries/exits。若同日 entry 和 exit 都为
真，是忽略、平仓、反手还是报错？这不是纯公式。vectorbt 也把 entries/exits 与冲突、反向入场、
累计仓位分开处理。[vectorbt signals](https://vectorbt.dev/api/signals/accessors/)

core 未实现 signals 是合理克制。骨架把动量计算放 core，把“高于中位数且取前 N”留在账户，
边界正确。未来可先做 `cross_above` 等确定比较；持有、反手、冲突应等待业务契约。

### 5. Evaluation：漂亮数字背后可能是不同公式

每期平均收益乘 252 是算术年化；按净值终值开方是几何年化/CAGR。当前强制传 `method` 是进步。
Sharpe 仍要说明无风险利率单位、`ddof`、simple/log return 和常数输入；Sortino 还要说明“下行”
低于 0、无风险利率还是目标收益。

回撤应基于真实净值 `(1+r).cumprod()`。当前 geometric 与 legacy arithmetic 分开，方向正确；
恢复期边界需修。

IC 衡量当天因子与未来收益的相关。Rank IC 先各自排名；Pearson 直接相关。真正危险的是 forward
return 的入场时点和持有期。当前 core 只接受已算好的 forward returns，边界合理。

重叠持有期会造成 IC 自相关，HAC 修正标准误；时间序列 bootstrap 应抽连续 block；试验几百个
因子后只报最优者，需要多重比较修正。这些都是完整方法学。statsmodels HAC 还包含 lag、kernel
和小样本修正。[statsmodels HAC](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html)

基础绩效和 IC 可继续推进。BH 应标准化或改 legacy 名；简化 DSR/PBO 应改名或重做。

### 6. Risk：协方差矩阵不是“算出来就完了”

风险层估计共同波动、风险贡献和极端损失。`sample_covariance(x)` 仍需回答：x 是价格还是收益、
行是时间还是资产、是否年化、缺失如何配对、结果是否 PSD、资产顺序是否保留。

PyPortfolioOpt 默认输入价格、年化并修复非 PSD；sklearn Ledoit-Wolf 输入为样本×特征并返回
shrinkage coefficient。[PyPortfolioOpt risk models](https://pyportfolioopt.readthedocs.io/en/latest/RiskModels.html)、
[sklearn LedoitWolf](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html)

FPE 实际使用 `B F B' + D` 因子风险模型，与样本协方差不是同一契约。core 尚未实现 risk；应先
做带资产 labels、单位和 PSD 诊断的最小估计。VaR/CVaR 在正负号、置信度和持有期明确前暂缓。

### 7. Portfolio：连续权重与整数股数是两个问题

组合层把收益、风险和限制变成目标权重；“每只占几成”和“按价格买几股”不是同一步。
PyPortfolioOpt 将最大 Sharpe 变换成凸问题，并把整数股数另做 DiscreteAllocation；CVXPY 还区分
optimal、inaccurate、infeasible、unbounded。
[PyPortfolioOpt mean-variance](https://pyportfolioopt.readthedocs.io/en/latest/MeanVariance.html)、
[PyPortfolioOpt allocation](https://pyportfolioopt.readthedocs.io/en/latest/Postprocessing.html)

FPE 的真实问题还包含当前持仓、可卖量、买卖禁限、参与率、现金、成本和换手，不是一个
`constraints=None` 能表达。core 尚未实现 portfolio；应按问题族分开，结果带 solver 状态、
约束残差和目标分解，整数分配留在后处理。

### 8. Execution：成本公式可以纯，成交过程通常有状态

execution 包含目标差额、成交条件/价格/数量、费用三个问题。`成交额×费率` 是确定公式；费率
包括什么、最低佣金如何累计是业务语义。

Zipline 的佣金看 order 和 transaction，因为订单可部分成交；滑点同时决定价格和数量。LEAN
fill model 依赖订单类型、方向、bid/ask、OHLC、时段和数据新鲜度。
[Zipline](https://zipline.ml4trading.io/api-reference.html)、
[LEAN fill model](https://www.quantconnect.com/docs/v2/writing-algorithms/reality-modeling/trade-fills/supported-models/latest-price-model)

core 未实现 execution，符合暂缓原则。骨架把停牌/涨跌停、费用、T+1、先卖后买放账户侧，归属
正确；但它是一次性全成的收盘价模拟，没有订单生命周期和 partial fill，只能算理想化示例。

### 9. Accounting：先说清“怎么算账”

账本把 Fill 变成现金、持仓、成本和已实现盈亏。同样买 100@10、100@12，再卖 100@13：FIFO
毛利 300，加权平均毛利 200。两者都能对账，但语义不同。

LEAN 用平均成本；NautilusTrader 区分 netting/hedging；Zipline 把股息确认与付款分开并处理拆股
碎股现金。[LEAN holdings](https://www.quantconnect.com/docs/v2/writing-algorithms/portfolio/key-concepts)、
[NautilusTrader positions](https://nautilustrader.io/docs/latest/concepts/positions/)、
[Zipline ledger](https://zipline.ml4trading.io/_modules/zipline/finance/ledger.html)

骨架选择 long-only、lot、FIFO、T+N、Decimal、ROUND_HALF_UP、不可变 Ledger 和现金守恒。作为
股票现金账户教学样例清楚且测试通过，但留在账户侧才正确。可复用的是显式状态转移与守恒测试，
不是 FIFO 字段本身。公司行动和真实对账未实现前不能称为生产账本。

### 10. Backtest：核心是一条不能含糊的时间线

完整时间线至少是：

```text
事件发生 → 发布/收到 → 决策 → 下单 → 成交价与数量 → 扣费
→ 从何时承担收益 → 估值 → 报告
```

Backtrader 默认 bar 关闭后调用策略，market order 最早下一 bar open 成交；cheat 模式会改变顺序。
Qlib 让调用方配置 deal price、limit、成本和 trade unit。“lag=1”不能替代完整契约。
[Backtrader](https://www.backtrader.com/docu/cerebro/)、
[Qlib strategy](https://qlib.readthedocs.io/en/latest/component/strategy.html)

骨架在当天 09:00 用前日数据决策，使用当天收盘 bar 成交并估值。信号侧防未来测试有效，但还缺
决策到成交测试、fill timestamp、订单类型、部分成交、公司行动和三模式等价性。backtest 编排
应继续留在账户侧，core 只提供经过验证的纯计算。

## 五、三个仓库的职责（一句话版）

```text
investment-platform：决定什么值得投、允许投多少；
业务账户：决定今天怎么做、账怎么算；
quant-core：让公共数学不要重复写错。
```

允许“业务账户调用 core”，平台读取账户报告并制定政策。不允许 core 读取平台状态、账户把平台
当运行时、业务账户互相 import、平台维护共享可变账本，或为了少写代码提前抽象业务语义。

当前实现没有破坏这些硬边界。主要风险是把“骨架示例”说得太像默认标准，把“已迁移”说得太像
“已验证稳定”。

## 六、建议顺序

1. **先修验收**：测试包导入、golden ignore 例外、生成并人工审核 49 个锚点；CI 不把大量 skip
   当成完成。
2. **修已确认问题**：ATR seed、恢复期、neutralize 小样本、bucket tie、标准 BH、DSR/PBO
   命名或实现。
3. **补独立 oracle**：指标对 TA-Lib 或手算，绩效对 empyrical，中性化/HAC/BH 对
   statsmodels，未来风险对 numpy/sklearn。
4. **说清账户时间线**：明确 MOC 假设；真实账户记录 Fill 时间、core/策略/数据版本和执行假设；
   复制账本时重新确认 FIFO、T+N、费用和公司行动。
5. **最后扩域**：先闭环 B1–B5，再做 risk/portfolio；语义较重的 signals/execution/accounting/
   backtest 继续留在业务侧。

## 七、最终判断表

| 核对问题 | 结论 |
|---|---|
| core 是否保持无状态、无 I/O、无业务流程 | 是 |
| 确定型计算是否开始集中复用 | 是 |
| 账户语义是否大体留在业务侧 | 是 |
| PIT 信号侧是否有最小防未来测试 | 是 |
| core 是否通过自己的完整/golden 验收 | 否 |
| 是否有足够独立成熟库差分 | 否 |
| 所有公开名称是否准确代表标准方法 | 否，B4 风险最大 |
| 账户骨架是否可运行 | 是 |
| 账户骨架是否等于生产账户 | 否，只是教学形状和一个业务口径样例 |
| 现在是否适合继续扩大量 API | 不适合，先修验收和已确认问题 |

## 八、核对来源

本地按 `quant-core@6ca5fbe`、`investment-platform@50e5e32`、`analysis_v2@0b2003c`、
`factor-portfolio-engine@11624b5` 核对。外部参考包括 Qlib、LEAN、NautilusTrader、vectorbt、
PyPortfolioOpt、Zipline Reloaded、Alphalens、empyrical、pandas、SciPy、statsmodels 和 sklearn。

本文的核心不是数项目名，而是暴露每个函数背后会改变结果的选择。只有函数名、公式、时间、单位、
缺失值、异常行为和正确性证据能一起说清，它才真正适合成为 core。
