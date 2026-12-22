# 因子无状态核心：技术方案

> 状态：**F1–F4 已完成**（Batch 24–27，2026-09-09），F5 已拍板不做（见 D3）。
> 逐函数状态以 [migration/catalog.yaml](catalog.yaml) 为准，不在本文件回填。
> 第 9 节"之后：`analysis_v2` 侧的接触点"仍未开始，是后续工作。
>
> 日期：2026-09-09
>
> 配套：[迁移技术方案](plan.md)、[详细技术方案](technical-spec.md)、
> [迁移清单](inventory.md)、[ADR-0006 分档准入](../decisions/0006-admission-tiers.md)、
> [API 设计](../api-design.md)、[版本与数值语义](../versioning.md)

## 1. 目标与非目标

**目标**：把"因子计算"这件事的**无状态部分**在 `quant-core` 里完整实现，做到一个
拿不到 `analysis_v2` 配置、数据目录和数据源的人，只要手上有一份对齐好的行情/财务面板，
就能算出与 `analysis_v2` 数值一致的因子值。

**明确的非目标**（属于业务侧，不进 core，依据 [ADR-0001](../decisions/0001-stateless-functional-core.md)、
[ADR-0003](../decisions/0003-io-and-business-outside.md)）：

| 不做 | 归属 |
|---|---|
| 因子注册表、别名、`status` 生命周期 | `analysis_v2` |
| 取数、复权口径、warmup 预取、结果裁剪 | `analysis_v2` |
| 因子编排（`FactorSpec` / Runner / 拓扑排序 / phase 分层） | `analysis_v2` |
| 因子池、频率、中性化方案的**选择** | `analysis_v2` |
| Factor Store、缓存、parquet 落盘 | `analysis_v2` |

本方案只覆盖 core 侧的实现。`analysis_v2` 怎么改到用 core，见第 9 节的接触点清单，
详细方案另写——**本方案完成之前不动 `analysis_v2` 的代码**。

## 2. 现状盘点（实测）

### 2.1 quant-core 已有的

| 模块 | 公共函数 | 形态 |
|---|---:|---|
| `indicators` | 58 | **单序列**（`pd.Series` 进出） |
| `factors` | 23 | 截面算子是**面板**（`DataFrame`），ts/group 算子是单序列 |
| 其余 9 个模块 | 141 | — |
| **合计** | **222** | 245 个 golden 锚点，222 条 catalog 条目 |

### 2.2 缺口

因子计算是**面板**计算（date × symbol），而 core 现有的 58 个 indicator 全部是单序列。
这是最大的一处形态不匹配，也是本方案第一批要解决的问题。

按 [Factors 域文档](../domains/03-factors.md)列出的候选，`momentum` / `reversal` /
`realized_volatility` / `value_ratio` / `combine_factors` 等**因子构造原语一个都还没实现**——
`quant_core.factors.__all__` 里目前只有截面处理和 WorldQuant 变换。

### 2.3 来源侧（`analysis_v2`）的实测规模

| 指标 | 值 |
|---|---:|
| `factors/` 代码行 | 111,208（261 文件） |
| 因子类（带 `compute`/`compute_batch`） | 1,244 |
| `compute()` 方法体合计 / 中位数 | 22,660 行 / 18 行 |
| 仅依赖行情（OHLCV）的因子 | 500 |
| 依赖财务/估值/外部数据的因子 | 558 |
| 纯变换或复合因子（不直接取数） | 186 |
| `Alpha101_*` / `Alpha191_*` 家族 | 292（`qlib_alpha.py` 单文件 12,812 行） |
| 参数化家族（`MA5/10/20`、`BIAS6/12/24` 之类）覆盖 | 81 个族 / 497 个类（40%） |

**去重后进 core 的独立函数估计为 250–350 个**，不是 1,244 个——因为参数化家族收成一个
带 `window` 参数的函数，而 558 个财务因子的绝大多数属于业务型（见 3.3）。

## 3. 三个必须先拍板的决策

### D1（推荐先定）：面板计算用"轴多态"，不新增面板专用函数

因子是面板计算，core 的 indicator 是单序列。三种走法：

| 方案 | 代价 | 问题 |
|---|---|---|
| A. 为每个 indicator 加面板版 | API 从 222 → 280+ | 同一公式两份实现，正是要消灭的东西 |
| B. 提供 `apply_per_symbol(fn, panel)` 组合子 | +1 个函数 | 逐列 Python 循环，5000 标的会慢一个量级 |
| **C. 轴多态：同一函数收 `Series` 或 `DataFrame`** | **+0 个函数** | 需要逐函数确认"按列独立"成立 |

**推荐 C。** 实测依据：现有 58 个 indicator 里 **39 个已经天然按列向量化**
（`rolling` / `ewm` / 逐元素算术，对 `DataFrame` 直接成立），只需放宽 `require_series`
的类型校验并补一条性质测试；**19 个用了 `.iloc` / 显式循环 / `.apply`**，需要改写：

```
channel.hhv        channel.llv         channel.percentile_rank
moving.sma         moving.wma          moving.kama
oscillator.cci     trend.sar           trend.adx
trend.ma_multi_align                   ts_ops.ts_slope
ts_ops.ts_rank     ts_ops.ts_all       ts_ops.ts_any
ts_ops.bars_since_count                volatility.atr
volatility.atr_norm                    volatility.parkinson_volatility
volume.obv
```

其中 `sar`、`kama`、`obv` 有跨行递归，无法简单向量化——这三个用 B 方案的逐列兜底，
并在 docstring 里写明性能特征。

语义契约（写进 `docs/api-design.md`）：

> 接受 `Series | DataFrame` 的函数，对 `DataFrame` 的语义是**逐列独立计算**，
> 等价于对每列单独调用后按列拼回。跨列计算（`cross_rank` 等）只接受 `DataFrame`，
> 且在文档中显式声明。

这条契约由一条参数化性质测试对全部轴多态函数强制执行，不靠自觉。

### D2（推荐先定）：`Bars` 容器**不进** core

一个"把 OHLCV 多个面板绑在一起并保证对齐"的 frozen dataclass 很自然，但它是编排层的
数据模型，会把 core 推向框架（[ADR-0001](../decisions/0001-stateless-functional-core.md)
排除的"统一业务对象模型"）。

**推荐**：core 只提供一个内部校验器

```python
# _validate.py
def require_aligned(*panels: pd.DataFrame, names: Sequence[str]) -> None:
    """所有面板的 index 与 columns 必须完全一致，否则 AlignmentError。"""
```

因子函数照常收若干个平级的 `DataFrame` 参数（`aroon_up(high, *, window)`、
`mfi(high, low, close, volume, *, window)`），对齐由调用方负责、由 core 校验。
`Bars` / `FactorSpec` / Runner 全部留在 `analysis_v2`。

### D3（**需要你拍板**）：Alpha101 / Alpha191 这 292 个公式进不进 core

这一批和其他批性质不同：它不是"能力"，是**一组具名公式**。四个考虑：

1. **来源与版权**：Alpha101 出自公开论文（Kakushadze 2015, arXiv:1601.00991），
   Alpha191 出自国泰君安公开研报。二者都不是 `jk2bt` 那种第三方代码复制
   （[inventory.md 第 5 节](inventory.md)已把后者列为"不得进入任何可能共享的仓库"），
   但"公式公开"与"实现可再分发"是两件事，需要确认。
2. **oracle 质量存疑**：`analysis_v2` 的实现**不能**当权威 oracle。`qlib_alpha.py:4504`
   有一行 `# Simplified: use Min/Max directly with ref_close`——这是实现者自己标注的
   偏离。用它做差分等于把一处已知偏离冻进 core。真正的 oracle 只能是论文/研报原文，
   逐条手工核对 292 个公式。
3. **它是否属于 core**：按 [ADR-0006](../decisions/0006-admission-tiers.md) 判据
   "两个团队独立实现会不会得到不同答案"——公式确定，属第一档。但 core 定位是
   "更接近 NumPy/SciPy 的组件库"，一个 292 条的具名 alpha 目录更像 `alphalens` /
   `qlib` 这类**因子库**，不是组件库。
4. **体量**：约 1,500 生产行 + 1,000 测试行，是本方案其余所有批次之和的一半。

**我的建议：F5 单独排在最后，且默认不做。** 292 个 alpha 用到的算子（`ts_sum`、
`ts_rank`、`cross_rank`、`vector_neut`、`ts_regression`……）在 F1–F3 完成后 core 里
全都有了；`analysis_v2` 侧用这些算子重写 292 个公式，代码量与现在相当而状态全消。
把公式本身留在业务仓库，core 只提供算子——这与"算子迁、因子壳不迁"的既定边界一致。

如果你决定要做，F5 的前置是"逐条核对论文"，那是独立的一项工作，不该和其余批次混排。

### 3.3 财务因子的判档（影响 F4 范围）

558 个财务因子里，**确定型**的只有底层计算：单季度去累计、TTM 滚动、YoY/QoQ、
复合增长率、报告期对齐。**语义型**的是它们外面那一层：用哪个字段当披露时间、
修订版本怎么取舍、缺季怎么补——[ADR-0006](../decisions/0006-admission-tiers.md)
明确把"PIT 选择的字段语义"列在第二档，[plan.md 2.3 节](plan.md)也已经把
`pit_panel.py` 拆成"时间语义进 core / 字段语义留业务"。

F4 只做前者。判档有争议时按第二档处理（ADR-0006 结尾）。

## 4. 目标 API

```
src/quant_core/factors/
├── cross_section.py     已有：cross_rank / cross_zscore / winsorize / demean / quantile_bucket
├── group_ops.py         已有：vector_neut / group_* 六个
├── neutralize.py        已有：neutralize
├── transforms.py        已有：ts_skewness / ts_ir / ts_regression / humpdecay 等 12 个
├── construction.py      ★ F2 新增：因子构造原语
├── fundamental.py       ★ F4 新增：报表期确定型计算
└── combine.py           ★ F2 新增：combine_factors
```

签名遵循 [api-design.md](../api-design.md)：主数据位置参数，其余 keyword-only，
有分歧的口径不给默认值。

```python
# construction.py —— 面板进面板出，轴多态（D1）
def momentum(close: Panel, *, window: int, skip: int = 0) -> Panel: ...
def reversal(close: Panel, *, window: int) -> Panel: ...
def realized_volatility(returns: Panel, *, window: int, ddof: int,
                        periods_per_year: float | None) -> Panel: ...
def amihud_illiquidity(returns: Panel, turnover_value: Panel, *, window: int) -> Panel: ...
def value_ratio(numerator: Panel, denominator: Panel, *, zero_denominator: str) -> Panel: ...

# fundamental.py —— 报表期计算，字段语义由调用方决定
def cumulative_to_quarterly(cumulative: Panel, *, is_period_start: Panel) -> Panel: ...
def trailing_twelve_months(quarterly: Panel, *, min_periods: int) -> Panel: ...
def year_over_year(values: Panel, *, periods_per_year: int) -> Panel: ...

# combine.py
def combine_factors(factors: Mapping[str, Panel], *, weights: Mapping[str, float],
                    normalize: bool) -> Panel: ...
```

`quality_score(*components, weights=None)` 这类"无唯一金融公式的便利函数"
**不实现**——[03-factors.md](../domains/03-factors.md) 已写明它需要双消费者证据。

## 5. 批次划分

沿用 CHANGELOG 的 Batch 编号（当前最新为 Batch 23），下面用 F1–F6 指代内容，
落到 CHANGELOG 时依次为 Batch 24 起。

| 批 | 内容 | 新增公共函数 | 生产行 | 测试行 | 前置 |
|---|---|---:|---:|---:|---|
| **F1** | 轴多态基础设施：`require_aligned`、放宽 39 个函数的类型校验、改写 19 个逐元素实现、全量"面板 == 逐列"性质测试 | **0**（58 个签名扩宽） | 300 | 600 | 无 |
| **F2** | `factors.construction` + `factors.combine`：因子构造原语 | 15–20 | 350 | 700 | F1 |
| **F3** | 剩余表达式算子：通达信族（`DMA` `SLOPE` `EVERY` `EXIST` `BARSLASTCOUNT` `FILTER` `SUMIF` 等）与 WorldQuant 族补齐 | 20–25 | 300 | 600 | F1 |
| **F4** | `factors.fundamental`：单季度去累计、TTM、YoY/QoQ、报告期对齐 | 10–15 | 250 | 550 | F1 |
| **F5** | Alpha101 / Alpha191 公式族 | ~292 | ~1500 | ~1000 | **D3 决策 + 论文核对** |
| **F6** | 收尾：catalog/golden/api-snapshot 回填、CHANGELOG、与 `analysis_v2` 的完整差分套件 | 0 | 100 | 400 | F1–F4 |

**不含 F5 的合计：约 1,300 生产行 + 2,850 测试行**，新增 45–60 个公共函数
（API 面 222 → 约 270）。测试/生产比 2.2:1，与既有批次（B1 的 250/500）一致。

F1 是唯一一个会**修改现有公共签名**的批次（`Series` → `Series | DataFrame`）。
按 [versioning.md](../versioning.md) 这是放宽而非收窄，对现有调用方兼容，但
`docs/api-snapshot.txt` 会整体变动，需要在同一提交里更新并在 CHANGELOG 记录。

## 6. 每批验收

在 [quality.md](../quality.md) 的通用要求之上，本方案的每个新公共函数必须同时满足：

1. **独立预期结果**：手算样本，或与成熟库/`analysis_v2` 差分（ADR-0006 第一档要求）；
2. **golden 锚点**：至少一个，且非退化（`check_catalog.py` check D 强制）；
3. **catalog 条目**：`source` / `oracle` / `oracle_tests` / `golden` 齐全（check A/D/E）；
4. **api-snapshot 同步**：与代码在同一提交（`check_api_snapshot.py`）；
5. **口径分歧显式化**：`ddof`、`min_periods`、tie、零方差、年化频率——凡不同库有不同
   默认的，一律显式传入或文档写明依据（ADR-0006"第一档的额外要求"）；
6. **不修改输入**的测试；
7. **NaN / 空输入 / 常数序列 / 样本不足**四类边界写进 docstring 并被测试；
8. **（本方案新增）轴多态一致性**：对每个接受 `Series | DataFrame` 的函数，
   `f(panel)[col] == f(panel[col])` 逐列成立，作为参数化性质测试统一执行。

第 8 条是这次的核心不变量——它是"面板路径与单序列路径不会分叉"的机器保证。
`analysis_v2` 现在为这件事付出的代价是 16 个 `test_equivalence_*.py`、13 个带
`pytest.skip`、以及硬编码的跳过名单；core 侧不能重蹈。

## 7. Oracle 策略

| 批 | oracle | 说明 |
|---|---|---|
| F1 | 自身单序列版本 | 改写前后逐列比对，是最强的 oracle：同一函数的两种调用形态 |
| F2 | `analysis_v2` + 手算 | `momentum`/`realized_volatility` 等在 `analysis_v2` 有多份实现，互为参照 |
| F3 | `analysis_v2/factors/expression/functions.py` + 通达信公开定义 | 901 行算子库，有 `_expression_suite.py`（916 行）自带套件 |
| F4 | `analysis_v2` 财务因子 + 手算报表样本 | TTM/去累计口径分歧大，必须手算样本兜底 |
| F5 | **论文原文**（不是 `analysis_v2`） | 见 D3 第 2 点 |

**差分 oracle 的一个已知上限**（必须写进文档而不是假装不存在）：`analysis_v2` 的
1,371 个注册因子里，只有 710 个（52%）在其 `tests/` 中出现过名字，661 个从未被测试
引用。**对这 661 个，"与 analysis_v2 差分一致"证明的是"我们复制了一个没人验证过的
实现"**，不是正确性。因此：

- F2/F3/F4 的每个函数，除差分外**必须另有手算样本或成熟库参照**，差分只作为第二道；
- 差分不一致时，默认假设是**双方都可能错**，逐个查明后把结论写进 catalog 的 `note`
  字段（既有条目已有这种写法，如 `alpha_beta` 的 mixed-ddof 说明）。

## 8. 风险与开放问题

| # | 风险 | 处置 |
|---|---|---|
| R1 | D1 的轴多态在某个函数上"按列独立"不成立而被漏掉 | 第 8 条验收的参数化性质测试对**全部**轴多态函数运行，不允许选择性豁免；无法满足的函数保持单序列专用并在文档标注 |
| R2 | `sar`/`kama`/`obv` 逐列兜底成为面板计算的性能瓶颈 | F1 里加 benchmark（quality.md 已列 Benchmark 为推荐测试方式），超阈值再考虑 numba/cython，但不在本方案范围 |
| R3 | F4 的 TTM/去累计被误判为确定型 | 按 ADR-0006 结尾"有争议按第二档处理"；F4 开工前先写一页判档说明，逐函数给出判据 |
| R4 | D3 未决导致 F5 悬空 | F5 默认不做（见 D3 建议）；F1–F4 不依赖 F5 |
| R5 | API 面从 222 涨到 ~270，catalog/golden 维护成本上升 | 三个 check 已经在 CI 里；F6 专门用于回填，不允许边做边欠 |
| R6 | 本方案完成后 `analysis_v2` 迟迟不切换，core 里的实现没有真实消费者 | 第一档不需要消费者门槛（ADR-0006），但**没有消费者的实现等于没被验证**；建议 F2 完成后立刻在 `analysis_v2` 做一个最小切换样板（`momentum.py`，39 个因子），把反馈带回 F3/F4 |

**三件待确认事项的结论**（用户 2026-09-09 拍板，随后 F1–F4 按此执行完毕）：

1. **D3**：Alpha101/Alpha191 不进 core，只提供它们会用到的算子（F3 已交付）。
2. **F4 的范围**：现在做，不等 `analysis_v2` 侧 PIT 契约——已交付
   `factors.fundamental`，字段/日历语义仍在 `analysis_v2` 侧（`is_period_start` 由
   调用方传入，而非猜测报告月份）。
3. **F1 可以改现有签名**：58 个函数改为 `pd.Series | pd.DataFrame`，已完成，
   `api-snapshot.txt`/CHANGELOG 按接口变更记录（`docs/versioning.md` 第 2 节），
   Series 调用方行为逐位不变（全部既有测试未改动即通过）。

R6（`analysis_v2` 未切换、core 里的新实现暂无真实消费者）**仍然成立，未处理**——
本方案的范围止于 quant-core 一侧（见文件顶部第 1 节"目标与非目标"），
`analysis_v2` 切换是第 9 节列出、明确排除在外的后续工作。

## 9. 之后：`analysis_v2` 侧的接触点（本方案不含）

core 完成后，`analysis_v2` 的迁移方案单独写。这里只记录已经量出来的接触面，
供排期参考：

| 面 | 实测 |
|---|---:|
| 引用 `FactorRegistry` 的非 `factors/` 文件 | 103 |
| 调用 `.compute()` / `.compute_batch()` 的文件 | 70 |
| 注册名 / 别名（对外契约，必须保持不变） | 1,371 / 1,901 |
| `data_cache/factors/*.parquet` 列名契约 | 不变（见 `analysis_v2/docs/reference/factor_file_contract.md`） |

因子名和 parquet 列名是 `qsearch` 等外部消费方的契约面
（[ADR-0006](../decisions/0006-admission-tiers.md) 之外，由
`analysis_v2` 的因子文件契约约束）。只要业务侧保留"壳"，**外部消费方零改动**——
这是把迁移风险限制在单仓库内的关键。
