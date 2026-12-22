# 设计总览

## 1. 定位

`quant-core` 是量化计算零件箱，不负责把零件组织成完整投研系统。

理想调用形式：

```python
aligned = align_panel(raw, calendar=calendar, method="inner")
factor = rolling_return(aligned["close"], window=20)
ic = rank_ic(factor, forward_returns)
weights = min_variance(covariance, bounds=(0.0, 0.1))
cost = linear_cost(trades, rate=0.0008)
```

组件具备金融语义，但不具备组织业务语义。比如核心可以计算 T+1 下的可卖数量，但“当前业务是否启用 T+1 规则”由调用者决定。

## 2. Functional Core

核心采用 functional core / imperative shell：

```text
外部应用负责：读取、保存、下载、调度、重试、日志、权限和流程
quant-core 负责：输入 → 验证 → 计算 → 结果；另提供不含 I/O 的薄运行时内核
```

函数应满足：

- 相同输入得到相同输出；
- 不改变调用者传入的数据；
- 不访问文件、网络、数据库和环境变量；
- 不读取系统当前时间；
- 随机性必须通过显式 `rng` 或 `seed` 传入；
- 缓存由调用者决定，核心不持有跨调用缓存。

允许的类：

- 冻结配置 dataclass；
- 不可变结果 dataclass；
- 只保存固定参数、实现 `__call__` 的薄算法对象；
- 明确接收旧状态并返回新状态的纯状态转移器。

不允许的类：

- Engine、Manager、Service、Registry；
- 内部连接外部资源的 Provider；
- 长期持有账户、市场或任务状态的对象；
- 通过 `run()` 组织完整业务流程的 Framework。

（1.0 边界已正式剥离原 `runtime`、`accounting` 与事件折叠逻辑，相关编排与账务状态由上层框架承担。）

## 3. 候选模块结构

以下是讨论和路线图用的领域地图，不表示目录应一次性建立。每个公共函数仍须满足
[消费者驱动准入](decisions/0004-consumer-driven-admission.md)，并参考
[领域实现调研](research/domain-implementation-survey.md)补齐实际口径。

```text
quant_core/
├── timeseries/    内存时间序列与面板变换
├── indicators/    滚动算子与技术指标
├── factors/       因子构造与截面处理
├── signals/       方向、进出场与目标强度
├── evaluation/    因子、信号与绩效评价
├── risk/          风险估计、暴露与压力计算
├── portfolio/     资产分配、约束与优化
├── execution/     调仓、费用、滑点与参考成交
├── market_rules/  交易所制度约束的可成交性判定
├── backtest/      对纯组件的参考组合函数
├── attribution/   收益分解与因子归因（事后诊断，不产生权重）
# accounting/、runtime/ 于 1.0 移出 quant-core，见 CHANGELOG
├── _typing.py     仅在需要时提供共享类型
└── _results.py    仅在需要时提供共享结果值对象
```

`testing` 作为仓库内部测试目录存在，不发布成独立产品组件。

这里按量化语义命名，而不是按过于宽泛的软件概念命名。详细定义和开源对照见[模块命名与边界](naming.md)。

## 4. 依赖方向

所有模块属于同一个 wheel。内部 `_typing`、`_results` 可以被各模块使用。下面是数据语义流，不要求每一步形成类或框架：

```text
market arrays                 ─→ indicators ─→ factors ─→ signals
factors/signals + returns     ─→ evaluation
returns/exposures             ─→ risk
signals/scores + risk inputs  ─→ portfolio targets
targets + current positions   ─→ market_rules ─→ execution ─→ fills ─→ accounting
backtest/accounting 输出的收益/权重序列 ─→ attribution（事后诊断，不反向影响前面任何环节）

backtest = 对以上函数的可选参考组合
```

补充约束：

- `indicators` 可以消费数组/Series，不要求 `timeseries` 的封装对象。
- `factors` 可以使用指标原语，但指标不反向依赖因子。
- `evaluation` 接受普通数值序列，不要求输入来自特定 factor/signal 类。
- `risk` 负责风险估计，`portfolio` 负责使用估计进行资产分配。
- `portfolio` 不依赖策略、回测或账户对象。
- `market_rules` 判定制度约束下能否成交、能成交多少；规则取值由调用方传入（ADR-0005）。
- `execution` 只做数值和状态转换，不连接市场。
- `accounting` 的状态由参数传入，不保存在全局或 singleton。
- `backtest` 只是参考组合函数，不是 Runtime。
- 除少量值对象外，各模块优先传递 NumPy/pandas 数据，不建立庞大的统一领域模型。

## 5. 从原设计移出的内容

以下内容全部移出 `quant-core`：

- 业务运行时：Clock、EventBus、Scheduler、RuntimeNode、Checkpoint；
- `quant-artifacts`：Experiment、Run、Manifest、Lineage、ArtifactStore；
- 数据读取和写入协议；
- Broker/MarketData adapter；
- 生命周期和发布等级；
- StrategyVersion、Candidate、Admission、PortfolioRelease；
- CLI、API、Web 和 job orchestration；
- 多 wheel workspace。

所有运行时协议内核、回执门禁与实盘账务状态机均已独立至上层包，确保 `quant-core` 保持纯粹无状态数学内核。

如果以后确实需要这些能力，应由其他项目使用 `quant-core` 组件实现，不能反向进入核心。

## 6. 数据边界

公共函数优先接受：

- Python scalar/sequence；
- NumPy ndarray；
- pandas Series/DataFrame；
- 少量不可变配置对象。

不要求调用者先把数据包装成复杂领域对象。需要防止轴错位时，通过 Index、列名或显式 labels 参数处理。

## 7. 成功标准

- 用户可以只 import 一个函数，不初始化框架。
- 任何组件可以在 notebook、脚本、服务或其他框架中使用。
- 删除 backtest 模块不会影响 indicators、factors、evaluation 或 portfolio。
- 不联网也能运行全部单元测试。
- 核心函数不关心结果最终用于研究、paper 还是 live。
- 数值口径的变化对调用方可见且可复现，见[版本与数值语义](versioning.md)。
- 一个源文件可以在几分钟内理解，不需要先学习平台生命周期。
