# 双臂实验未完成之后：训练预算、耗时与退出流程修复计划

日期：2026-09-24。类型：本地分析计划与下一执行 AI Agent 交接。

本次只读取明确的支线结果、采样trace和实现，新增本文档。未加载模型、启动训练/推理/仿真、检查N9运行状态或修改实现与历史产物。

## 1. 决策：先修运行可靠性，再讨论采样效果

最新权威交付是 [experiment_sampling_20260924_002](../../reports/sampling_execution_20260923/experiment_sampling_20260924_002/DELIVERY.md)。当前状态：**E2已冻结，E3双臂训练不完整，E4效果比较没有执行**。

下一阶段聚焦两个独立问题：

1. 为什么达到预算边界后仍产生23.890秒的报告超额？当前退出路径是否在预算耗尽后继续进行了可避免的计算？
2. 为什么同模型、同batch、同数据的一条示范，第二个arm在约300秒只到249更新，而第一个arm500更新约245秒？

先做有证据的时间对账与最小修复，再决定是否具备重做独立对照的条件。不能把时间差直接归因于采样算法；初始化、验证、I/O、CUDA同步、功耗/温度、桌面负载和挂起等均可能影响，但现有记录不足以唯一定位。

**不得恢复旧balanced到500、修改它的300秒上限、修改旧complete/hash、另取一个名字只补跑它，也不得把旧uniform500与balanced249的loss当成采样收益。** 未来重新实验是新协议、新授权下完整的两个arm，不是给旧实验补足预算。

本阶段不是继续改采样、加示范、换模型、加观测或跑空间矩阵。原CubePlace学生0/20结论不变；本次没有新的学生学会或泛化改善证据。

## 2. 证据与精确输入

```text
PROJECT = C:/Users/28389/Desktop/doastraforgpt
LAB = C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab
EVIDENCE = LAB/reports/sampling_execution_20260923/experiment_sampling_20260924_002
UNIFORM = LAB/.runtime/training/sampling_20260924_002_uniform
BALANCED = LAB/.runtime/training/sampling_20260924_002_balanced
```

这些是文档缩写，不是环境变量。所有写入仅允许PROJECT内，默认进一步限定在LAB。命令从PROJECT运行；支线CLI的run/config路径相对LAB。

优先读根AGENTS、`docs/AGENT_WORKFLOW.md`、`docs/RESEARCH_TRACKS.md`；本工作属L1，不修改S1论文，不访问doastra、不修改lerobot只读运行时。

本次HEAD：`e3cc60455d3de11e5b3ecf0e876b72f3edfa9b5d`。规划前Git无已跟踪文件修改，但仍显示未跟踪N9历史产物目录。它们不属于本任务，不清理、不纳入支线提交。本次没有检查它们的内容或活动状态。

### 2.1 本次重新核对的计数

直接读取两arm原训练报告和完整SAMPLING_TRACE，并与EVIDENCE中的报告副本比对：两份副本字节一致、trace SHA256与训练报告一致。未重新加载权重或重跑模型；checkpoint校验通过的结论来自上一交付，执行方按需复核。

| 项目 | uniform | motion-balanced |
|---|---:|---:|
| 实际/计划更新 | 500/500 | 249/500 |
| 报告seconds | 244.843 | 323.890 |
| 冻结每arm上限 | 300秒 | 300秒 |
| 超出上限 | 0 | 23.890秒 |
| trace更新数 | 500 | 249 |
| 样本数（batch4） | 2000 | 996 |
| 抽中M的样本数 | 361 | 601 |
| motion分支/均匀分支 | 0/2000 | 494/502 |
| 初始validation L1 | 0.957732 | 0.957732 |
| 最终validation L1 | 0.453988 | 0.622827 |

两arm初始参数hash相同：`6c9ebdce5b51c12af00b8057c78850bc309dbc7854461765a61d62494010c0b2`。
总报告时间568.733秒虽低于600秒总上限，**仍不能抵消balanced违反单arm300秒的事实**。两组更新数不同，validation L1不可用于采样效果比较。

`SAMPLING_COMPARISON.json`为`incomplete`，`metrics`和`gates`为null。比较器在推理前拒绝，未生成PREDICTIONS或PHASE_AXIS。采样频率仅为实现描述，不能说明拟合改善。

### 2.2 必须保留的版本背景

- experiment001是发车前冻结、因v2规格兼容问题被替代，没有对应效果试验；保留其SUPERSEDED记录。
- experiment002是实际运行身份，不被覆盖。
- 比较器运行后修复了v2字段兼容，`COMPARISON_SPEC_002.json`绑定其新hash。修复只使其正确拒绝不完整输入，没有产出有利指标。不要重新调整其门槛以接受249更新。
- 上阶段实现了支线资源范围 `resource_scope: manipulation_lab`：支线STOP/锁、GPU检查，未检查N9。此前“完全没有支线资源路径、必须检查N9才能运行”的旧规划不再是当前实现事实。

## 3. 当前代码支持什么判断

定点读取 `src/manipulation_lab/learning.py` 可以确认：

1. `while` 在每个优化步骤前检查剩余总时间；单次更新、checkpoint和验证没有自身预算准入检查。
2. 循环退出后仍调用 `checkpoint()`，然后无条件执行 `final_validation = validation(...)`，最后才把时间写入报告。
3. 模型构造、初始验证在启动计时之后；部分源数据审计和源码归档在该计时之前。需要明确计时起止，而不是笼统称“全部墙钟”。
4. checkpoint序列化使用GPU模型/优化器状态，可能有同步和I/O开销；其state中的elapsed是在保存前取值，随后elapsed文件和progress又在不同点取值。
5. report的complete目前主要看更新数；比较器另查秒数。达到500但总预算超额的运行可能在不同界面得到不同标签，需要统一语义。

这证明**退出后仍可能启动新的验证工作以及计时/状态口径需要收紧**，但尚不能证明23.890秒全部由final validation造成，或balanced速度差异是某一代码函数引起。必须先完成第4节的分阶段证据；没有历史时间戳的部分标为unknown。

## 4. B0：先离线重建时间线，不再优化旧模型

只读取EVIDENCE、UNIFORM、BALANCED中明确存在的manifest、training report、elapsed、progress、checkpoint receipt、采样trace及对应日志。需要冻结源码时只从各自source.zip提取到新报告目录审阅，不运行旧归档代码。不得扫描N9或全机进程。

产出 `TIMING_RECONCILIATION.json`：

- 每arm的配置/代码/runtime身份、开始记录、最后已提交step、各checkpoint及最终报告/计时记录。
- checkpoint payload内计时如需读取，使用原工具校验后在CPU上加载，不构造模型、不触发GPU。大文件只读一次，保存结果与hash。
- 对齐reported seconds、checkpoint elapsed、elapsed.json、progress和日志时间戳；比较差值时区分单调时钟累计值与UTC文件时间，不能把mtime当可靠阶段开始/结束。
- 能从现有记录证明的区间、只能给下界/上界的区间、完全未知的区间分开。
- 没有逐step耗时则不编造p95、GPU饱和度、热降频等结论。尤其不能用 `seconds/updates` 作为纯优化步骤耗时。
- 补 `ISSUE_REGISTER.md`：已证实实现问题与待测性能候选分别列出，按证据优先级选择修复。

本步骤不改变EXPERIMENT_SPEC、旧报告、checkpoint、比较结果或授权记录。两arm均作为已结束的历史实验保留，不提供恢复发车命令。

## 5. B1：明确新预算合同，再实现最小修复

### 5.1 建议的新合同

新运行区分：`wall_seconds`（进程整个工作时段）、`active_total_seconds`（冻结的计费范围，排除真正暂停等待）、各阶段时间和已提交更新数。旧`max_seconds`默认仍是原范围总活跃上限，不静默改为“只算优化器”来让结果过关。

建议新schema将预算语义版本明确写入TrainSpec/manifest/checkpoint：

- 计算阶段：初始化/恢复、初始验证、batch准备、forward/backward/optimizer、周期保存、最终保存、可选最终验证、报告写出。
- 资源等待/用户暂停等待单独记录，不算活跃计算；模型/数据加载和哈希审计是否计入必须在运行前定义。若调整旧起点，要用新schema，不重释旧记录。
- 每arm cap与全实验cap独立守卫。不能把另一个arm剩余时间转给超额arm。
- 设置**上限内的收尾预留**，不得额外加到总预算上。预留值来自有界测量并在启动前冻结，不在达到deadline后临时更改。
- 达到更新目标也应先通过预算与证据完整性检查；`updates_complete`、`checkpoint_committed`、`budget_compliant`、`validation_complete`和最终`status`分别记录。

### 5.2 停止与保存行为

1. 每次开始初始化/验证批次/优化步骤/周期checkpoint前进行准入判断；预算不足不开始新的可选计算。
2. 剩余时间进入收尾预留区时停止新优化更新，提交现有完整状态；不要为了凑500跨过截止线。
3. budget或用户pause触发退出后，**不得无条件启动final validation**。若无法在剩余预算内完整完成，写 `final_validation_l1: null` 和明确原因；不要用旧值冒充本次验证，也不让报告崩溃。
4. 完成的优化步骤在checkpoint中原子提交；只有提交成功才推进LATEST及completed计数。trace、RNG和optimizer与step对齐。
5. 保存不可在任意时刻强杀，否则违背无损恢复目标。一般操作系统和CUDA无法保证任意I/O/内核在硬deadline前完成，因此若不可分割步骤/保存意外超时，保留真实 `overrun_seconds`、状态 `BUDGET_OVERRUN`，禁止进入科学比较。不能用计时截断伪装严格300秒。
6. 发生技术错误保留失败记录和已提交checkpoint，不为了保存而把随机状态/样本游标写成未执行的step。
7. 超额或已用尽cap的旧run恢复仍拒绝。新运行暂停恢复从已提交计时状态与原子计时账本取一致上界，不重新发放初始化/validation预算。

报告器和TUI适配nullable validation及新状态；完整500更新但预算违规应明确显示，不能只显示绿色COMPLETE。比较器应验证预算语义、实际状态、两arm同合同，保持旧不完整对照拒绝行为。

### 5.3 计时实现与性能诊断

引入轻量、可注入clock的stage timing/ledger，记录边界或每N步聚合，不把每个tensor写到磁盘。单调时钟用于时长，UTC用于定位；运行恢复不跨进程直接相减旧monotonic值。

CUDA异步计时需说明范围：不要对异步调用的CPU返回时间直接当GPU耗时。总活跃时间在保存/停止边界确保涵盖已提交GPU工作；细分可用CUDA events在现有必要同步点读取，或在专门microprofile中同步。不能为了量时间每步新增同步并把受扰吞吐当原实现性能。

优先测：数据读取/normalize、sample候选选择、优化更新、validation批次、checkpoint序列化与写盘、trace/telemetry写盘。不要预先重写sampler或缓存整个数据集。若瓶颈在I/O或验证，先针对性优化；数值路径变化须另做等价验证，loss/model/data/采样概率不变。

## 6. B2：不依赖新效果实验的测试与有界工程预演

先做fake clock/小型fake writer测试，不为证明退出顺序运行500步模型：

| 情况 | 必须验证 |
|---|---|
| 优化前已耗尽预算 | 不加载或不更新模型，保留明确budget状态 |
| 步骤准入不足、达到预留区 | 不开始下一步，提交最后完整step |
| 最后一步/保存跨deadline | 报告真实超额，不标budget_compliant，不伪造elapsed |
| 预算/暂停退出 | 不调用final validation；报告null与原因，TUI可展示 |
| 500更新但预算不合规 | 比较器拒绝，在推理前停止 |
| 只有一arm完成 | metrics/gates仍为空，不比较不同更新数 |
| 阶段时间账本 | 无重复计费，缺失/负值/非有限值拒绝；账本总计与总时间差异有定义 |
| 多次暂停恢复 | 活跃时间累计，暂停等待不算；不能重置cap或漏初始化/收尾 |
| checkpoint/trace原子性 | pointer只能指完整提交，损坏仍拒绝；旧随机状态恢复合同不变 |
| v1/v2旧spec、未来新spec | 支持范围显式；未知版本拒绝，缺关键字段不按默认PASS |

回归中保留采样模式、subset保护、test样本隔离及用户恢复mock修改。只跑改动影响的测试；已有数值恢复证据未被影响则不重复大范围强杀演练。

资源与后续开发授权明确后，可安排**一个独立的microprofile任务**，它不是重跑效果对照：

- 两个模式各≤20实际优化更新，分别≤60秒，整个工程窗口≤180秒；不足则partial，不增加预算。
- 同设备/模型形状/batch/数据及相同checkpoint保存策略，先固定顺序与用途；从新的开发初始化开始，绝不读取旧balanced249继续优化。
- 只测组件耗时、保存/退出行为，不跑rollout、不计算采样效果门。phase时间和完整失败均保留。
- CPU假时钟/恢复测试验证语义；需要GPU测吞吐时沿用获准的支线scope及GPU资源检查，不查看N9文件或命令行。若设备繁忙则停止受阻步骤，不忽略preflight。
- 产生 `MICROPROFILE.json` 与短预演证据；停止路径不得因预算上限而启动新的完整验证。真实数据不能保证物理硬断电零损失，本阶段不新增该声称。

这些是下一阶段预算候选，不是本轮规划请求授予的运行权限。没有获准计算时完成B0/B1和纯逻辑测试，交付可执行结果与具体阻塞。

## 7. B3：修复后是否重新做采样对照

只有计时合同/报告一致、退出测试通过、短预演数据可信后，才写 `REPEAT_EXPERIMENT_PROPOSAL.md`。**本计划不自动执行新500步实验。**

新提案须解释原实验为什么无法回答问题、修复究竟改变了什么，重新冻结完整两个arm。从相同新初始化开始，双方同updates、同预算语义、同checkpoint/validation策略；不能复用旧uniform作为新balanced的控制。

根据microprofile估算：固定的500更新是否能在合理上限内完成，包括初始化、周期保存和收尾余量。若不能，提供两种明确候选供后续授权：同原总上限下降低双方更新数，或经用户批准另设足够时间预算。两者都属于新科学协议，不能默认为只“技术重试”。

时间外推要给测量范围/冷启动/最慢模式假设，不能仅用uniform每步平均值预测balanced；硬cap和预计时间分开。新的初始化/采样/顺序seed执行前审计；旧85201/85202/85203已经使用，不再叫fresh。

重新比较时保留原主指标H、两个水平轴门、天然起点分布、raw/clip辅助及test隔离。不因为此次超时就修改统计门槛。若用户不授权新实验，交付修复和提案即可，不自动启动空间评估。

## 8. 最小开发范围与未来交付

主要文件：`LAB/src/manipulation_lab/learning.py`、必要的telemetry/计时小模块、`scripts/compare_sampling_arms.py`、sampling monitor/报告消费者及对应tests。先查实际依赖后改，避免扩展为整个运行系统重构。

不动：env/expert/specs中的任务成功定义、dataset内容/统计量、采样候选M/概率、模型结构、LeRobot源码、N9主线、已完成论文、旧run/hash/配置上限。

当前支线已有`resource_scope=manipulation_lab`且experiment002记录了获准使用。后续沿用其隔离边界，不再把已解决的旧资源问题写成唯一阻塞，也不能扩大为读写N9。共享GPU0%只是一时观测，继续遵守单worker、资源检查和明确运行窗口。

建议新输出：

```text
LAB/reports/training_budget_audit_20260924/<id>/
  BASELINE.json
  TIMING_RECONCILIATION.json
  ISSUE_REGISTER.md
  BUDGET_CONTRACT.md
  TEST_EVIDENCE.md
  MICROPROFILE_SPEC.json      # 仅已准备且用途明确时
  MICROPROFILE.json           # 未运行时不伪造
  REPEAT_EXPERIMENT_PROPOSAL.md
  DELIVERY.md
```

当前只创建本计划，其余文件是待交付规范。新报告包括每项证据的来源/hash、actual/unknown、更新数、budget状态、收尾开销、模型参数是否受修复影响、哪些路径没有测试，以及精确重入方式。

完成标准：至少定位并修复预算耗尽后无条件可选验证等可证实问题，建立一致计时/状态合同和负例测试；有运行授权时完成短工程预演。若无法从历史记录解释23.890秒全部来源，如实留unknown，并用新instrumentation防止下轮再盲测。该完成标准不要求、也不允许用采样效果正结果代替工程验收。

## 9. 可复制给下一执行 Agent 的任务

> 请执行 `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab/plans/20260924_training_budget_audit/NEXT_STAGE_PLAN.md` 的开发任务。experiment_sampling_20260924_002已结束且不完整：uniform500/500、244.843秒；balanced249/500、323.890秒，超300秒上限。禁止续跑/改cap/改hash或换名补balanced，也不要比较两组loss。先离线对账历史时间，再修预算准入、收尾验证、计时账本与结果状态，写针对性测试。沿用manipulation_lab资源边界，不访问或控制N9。真实短工程预演按本计划限额和当前明确授权执行；新效果对照仅准备提案，不自动发车。保留所有旧产物，区分实现修复、性能原因仍未知、采样效果未知与学生仍未学会。
