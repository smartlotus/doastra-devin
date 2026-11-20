# CubePlace 下一阶段综合计划：先完成工程实测，再恢复学习研究

> **计划权威状态（2026-09-24 晚更新）：本文件已被后续真实执行结果取代，不要再按 N0–N3/N6 文案执行。**
> 当时提议的预算工程微预演与新的 500 步双臂采样提案已被实际发生的事件覆盖：采样臂 500 步对照已完成
> （`../../reports/sampling_execution_20260923/experiment_sampling_20260924_003/DELIVERY.md`），
> C3 全 train/validation 离线判别已完成（`../../reports/c3_offline_20260924/diagnostic_001/DELIVERY.md`），
> 当前唯一有效的下一阶段是 CubePlace 独立研究路线中的 C3 x 位移 home 开发试点
> （`../../reports/c3_home_pilot_20260924/experiment_001/HOME_PILOT_PLAN.md`，入口 `Start_C3_Home_Pilot.bat`，
> 需要用户手动发车）。权威索引见 `../20260924_cubeplace_first_class/RESEARCH_PROGRAM.md` 与
> `../../README.md`。本文件保留为历史交接记录，不再授权任何运行。

日期：2026-09-24。交付：结合最新工程结果与其他AI路线的本地执行交接计划。
本轮只读分析并新增本文；未运行GPU检查、训练、仿真、微预演或N9状态检查。

## 1. 当前决定

采纳 [CubePlace独立研究路线](../20260924_cubeplace_first_class/RESEARCH_PROGRAM.md)的定位：CubePlace与PushT在L1中并列，各自拥有能力基线、数据与独立确认。并列不等于两方向同时占GPU，不等于立即执行全部长期研究门，也不改变已完成S1论文的状态。

**近期只推进一条依赖链：C0真实工程微预演验收 → C1新的完整采样对照提案 → 获授权后C2两臂效果实验。** C3基础任务能力是研究主目标；C4–C7数据队列、剂量、空间、策略家族和跨任务综合保持条件性路线，不在当前预算内展开。

当前缺少的是修复后真实GPU计时证据，不是另一轮采样实现、全套诊断或运行框架重构。已有预算代码/测试结果保留。若本阶段受资源门阻塞，交付明确的等待状态，不连续创建新方案或通过换run名重新试验。

本文件是规划，不授予发车权限。用户点击已交付BAT或明确要求执行微预演时，只覆盖该工程微预演；500步研究对照和后续正式任务学习需单独明确授权，不能自动衔接。

## 2. 精确入口与证据优先级

```text
PROJECT = C:/Users/28389/Desktop/doastraforgpt
LAB = C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab
AUDIT = LAB/reports/training_budget_audit_20260924/timing_001
PROFILE = AUDIT/MICROPROFILE_SPEC.json
LAUNCHER = LAB/Start_Budget_Microprofile.bat
SUPERVISOR = LAB/scripts/run_budget_microprofile.py
OLD_PAIR = LAB/reports/sampling_execution_20260923/experiment_sampling_20260924_002
```

以上仅为文档缩写，命令从PROJECT执行，支线参数相对LAB。优先读取根AGENTS、`docs/AGENT_WORKFLOW.md`、`docs/RESEARCH_TRACKS.md`，然后读AUDIT的DELIVERY/BUDGET_CONTRACT/TEST_EVIDENCE/MICROPROFILE_SPEC/LAUNCHER_RECEIPT。

近期实现步骤以本文为入口；长期研究目标以CubePlace独立路线为背景。原预算审计计划、旧500步计划、diag_002和analysis_001均为可追溯历史，不自动按旧文案重开已完成工作。

当前Git存在其他AI修改的研究路线、主README索引和新CubePlace路线目录。不要还原、顺手改写或自动提交这些改动。本轮不修改它们，只在支线新增综合计划。未跟踪N9产物不读不动。

## 3. 最新阶段事实与解释边界

| 状态 | 已有证据 | 可以说什么 |
|---|---|---|
| 原任务学习 | 专家64/64；train40/validation12/test12；ACT3000更新；原闭环0/20 | 工程可运行，学生能力尚未建立 |
| 采样效果对照 | uniform500/500、244.843秒；balanced249/500、323.890秒 | 对照不完整，不能比较两组效果 |
| 历史超时对账 | balanced最终checkpoint入口316.578秒；其后至报告7.312秒；200→249区间181.610秒 | 不能把全部超额归因于最终验证，慢区间的具体组件原因仍未知 |
| 预算修复v2 | 阶段账本、准入余量、预算/暂停出口跳过终验、真实overrun状态、比较器/TUI一致性 | 代码和定向验收完成，不等于真实GPU工程验收完成 |
| 新微预演 | 两个20更新/60秒arm，180秒整体窗口，BAT与监督器已实现 | 准备完成；本次检查未发现两个明确新run或MICROPROFILE结果 |
| 资源门 | 历史08:46记录为0%利用率，但有QQ.exe及名称权限不足条目，故拒绝 | 那次未启动；不是当前进程快照，也不能凭名称推断谁在训练 |

AUDIT记录了预算逻辑、真实CPU ACT恢复、比较器、TUI、启动器mock等测试。不要把有重叠的测试组相加为独立总数，也不要把CPU通过说成GPU时序已证实。`STATIC_READY`、`LAUNCHER_RECEIPT`、`RESOURCE_PREFLIGHT`都不是`MICROPROFILE.json`。

当前v2的15秒初始化、20秒step准入和10秒收尾余量是保守候选，不是已经测出的单步最坏耗时。尤其旧16.578秒是超限量，不是某次optimizer update耗时；这些值可以作为待验证工程保留量，不能据此宣称性能根因已定位。

## 4. 对其他AI规划的取舍

| 建议 | 处理 | 理由 |
|---|---|---|
| CubePlace成为独立L1任务 | 采纳 | 它需要自己的可重复学习与研究结论，不只是PushT展示 |
| 先运行现有预算微预演 | 采纳，为唯一近期计算任务 | 没有真实profile就无法可靠预算新对照 |
| 机械复制PushT各阶段与相同规模 | 不采用 | 动作、接触、任务难度与成功规则不同 |
| C3→C7长期路线 | 保留为条件路线 | 在home仍0/20时不应直接启动空间/多模型矩阵 |
| 微预演后自动重跑500步 | 不采用 | 须先分析预算可行性，再审阅并授权新的完整两臂 |
| 持续修预算直到所有历史慢因都找到 | 限制范围 | 修复可验证的计时/退出缺陷即可；没有证据的温度/争用原因保持unknown，避免工程循环无限延长 |

采样是当前的一个候选机制，不是CubePlace长期路线的唯一入口。完整对照若不能带来小集拟合改善，应回到基础任务学习问题，不继续无界调采样阈值。

## 5. 近期执行步骤

### N0 — 只读检查本次微预演是否已有产物

下一执行方只查PROFILE中指定的两个run和AUDIT/MICROPROFILE.json。若已有结果，先验证并从N3开始，不再点击BAT；若只有单arm/partial，按既有合同解释，不重命名或删除输出再运行。

审计范围限定LAB；不读N9状态、STOP、锁、日志、命令行，不暂停/恢复/kill N9，不读doastra，不改lerobot。首次核对清单包含：配置、源码、runtime、dataset/subset哈希、候选seed、支线STOP/worker锁、启动器receipt。保存日期，不声称历史readiness永远有效。

### N1 — 获授权后取得真实可用的GPU窗口

沿用现有 `resource_scope=manipulation_lab` 和生产GPU gate，不建立另一个绕行入口。

- GPU利用率为0不能覆盖非排除计算条目；未知权限条目不能被任意添加到白名单。
- 不主动终止QQ或其他软件。可以把当前gate实际报告的阻塞项告知用户，由用户选择关闭相关占用或安排空闲窗口；历史PID不能作为当前kill目标。
- 如疑似Windows图形进程被gate保守拦截，先形成独立、可核验的分类问题；未经核实不改排除规则。本轮不将修改资源门作为默认任务。
- gate未过记 `WAITING_FOR_GPU_WINDOW`，保持没有训练子进程；不要忙循环反复启动BAT。没有新资源状态或用户指令，不重复无意义预检。

原N9资源检查限制已由支线scope解决一部分，不再要求用户允许检查N9才能推进；但支线scope仍必须通过自身实际资源保护。

### N2 — 只运行已准备好的工程微预演

当前真实入口：

```text
C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab/Start_Budget_Microprofile.bat
```

打开/执行BAT必须有用户明确操作或启动指令。本次“做下一步规划”不等于要求点击它。

固定范围：uniform→motion-balanced，分别最多20更新/60活跃秒，总活跃≤120秒、整体墙钟窗口180秒。从第一条授权train dispatch开始计整个窗口，第二arm只有剩余窗口允许时准入。到期请求当前run STOP，等待原子提交，不硬杀、不扩容。若收尾越界，记录真实overrun，不截断计时。

保持PROFILE中的model/data/sampler/seeds/新run路径不变；重查发现输入漂移时拒绝。源码需要修复则保留旧候选和拒绝记录，另建有说明的候选身份，不修改旧hash让它通过。没开始训练的静态拒绝与已消耗预算的试验分别记账。

本微预演只回答成本、退出和保存合同，禁止输出采样效果门、rollout或任务成功率。学生loss仅可作为数值健康检查，不能用于挑更好的arm或更改执行顺序。

### N3 — 从原始账本验收，不只看是否20/20

必须读取两run的manifest、训练报告、budget ledger、progress、checkpoint receipt、sampling trace，以及监督器开始/结束、stop理由和实际退出状态。校验器不能只复制“PASS”字段。

产出/核验MICROPROFILE至少包括：

1. 两arm实际更新数、预算状态、active与wall时间、各阶段累计值、剩余余量、overrun、验证是否执行/为何跳过。
2. checkpoint完整性与step、model/optimizer/RNG/采样trace身份；已提交记录保留，未提交的pending不能算成功。
3. stage totals与active总时长的对账误差及容差来源，恢复不重复计费，窗口180秒的准入和停止行为。
4. 初始化、batch/优化、周期保存、终验、最后保存的实测范围。CUDA异步的计时口径写清楚，不能把CPU异步返回当GPU工作总耗时。
5. 监督器整体窗口到期时不开始第二arm；若某arm提前结束为partial，不包装为完整500步能力验证。
6. 每项输入/产物的hash与未知项；只检查指定run，不扫描所有历史实验。

分别给出两种状态：

- **预算/退出工程验收**：状态真实、数据可恢复、未违规放行；按设计提前停止也可能说明保护有效。
- **500步预算外推可用性**：是否有足够稳定的优化更新与保存样本。只有0–2次更新或没有保存样本时，不足以外推，不能因为保护通过就假设速度可信。

若真实微预演失败，仅修复由该证据指向的工程问题，补最小负例和受影响检查。下一次试验的身份/预算须单独说明和获准，不能悄悄循环。若纯资源拒绝，不改模型或采样器。

## 6. 微预演后的新采样对照提案

只在N3有可信实测后，生成 `REPEAT_EXPERIMENT_PROPOSAL.md`，不要先填一个看似精确的时间上限。

估算至少拆分：

```text
T_arm(N) = 输入准备与加载 + 初始化/初验
         + N × 保守的每更新实测耗时
         + ceil(N/checkpoint_every) × 保存开销
         + 终验/报告 + 既定收尾余量
```

实际计算时排除阶段重复计数，说明优化阶段是否已含batch读取。仅20步的均值不能代表长跑尾部或热状态；分别报告两arm实测、冷启动与稳态，采用较慢模式的合理上界，不伪造高置信p99。

提案列两种选择：保持旧时间成本约束、共同降低更新数；或保持两arm500更新、明确申请足够新时间预算。不得直接复用已完成旧uniform500配新balanced，也不得恢复已超额旧249到500。

仅一个新独立双臂计划：same subset、原40条train统计、相同初始化、相同模型/优化器/执行方式、唯一采样分布差异。新seed按本模块记录审计，顺序冻结。原R/H拟合/增益门、raw主指标、天然评价分布、test隔离均不改变。

原schema兼容问题已经修过；新冻结前做真实spec与比较器的静态兼容检查和不完整输入负例，避免训练结束才发现字段不兼容。比较器仍须在不完整或超额时拒绝推理。新实验结果不预写。

## 7. 与CubePlace长期路线的连接

### C2退出后的决定

| 结果 | 紧接着的工作 | 不允许 |
|---|---|---|
| 新两臂不完整/预算违规 | 结果标incomplete，具体故障交接 | 不追加旧预算、不拿不等更新loss比效果 |
| 两臂都不能拟合 | 结束这轮采样充分性检验，提出一个任务学习竞争假设 | 不循环调整M/阈值/概率直到过门 |
| 两臂拟合但balanced无增益 | uniform继续作为简单基线 | 不把未见增益说成采样普遍无效 |
| balanced离线过门 | 按原限定和独立授权做≤4次开发闭环 | 不声称学生学会，不直接20次/空间大矩阵 |
| 开发闭环出现真实抓起放稳 | 进入C3独立home能力确认提案 | 不将训练场景复现当泛化 |

### C3先于大规模C4–C7

C3的出口必须是足够的、预先冻结的home闭环能力与阶段失败统计，不是500更新完成或L1下降。先确定实际用途所需的最低成功率及置信要求，再据实测成本决定reset/seed规模；在正式确认前固定阈值，不在看到结果后调整。

CubeLift学生可作为抓取/抬升诊断，不替代CubePlace的搬运、释放和稳定放置验收。若改观测或动作表征，另起任务/数据合同，不在旧bundle插真值或悄悄改变成功定义。

C4独立队列×优化seed、C5空间响应/分配干预、C6第二策略家族/机制和C7跨任务确认继续保留，但没有自动预算。不得把chunk内部motion-balanced起点采样与“示范空间分配balanced”混称同一种干预：前者是帧采样，后者是episode空间选择，属于不同科学因素。

推理阶段不可接收物体/目标真值、专家phase/动作或motion候选。两任务按各自成功定义分别报告，不合并PushT/CubePlace成功次数，不把相同整数seed当跨任务配对。

## 8. 交付和完成标准

建议新的综合执行报告根：

```text
LAB/reports/cubeplace_next_stage_20260924/<unique-id>/
  BASELINE_AND_DECISIONS.md
  MICROPROFILE_REVIEW.json       # 指向原始microprofile，不篡改其状态
  REPEAT_EXPERIMENT_PROPOSAL.md  # 只有可信profile后生成可执行预算
  DELIVERY.md
```

已有监督器会在AUDIT下写它规定的MICROPROFILE.json，保持其接口；综合报告只引用它，不能另外造一个同名摘要冒充已执行。没有结果时写READY_FOR_MICROPROFILE或WAITING_FOR_GPU_WINDOW，空数值用null，明确未执行步骤。

本轮计划不创建第二套调度系统、不要求重新做所有测试、不重开PushT/N9、不改论文或全局环境。运行工具可靠性和模型学习问题分开完成；如计算受阻，能完成的静态提案/代码审查继续做，但不据此宣称实验已结束。

完成N0–N3的证据是：真实profile或真实拒绝原因、原始账本可对账、预算状态准确、明确的500步成本可估/不可估结论。完成C1的证据是可审查的新独立实验规格及授权边界，而不是新模型成功。长期项目仍在研究开发，后续科学结论由原始记录升级。

## 9. 给下一执行 Agent 的简明指令

> 从 `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab/plans/20260924_integrated_next_stage/NEXT_STAGE_PLAN.md` 接续。CubePlace已被列为与PushT并列的L1任务，但近期仅推进预算工程微预演及其后的新双臂提案。先查明确profile产物是否已存在，不重建已完成的预算修复；保留旧0/20和500对249的不完整实验。用户明确启动后才运行Start_Budget_Microprofile.bat，资源门正常通过才开始，各20更新/60秒、总窗口180秒，不kill其他程序、不访问N9、不忽略未知GPU条目。微预演记录可信后再提出新的完整采样对照，不能自动500步发车。若资源或证据不足，交付具体阻塞与已完成内容，不填造指标。不得把motion起点采样、空间示范分配和跨任务泛化混为同一结论。
