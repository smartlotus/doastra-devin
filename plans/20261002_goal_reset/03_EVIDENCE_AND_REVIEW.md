# 证据复核、阅读范围与定向文献

版本：20261002-r1  
项目快照：工作区 `doastraforgpt` / `422414d348a0`，分支 `codex/manipulation-sampling-execution`，连接返回 HEAD `7db273454`，dirty=true。  
所有工作区路径均相对 `C:\Users\28389\Desktop\doastraforgpt`。本轮通过所选插件读取，未运行 Windows 命令，未重新训练、评测、重哈希全部轨迹或改变运行状态。

## 1. 四种证据不能混写

**直接读取**：本轮取得文件全文或指定行、配置字段、源码条件。  
**报告记载**：本地报告称已执行、测试、重哈希；本轮阅读该报告，不冒充再次执行。  
**本轮算术复算**：从已读条件表转录计数，独立算术核对；附件 JSON 保存输入和结果，不认证原始 NPZ。  
**规划建议**：预算、模型质量要求、压缩比例和新目录等，尚未由新实验执行或证明。

这四种层级分别写在下面。连接器 `execution_summary` 返回空列表，不等于本地没有跑实验；只能说明这个连接器的 harness 没有返回执行记录。最新实验事实仍可由具名本地收据读取。

## 2. 最新终局与旧入口冲突

[W01] `reports/l1_s1_s2_s3_chain_20261001/CHAIN_FINAL.json` 全文 1–97；同目录 `CHAIN_FINAL.md` 全文 1–21。终局时间 `2026-10-02T02:58:03Z`＝日本时间 2026-10-02 11:58:03。

报告写明：8 个 PushT 模型和40个条件单元已完成；CubePlace 基线到科学负结果；M00 不准入并停止 M01；链已到合法终局。`chain_complete=true` 是工作流程完成，不代表方法有效或蒸馏完成。

[W02] `plans/LATEST.md` 全文 1–76，首段仍为10月1日中午 A00–A09。它晚于上一轮计划，但早于 [W01]。因此本轮最初从该索引看到的“B/C/M尚未运行”不能作为最终现状；已沿目录进一步找到新终局，最终判断采用后者。

[W18] `reports/l1_model_master_20261001/CHAIN_CONTRACT.md` 全文1–74：运行链S1=B00/B01，S2=C00/C01，S3=M00/M01。原许可记录是这条具名、有界链的许可，不自动覆盖本包新目标下的蒸馏研究。

终局 JSON 保留了旧 M01 准入快照中的“S2还未完成”与 `ABORTED_STOP` 步骤字段。它们不能覆盖已经存在的 S2_DECISION；应在用户入口中区分历史阻塞与实际终局。本轮没有据这些旧字段宣布实验仍运行。

## 3. RC0 复验：复算结果和新发现

[W04] `runs/l1_rc0_replication_v2_ef603edb6933/ANALYSIS.json` 全文1–483。以下八行是本轮从该表转录的成功数，每个数字分母均50：

| 队列 | 种子 | 臂 | home | x−20 | x+20 | y−20 | y+20 |
|---|---|---|---:|---:|---:|---:|---:|
| A | 4421 | ABS | 29 | 17 | 17 | 23 | 17 |
| A | 4422 | ABS | 28 | 20 | 17 | 23 | 14 |
| A | 4421 | EE_REL | 27 | 19 | 22 | 28 | 26 |
| A | 4422 | EE_REL | 26 | 23 | 21 | 21 | 25 |
| B | 4421 | ABS | 15 | 12 | 15 | 13 | 13 |
| B | 4422 | ABS | 15 | 11 | 11 | 9 | 12 |
| B | 4421 | EE_REL | 17 | 10 | 14 | 13 | 9 |
| B | 4422 | EE_REL | 19 | 20 | 11 | 18 | 14 |

复算：
- ABS：home87/200＝43.5%；shifted244/800＝30.5%。
- EE_REL：home89/200＝44.5%；shifted294/800＝36.75%。
- 四个队列×种子 dG：10.5、8、−3.5、10pp；均值6.25pp。
- 对应 dH：−4、−4、4、8pp；均值1pp。
- 队列A：dG9.25pp、dH−4pp；队列B：dG3.25pp、dH6pp。
- 全部2000条是本分析表所列计数，本轮没有逐条重新检查NPZ。

### 3.1 新发现：输出标签未完整消费冻结 gate

[W05] 同run `CAMPAIGN_CONFIG.json` 已读265–298，冻结 gate含：
`require_each_cohort_mean_dG_positive=true`、
`require_each_seed_dG_positive=true`、
`mean_dG_min_pp=5`、`mean_dH_min_pp=0`、`min_common_valid_per_cell=40`。

[W06a] `scripts/l1_rc0_replication_v2_operations.py` 已读195–330。`analyse()` 计算队列内种子结果，再用 `both_positive` 检查队列均值，最终正向判断没有引用 `require_each_seed_dG_positive`。预算是否合规也未在该正向分支显式检查；本次报告账本在cap内，所以后者目前不改变实际数字，但新分析器应全字段消费。

**直接确认的是“字段没有被执行”，不是事后替原协议决定语义。** 原人类计划 [W19] 第5.3节强调队列均值门，冻结机器配置又保留种子门，因此应按冻结前优先级和修订链一次裁决。每队列种子语义下 −3.5pp不通过；跨队列种子平均语义下两个值为3.5、9pp。不得事后选择后一种解释以获得通过。

建议将目前项目叙述写为：

> 平均效应正向、具有队列与种子异质性；原程序输出正向复验标签，但完整 gate 认证待离线勘误。不追加数据，不撤销观测数字，也不宣称全面通过。

### 3.2 新支持分布与成本范围

[W06b] `research/generalization/rc0_replication_v2.py` 已读1–250/731：原提案40次home尝试被事前改为五种训练位置的结构化池，以匹配既有数据构造器；声明的24条train分布为16/3/3/1/1，validation每条件1条。实际使用成员仍应由G00核验。这个改变影响“复现同一数据分布”的说法，不能仅因更新数相同而忽略。

[W04] cost条目48个＝8训练＋40评测；11840.705s训练＋13732.581s评测＝25573.286s＝7.10369056h。它不单独证明专家采集、准备、全部失败身份也已经入账。15h是原新链事前修订的上限，不是本次新蒸馏授权。

## 4. CubePlace：新的初始化试验已关闭

[W07] `extensions/manipulation_lab/reports/c_base_competence_v2_20261001/S2_DECISION.json` 全文1–666。

报告给出48/48专家尝试合格、30/9/9数据划分；随机与预训练初始化，各两个种子，4个10000-update模型，全部50回合完整完成，**每模型0/50、总0/200**。判定 `BASELINE_NOT_QUALIFIED_CLOSE_VERSION`，不是技术未完成。

这不是旧C01结果的另一写法，是新初始化比较。不得再次提出“接下来比较随机和预训练”而不承认已做。初始化文本常量仍写random，但预训练臂有首层卷积与参考权重相等的记录；本轮读取收据，不因此声称独立检查了全部网络权重。

其条件是两RGB、6关节＋仿真goal reference，不能称为不含目标真值的纯视觉设置。200个reset按模型分配不同窗口，不能按配对同reset统计解释两初始化差异。全任务仍含抬起、放置、释放、撤退与稳定。

账本3618.924s为四训练＋200评测；准备与采集等另记。平均0%不证明所有预训练或所有数据方案不可能有效，只说明当前完整任务能力未建立。下一步暂停新增CubePlace训练是本包的资源排序建议，不是永久关闭任务。

## 5. M00/M01 与历史 RC1：分别保留，不能混淆

[W08] `reports/l1_m00_admission_20261001/M00_DIFFERENCE_REVIEW.md` 全文1–227及 `CONDITION1_READING_ADDENDUM.md` 全文1–54。  
[W09] 同目录 `M00_LICENSING.json` 全文1–20。

新候选被定为基线/复现及工程修复，不准作为新方法进入原计划的付费采集；M01未运行。[W01]明确没有花这个后续pilot预算。它是准入/研究定位结论，不是新候选的闭环负结果。部分文献只完成摘要或正文阅读，不能推成“已排除所有创新可能”。

[W11a] `reports/research_audit_20261001/rev_001/RC1_CORRECTION.md` 全文1–97：
旧RC1主矩阵BC34/493、UNIFORM0/500、WEIGHTED0/500，总1493/1500；缺7保持缺失；WEIGHTED相对BC dG−7.25pp、home−5pp，和UNIFORM是平局。报告记载1493个轨迹哈希已对账；本轮未再执行。

旧BC与一致性臂采样不同、UNIFORM与WEIGHTED的lambda不同，因此不能把全部差异归因一致性或权重。报告另有“共用评测reset就不是独立训练队列”的概括，本包不采用这种判法：评测配对与训练队列来源独立性是不同层次，须分别核查。

[W15b] `ADDENDUM_A05_INSTALLED_LATENT_PATH.md` 全文1–52：
安装版LeRobot的训练posterior与部署zero-latent路径有字节级核查记录，原RC1hook在训练posterior上。它支持“没有直接约束实际部署前向”的限定；**不推出该正则项不可能通过共享参数影响部署**，也不证明这一个因素造成零成功。真实双分支数值前向探针仍记NOT_RUN。

旧负结果及停止决定保留，不由于新审计而自动续跑或改原阈值。

## 6. 原始目标与“是否已经调好、蒸馏好”

[W03] `docs/RESEARCH_PROJECT_GUIDE_20260916.md` 已读1–420/425，尤其历史表H0/H1：
原始动机是ACT/Diffusion准确率与成本；路由、蒸馏是可选方向，之后转向空间泛化。其第7节将routing/distillation列为需要先有互补性或压缩需求证据的条件路线。

该文保留的历史实例结果为：home ACT A0 79/100、Diffusion83/100；target x+20mm为22/100和70/100；joint x+20mm为13/100和63/100。它为“先检查是否有现成有用教师”提供线索，不是与新RC0数据池直接横比的公平架构结论。

[W12] `reports/post_n8_closure_v2_20260921/FINAL_SYNTHESIS.md` 全文1–107：N8四个新种子的1000→4000更新配方在该home窗口由3.21%升到13.34%，同时改变日程。报告明确没有建立架构优势或部署可用性。不能把有过配方试验称为“最优参数已确定”。

[W16] `src/spatial/core.py` 全文1–173；`scripts/n6_diffusion.py` 已读105–205/332。前者绑定模型资源；后者基于专家缓存构造2帧观察，生成新的Diffusion学生并执行原训练目标，不是读取一个神经教师蒸馏其输出。`num_train_timesteps=100`的注册检查不等于本轮已经测过真实推理NFE。

[W17] 对 `research/*.py` 的 `distill|teacher_policy|teacher_loss|蒸馏|route_policy` 搜索未返回匹配；这是指定范围词汇检索，不足以证明全仓绝不存在任何蒸馏函数。结合最新已执行协议，尚未发现可验收的“指定神经教师→压缩学生→能力与资源对照”完整链，故不能宣称蒸馏已完成。

对papers目录的检索显示，旧稿表5明确称episode平均墙钟时间不是隔离神经推理延迟。没有重新测量前，不能把它换算成本机模型每秒决策频率。

[W10] `papers/20260922_nature_structure/README.md` 全文1–46：论文轨道S1科学初稿已完成，不等于发表，不含新蒸馏方法。它与运行链S1重名，是用户混乱的一项具体来源。

## 7. 资源与目前没有做的验证

[W13] `reports/research_audit_20261001/rev_001/RESOURCE_ESTIMATE.json` 全文1–64，记录2026-10-01逻辑CPU32、RTX5060Laptop约8GB、torch2.10cu128；这是本地报告的测量，不是本轮实时硬件探测。

[W14] `docs/HANDOFF_ENVIRONMENT.md` 全文1–130，记录9月28日生产Python3.10.20、LeRobot0.4.4等版本。该文件的磁盘、远端分支、checkpoint数量均是旧时点，不能冒充10月2日最新。最新终局磁盘98.6GiB采用[W01]的时间戳，也不承诺当前仍空闲。

[W11b] `reports/research_audit_20261001/rev_001/RELEASE_READINESS.json` 全文1–317，A00–A09定向单测78/78，root suite未运行。B/C/M当时尚未运行的状态现被[W01]取代，不能照搬。

[W15a] 同目录 `UNREAD_OR_BLOCKED.md` 全文1–72：前一执行包是261个Python的结构扫描、509源树文件等哈希盘点，而深读只有12个关键源码文件；这不是全仓语义审阅证明。其中安装库未核查的旧项又被[W15b]更新。必须按字段和日期区分，不能整份文档一起当最新或一起丢弃。

本轮未重哈希历史`source.zip`，未读取所有checkpoint张量，未运行当前完整测试，未实时验证全部进程；这些限制不妨碍确认新链终局、复算表中数字或识别当前分析器漏门。要启动新实验的必要缺口已在G00–G02具名，不要求再完成无界审计。

## 8. 本轮阅读范围

这是一轮“沿原目标—最新合同—终局结果—关键实现”的复核，不是把整个目录所有文件逐字读完。用户要求的全目录所有文档逐字审阅尚未达到；没有用“清点了目录”代替“理解了每份文件”。

直接读取范围包括上述W01–W19所列文件，另读根AGENTS及项目开发规范正文，用于理解项目既有结构。以下清点均为元数据：
- `plans/` depth=2：148项；
- `reports/` depth=2：372项；
- 最新审计rev001：42项；
- RC0复验run根：59项。

大文件按页阅读或明确行范围；`.npz`、视频、图片及全部历史稿件没有全量展开。搜索命中只支持命中行，没有把未取得的上下文当已读。当前证据来源由所选插件返回；本包不虚构它没有提供的filecite标记。

继续推进不需要再次“先读完所有历史文件”。只要新增研究触及未核验的接口，再定向补读其依赖与测试，并在覆盖账本追加。第一工作包不重复A00–A09的整套任务。

## 9. 定向联网研究：蒸馏可行，但不是自动成功

检索/复核日期：2026-10-02。使用原论文HTML、arXiv记录和官方项目页，没有把网页摘要等同本地复现，也没有下载或运行新模型。

### R01 — ACT 原论文
Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware。
https://arxiv.org/abs/2304.13705

用途：澄清动作片段和执行策略；不是提供本地最优参数。本文的具体输入、成功判据仍以本地合同为准。

### R02 — Diffusion Policy 官方项目与论文入口
https://diffusion-policy.cs.columbia.edu/

用途：澄清条件动作生成与策略家族。不能由官方其他任务结果保证本地历史checkpoint能力。

### R03 — One-Step Diffusion Policy（OneDP）
原始HTML版本v1，2024-10-28：
https://arxiv.org/html/2410.21257
记录：https://arxiv.org/abs/2410.21257

用途：原文给出从已训练Diffusion到单步生成器的蒸馏路径。实现使用教师同型结构初始化，因此本包把计算加速与参数压缩分开。论文任务与算力不是本地结果；只作为G04实现核验的首选近邻，不复制其倍率和成本作本机承诺。

### R04 — Consistency Policy
Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation。
https://arxiv.org/abs/2405.07503
正文：https://arxiv.org/html/2405.07503v1

用途：说明少步策略蒸馏已有先例，也说明教师参数化/采样合同重要；不是给本地DDPM随意替换一个scheduler的授权。

### R05 — One-Step Flow Policy
One-Step Flow Policy: Self-Distillation for Fast Visuomotor Policies，2026年3月预印本。
https://arxiv.org/abs/2603.12480
正文：https://arxiv.org/html/2603.12480

用途：从零训练与自蒸馏是另外一条研究路线，并不要求先有外部Diffusion教师。其论文训练资源与本机8GB条件不同，不能自动选择为本地首轮。它也说明“单步快速策略”本身不是尚无人做过的新颖性主张。

**本包的研究选择是推断：**已有方法足以支持先做有边界的基线与蒸馏可行性验证；真正本地问题是教师是否合格、压缩目标是否明确、成本是否承受、闭环能力是否保留。文献没有替本项目证明这些条件已经满足。

## 10. 其余来源对应

[W19] `plans/20261001_evidence_repair_and_research/02_LONG_TERM_STRATEGY.md` 全文1–148：上一轮阶段映射、队列门、CubePlace初始化提案与候选定位。本轮不再把已消费的提案当未完成任务。

[W20] 根`AGENTS.md`全文1–69、`.agents/skills/doastra-research/SKILL.md`全文1–60：记录项目既有操作偏好和分线约定。读取项目文档不产生新的发车、发布或远端备份权限。

[W21] `workspace_info`即时返回和`execution_summary(limit=5)`即时返回：前者给身份/HEAD/dirty，后者没有记录。两者是连接器读数，不是已经保存到Windows的本轮收据。

## 11. 本轮交付性质

附件均在本对话下载目录生成。所选插件没有写文件或执行命令能力；本轮没有写入Windows项目、执行训练、运行GPU测速、停止进程或推送Git。

`ARITHMETIC_RECHECK.json`是本轮本地算术；`PACKAGE_MANIFEST.json`与`PACKAGE_QA.json`只验收本包生成文件的完整性及内部链接，不认证用户工作区的科学结论。
