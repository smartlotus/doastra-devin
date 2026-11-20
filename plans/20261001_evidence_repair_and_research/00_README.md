# doastraforgpt：项目审计与下一阶段计划包
版本：20261001-r1｜日期：2026-10-01（Asia/Tokyo）  
依据：所选 doforastra 工作区的实际读取，以及截至本轮的原始文献检索。

## 1. 一句话建议

**先修复现有证据与公平比较；保留 PushT 的 RC0 正向开发线索并做独立队列复验；CubePlace 先建立合格完整任务基线；之后只投资一个文献差异明确、预算有限、能够严格关闭的模型方法。**

不继续给旧 RC1 加 seed、加数据、换 lambda 求翻盘；不把“相对坐标”直接包装成新方法；不默认更换硬件或迁入大模型。

## 2. 两个主版本

| 用途 | 文件 | 内容 |
|---|---|---|
| **第一版：面向人的长远规划** | [02_LONG_TERM_STRATEGY.md](02_LONG_TERM_STRATEGY.md) | 项目目标、已有价值、投入顺序、分阶段路线、硬件约束、停止条件和成果化 |
| **第二版：面向 AI Agent 的执行计划** | [03_AGENT_EXECUTION_PLAN.md](03_AGENT_EXECUTION_PLAN.md) | A00–A09 的离线开发任务，B/C/M条件研究阶段，依赖、输入、产物、验收与权限边界 |

人先读 01→02；本地 Agent 先读 00→01→03→04→06，再使用07。两份主计划互相兼容，不是两个相互竞争的研究方向。

## 3. 审计与实施附件

| 文件 | 作用 |
|---|---|
| [01_PROJECT_AUDIT.md](01_PROJECT_AUDIT.md) | 当前进度、结果重算、14项实现/交付问题及证据等级 |
| [04_ACCEPTANCE_AND_PROTOCOL_SPEC.md](04_ACCEPTANCE_AND_PROTOCOL_SPEC.md) | 数据/状态schema、数学定义、统计单位、测试矩阵、三项条件研究提案 |
| [05_RESEARCH_REVIEW.md](05_RESEARCH_REVIEW.md) | 10项原始资料、2026年近期工作与本地路线的差异 |
| [06_READING_COVERAGE_AND_SOURCES.md](06_READING_COVERAGE_AND_SOURCES.md) | 实际阅读范围、W来源编号、尚未核验的边界 |
| [07_NEXT_AGENT_PROMPT.md](07_NEXT_AGENT_PROMPT.md) | 可直接交给本地 Agent 的第一工作包指令 |
| [ARITHMETIC_CHECK.json](ARITHMETIC_CHECK.json) | 从已读聚合值转录重算的RC0/RC1关键数值 |
| [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json) | 包内内容文件的大小和SHA256 |
| [PACKAGE_QA.json](PACKAGE_QA.json) | 文档链接、编码、引用编号和算术的包级检查结果 |

## 4. 已核查结果的摘要

RC0 的 shifted 平均增益为 +9.0969 pp，home 平均 +3.0816 pp；只有一个历史示范池和两个优化种子，属于开发信号。[W05]

C01 决策记录为完整任务0/200，维持该支持量方案关闭。[W27]

RC1 主空间条件表合计：BC 34/493，uniform 0/500，weighted 0/500；计划1500、已观察1493，缺7次。weighted 对 BC 的观察 shifted 差为−7.25 pp，对 uniform 为0。代码层面采样不同，不能把现有BC对比当作纯粹的一致性损失消融。[W07、W11–W13、W23]

这些计数中，已读聚合表的算术经过本包复算；并没有在本轮重新校验全部原始轨迹。新原始证据如果推翻聚合值，后续Agent必须修订结论，而不是维护本包数字。

## 5. 本轮实际完成与未完成

已完成：工作区连接验证；34个关键文件全文阅读和1个文件局部阅读；若干目录清点；关键代码与结果交叉核对；定向文献检索；8份Markdown计划/附件和包级算术校验。

未完成：全仓所有代码与所有历史计划逐文件语义审阅；全部轨迹与source archive字节校验；本机测试、训练、闭环评测或硬件实时测量。附件06逐项列明，不以“完整规划”冒充“全部工程与研究已经执行”。

## 6. 文件放置与执行授权

本轮 doforastra 提供的是读取/查询能力，没有用户机器上的写文件接口。因此这些文件已生成在会话下载区，**尚未写入 Windows 工作区**，也未改动原代码/报告。

建议由本地 Agent 或用户将本包放入新的：
`plans/20261001_evidence_repair_and_research/`。
不要直接覆盖旧计划。新审计结果放入独立 revision 目录，旧记录保持不可变。

本包本身不是发车授权。初次实施以 A00–A09 的离线审计和CPU开发为止。B/C/M中的学生数、评测量、预算、阈值均是清楚标记的新提案；冻结、数据准入、资源报价和用户授权缺一不可。计划中拟新增的CLI和模块不等于现在已经存在。

## 7. 第一工作包的最小成功条件

下一位 Agent 应交付：正确的RC1修订账本；完整的代码/计划阅读清单与例外；可复现的共同采样与动作语义测试；不把未完成当完成的状态传播；受保护文件不变；软件ready与科研未确认分别报告。

在此之后再决定哪一笔研究预算有充分理由投入。负结果可被正确完成；不能要求Agent无限扩展直到得到想要的正结果。

## 8. 执行结果（2026-10-02T03:00Z，B/C/M 三段已跑完）

用户于 2026-10-01T08:58Z 授权"依照计划书跑 s1 到 s3，自动分析、自动规划、自动续跑"，并于 22:16Z 开启自动发车。
阶段映射：S1=§12（B00/B01）、S2=§13（C00/C01）、S3=§14（M00/M01）。三段的终态与证据：

| 阶段 | 终态 | 数字与盘上出处 |
| --- | --- | --- |
| §12 | `POSITIVE_DEV_REPLICATION` | dG +6.25 pp、dH +1.00 pp；40/40 gate；台账 7.104 h / 15 h；`runs/l1_rc0_replication_v2_ef603edb6933/ANALYSIS.json` |
| §13 | `BASELINE_NOT_QUALIFIED_CLOSE_VERSION`（`scientific_status=NEGATIVE_VALID`） | 候选 0.0 pp vs 对照 0.0 pp，门槛 ≥10/50 且 +10.0 pp；200/200 次评测合格；池 48/48 家族不相交；GPU 记账 3618.9 s / 2.0 h；`extensions/manipulation_lab/reports/c_base_competence_v2_20261001/S2_DECISION.json` |
| §14 | `METHOD_NOT_ADMITTED` | M00 书面差异审查 `NOT_DISTINCT_CLASSIFY_AS_BASELINE`，在支付配对采集预算**之前**判定；`reports/l1_m00_admission_20261001/M00_LICENSING.json` |

本包 §5 所列"未完成：本机测试、训练、闭环评测"到 2026-10-02 已由上述运行部分兑现：CPU 测试 159+96 绿，
两段 GPU 战役（8 训练 + 40 评测格 + 4 训练 + 200 次闭环评测）真实完成，无一次是模拟。

执行期间发现并修复的是**量具**而不是结论：S1 分析器在写盘前 TypeError、恢复时漏起自动分析 watcher、
`freeze↔load_frozen` 两种 digest 口径互斥、S2 池检查拿 payload 摘要比文件字节摘要、seed 洁净门认不出
本战役自写的 `.json.seed` 标记、初始化证据从**训练后末步**checkpoint 读取（对任何训过的模型都不可能等于
预训练参考值）。修复后 S2 在未重训的前提下拿到真判定：两个 PRETRAINED 臂 `step_000000` 的 conv1 恰为参考值
`3b3965901bdef70e`，两个 RANDOM 臂互不相同且不等参考——单因子确实生效。

尚未做（不属于本次授权范围）：§15 M02 功效设计与 §16 M04 交付；§15 M03 独立确认在 M01 未获开发信号的前提下
不应发车。遗留待查一项：§13 的负结果建立在两臂 200 次全 0 成功之上；历史 8 次 home 闭环评测（C01 四次、
D1 五次）也仅 0 或 1 次成功，因此这更像"该配方/门槛组合下任务不可达"，但**未**用受控对照验证过可达性。

命名消歧：本包的阶段编号 S1/S2/S3 指 §12/§13/§14；`plans/RESEARCH_TRACKS.json` 里的轨道 "S1" 指 2026-09-22
已完成的短程论文轨，两者无关。

