# 阅读覆盖、工作区来源与剩余不确定性
核查日期：2026-10-01｜此清单只记录本轮实际读取，不继承旧计划中的“已全部检查”声明。

## 1. 精确范围

本轮通过所选 doforastra 插件实际调用了 workspace_info、目录枚举、read_file、文本检索、git_status 和 test_status。完整读取 **34 个不同的关键文本文件**；另对 **1 个不同的大文件**进行了局部读取。因此，通过 read_file 全文或分段阅读的不同文件数为 **35**，其中不含仅列目录名称的文件。此外，最终关键字检索读取了另外2个校准/日志文件的匹配行，单列为 SEARCH，不当作全文阅读。

本轮没有逐一语义阅读整个仓库所有代码与历史计划，没有逐一读取全部二进制轨迹、checkpoint 或 source.zip，也没有运行本机测试、模拟器、训练、评测或字节级源码闭包校验。

用户希望全面理解项目；目前交付的是关键路径深入审计与有边界的规划。A01 专门要求补齐剩余第一方代码/计划的逐文件覆盖，任何后续声称“全仓库审完”都必须先给出真实分母和未读例外。这一限制不影响已直接读取的采样分歧、未完成 progress、任务/半径字段等具体发现。

## 2. 工作区与运行状态来源

**W01 — `workspace_info()`**：工作区 doastraforgpt，ID 422414d348a0，分支 codex/manipulation-sampling-execution，摘要 commit 44c7d9b2e，dirty=true。它证明连接器可读工作区，不证明全部运行均正常，也不证明 GPU 空闲。

**W37 — `git_status()` 与 `test_status()`**：没有 staged/conflict，存在已删 Pause_RC1_Pilot.bat 与多组 untracked 配置、日志、运行目录；ahead/behind=0 针对本地 upstream 引用。test_status 返回 available=false，消息 `No execution records yet for this workspace.`，即当前 harness 无记录，并非项目从未测试。

工具查询是当次观测。工作区可能在读取期间发生变化；本轮未取得全仓原子快照，不能把多个读取结果宣称为同一字节级冻结瞬间。A00 应先建立实施时的真实基线快照。

## 3. 已读文件及可定位引用

`FULL` 表示文件文本范围已读取；不表示程序被执行或其全部依赖、结论均已验证。`PARTIAL` 表示范围外内容仍未完整阅读。W 编号在本包其他文件中复用。

| 编号 | 路径 | 本轮读取范围 | 状态 |
|---|---|---|---|
| W02 | `AGENTS.md` | 1–61 | FULL |
| W03 | `plans/LATEST.md` | 1–74 | FULL |
| W04 | `plans/20260929_l1_model_research_master_plan/RESEARCH_PROGRAM.md` | 1–1123（分三段） | FULL |
| W05 | `reports/l1_model_master_20260929/m04_decision/DECISION.json` | 1–270 | FULL |
| W06 | `extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/RC1_PILOT_DECISION.json` | 1–126 | FULL |
| W07 | `extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/CONDITION_RATES.csv` | 1–61 | FULL |
| W08 | `extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/CLAIM_LEDGER.md` | 1–58 | FULL |
| W09 | `extensions/manipulation_lab/scripts/run_rc1_spatial_eval_20260930.py` | 1–141 | FULL |
| W10 | `extensions/manipulation_lab/scripts/run_rc1_pilot_20260930.py` | 1–489 | FULL |
| W11 | `extensions/manipulation_lab/src/manipulation_lab/rc1_pilot.py` | 1–1008（分段） | FULL |
| W12 | `extensions/manipulation_lab/src/manipulation_lab/learning.py` | 1–715（分段） | FULL |
| W13 | `extensions/manipulation_lab/src/manipulation_lab/dataset.py` | 1–58；570–832；另检索函数声明 | PARTIAL |
| W14 | `extensions/manipulation_lab/src/manipulation_lab/env.py` | 1–190 | FULL |
| W15 | `extensions/manipulation_lab/src/manipulation_lab/evaluation.py` | 1–266 | FULL |
| W16 | `extensions/manipulation_lab/src/manipulation_lab/runtime.py` | 1–225 | FULL |
| W17 | `extensions/manipulation_lab/src/manipulation_lab/storage.py` | 1–106 | FULL |
| W18 | `extensions/manipulation_lab/src/manipulation_lab/specs.py` | 1–87 | FULL |
| W19 | `research/generalization/rc1_consistency.py` | 1–184 | FULL |
| W20 | `reports/l1_model_master_20260929/m05_design/PAIR_VALIDITY_SPEC.json` | 1–47 | FULL |
| W21 | `extensions/manipulation_lab/reports/rc1_collection_freeze/RC1_PILOT_AUTHORIZATION.json` | 1–16 | FULL |
| W22 | `extensions/manipulation_lab/reports/rc1_collection_freeze/RC1_COLLECTION_FROZEN.json` | 1–22 | FULL |
| W23 | `extensions/manipulation_lab/runs/evaluation/rc1_pilot_bc_seed885002_qb_spatial_20260930_001/progress.json` | 1（单行 JSON） | FULL |
| W24 | `extensions/manipulation_lab/runs/evaluation/rc1_pilot_bc_seed885002_qb_spatial_20260930_001/manifest.json` | 1（单行 JSON，20,163 bytes） | FULL |
| W25 | `docs/HANDOFF_ENVIRONMENT.md` | 1–130 | FULL |
| W26 | `reports/n9_spatial_response_5703c375964a/final/FINAL_REPORT.md` | 1–94 | FULL |
| W27 | `extensions/manipulation_lab/reports/c01_support_freeze_20260930/C01_DECISION.json` | 1–67 | FULL |
| W28 | `research/generalization/ee_reference_rc0.py` | 1–390 | FULL |
| W29 | `research/generalization/rc0_protocol.py` | 1–425（分两段） | FULL |
| W30 | `extensions/manipulation_lab/tests/test_rc1_pilot.py` | 1–525 | FULL |
| W31 | `src/spatial/student_data.py` | 1–138 | FULL |
| W32 | `scripts/run.ps1` | 1–79 | FULL |
| W33 | `plans/PLAN_REGISTRY.md` | 1–76 | FULL |
| W34 | `README.md` | 1–94 | FULL |
| W35 | `docs/RESEARCH_TRACKS.md` | 1–41 | FULL |
| W36 | `reports/l1_model_master_20260929/m05_design/pilot/RC1_PILOT_PROTOCOL_DRAFT.json` | 1–64 | FULL |
| W38 | `extensions/manipulation_lab/reports/rc1_collection_freeze/lambda_calibration.json` | 检索匹配第34行：selected_lam=3.0 | SEARCH |
| W39 | `extensions/manipulation_lab/reports/rc1_collection_freeze/campaign_log.jsonl` | 检索匹配第7行：calibration_complete，selected_lam=3.0 | SEARCH |

路径均相对 `doastraforgpt` 工作区根。行号来自连接器当次返回；未来文件变更后应以函数名、当次快照与原始字节哈希辅助定位。本包不伪造工作区文件的 SHA256；下载包的 SHA256 仅用于校验本包自身。

## 4. 已完成的目录级清点

| 路径 | 实际枚举范围 | 返回条目 |
|---|---|---:|
| `.` | depth=2 | 648 |
| `extensions/manipulation_lab` | depth=3，分两页 | 1,410 |
| `research` | depth=4 | 45 |
| `reports/l1_model_master_20260929` | depth=3 | 26 |
| `src/spatial` | depth=2 | 19 |
| `plans/20260929_l1_model_research_master_plan` | 子目录枚举 | 已查看当前计划包结构 |

条目包含目录和生成产物，不等于源文件数。不同目录枚举可能重叠，不能把这些数字相加当仓库文件总数。W25 的 272 个 tracked Python 文件、约 74.4GB checkpoint 等属于 2026-09-28 的历史盘点，不能当成本轮的全仓分母。

## 5. 优先补齐的阅读与验证

第一优先级是本地运行关键闭包：`src/spatial/student_train.py`、`student_eval.py`、`backend.py`、`core.py`、`workflow.py`，RC0 实际 train/eval/operations driver，V3 训练合同、执行控制与 scoped statistics；lab dataset 未读的59–569行、runner/expert/ee_fk/budget/telemetry、相关 CLI。后续必须读取它们才能对全链给最终工程放行。

第二优先级是实际数据与授权闭包：所有 RC1 train/eval manifest、最终 checkpoint receipts、lambda/tau calibration、bundle family 分割、source.zip 和实际预算 ledger，以及是否存在覆盖后续空间评测的 amendment。旧授权文档已读，不等于所有后续动作范围都已验证。

第三优先级是所有其余第一方代码、测试与历史计划，特别是扩展级 LATEST、早期输入/command-target合同、文稿来源限制和完整 plan registry 关联。现有总计划可帮助定位，但不能代替原文件阅读。

以上是覆盖缺口，不表示这些文件不存在、不可访问或项目未实现。Agent 应枚举、阅读并据实更新本表，而不是按本包名称猜测内容。

## 6. 结论的确定性边界

**直接确认**：当前源代码中采样路径不同；当前 loss 没使用 padding mask；通用 helper 与 trainer reduction 有差别；实际抽查 progress 118/125 且预算耗尽；实际抽查 manifest 是 CubePlace、±10mm；goal reference 明写 simulator_geometry。

**聚合/报告级确认**：RC0 +9.0969/+3.0816pp；C01 0/200；N9 78/78、7800回合；RC1 条件表34/1493。这些文件本身已读，核心计数经过转录后算术核对，但本轮没有完整重验其全部 raw trace/checkpoint。

**尚需验证**：当前代码与某历史 run source.zip 是否逐字节一致；每个实际 RC1 run 的半径、训练完整性和校准 lambda 的实际绑定；家族跨 split 是否确实发生；本机 LeRobot 的 posterior/prior具体行为；600/845.735秒时间口径；全部历史授权 amendments；GPU/磁盘等当前可用资源。

**纯新提案**：本包 B/C/M 的新预算、规模、门槛、模块路径、测试和 CLI。不能引用它们证明“现有项目已具备这些实现”。

## 7. 外部检索的范围

外部技术依据汇总于 [05_RESEARCH_REVIEW.md](05_RESEARCH_REVIEW.md)。读取了论文 HTML/作者摘要和官方文档；没有以新闻摘要、商业宣传或论坛代替论文。EquiBot/Equivariant Diffusion Policy/UMI 在本轮主要读取摘要与出版/版本记录，因此对应评价限定于这些可见信息。

曾尝试读取精确 LeRobot v0.4.4 的外部代码 URL，未获得可用的该版本正文；已读当前官方文档不替代安装版本审计。A05 需要读取本机实际模块并核对哈希。

论文检索覆盖到 2026 年9月，但不声称所有2026相关研究都已穷尽，也不声称已复现任何外部论文的指标。

## 8. 本包的自检与非声明

`ARITHMETIC_CHECK.json` 是根据已读聚合数据转录后进行的计算核对，不是重新运行项目分析器产生的原始证据。

`PACKAGE_MANIFEST.json` 记录下载包内文件的大小与 SHA256。`PACKAGE_QA.json` 记录 UTF-8、内部文档链接、引用编号、基本结构与算术自检；它只检查本包，不代表项目测试通过。

所有生成文件均在本次会话下载区。所选插件没有写文件工具，因此本轮未写入用户 Windows 工作区，也未修改现有源文件、原报告或授权标记。
