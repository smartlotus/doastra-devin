# Plan registry — 计划状态登记

更新：2026-10-01（午，登记 20261001 证据修复第一工作包；上一版 2026-09-28）。目的：一眼看清每个计划包是**已执行、已关闭、被取代、备而未发还是当前有效**，防止把"准备了"误读成"被授权"，也防止把历史计划当成当前任务。

规则：本登记只加状态，不改写任何历史计划；带日期目录是不可变快照，路径被证据链与哈希引用，不移动不合并。当前执行入口永远以 [`LATEST.md`](LATEST.md) 为准。

状态含义：`EXECUTED` 已执行完毕；`CLOSED` 明确关闭/退役；`SUPERSEDED` 被其他路线取代；`DEFERRED` 备而未发（准备完成但未被授权/未被排期）；`ACTIVE` 当前有效入口；`HISTORICAL` 历史快照仅作档案。

## 主线（PushT / 项目级，plans/）

| 计划包 | 状态 | 一句话结果 |
|---|---|---|
| 20261012_failure_recovery | EXECUTED / CLOSED（N32+N33） | N32 教师2/2与学生0/2，268/45动作恢复；N33 已执行 4×200 更新与12个已知状态继续回合，权威读数 `recovery_local_gain_not_established`，精确替换配方关闭。当前 N34 为独立、未发车的机制诊断草案。 |
| 20261012_coupled_transfer | EXECUTED / CLOSED（精确端点迁移版本） | 80/80 有效回合，控制 10/20、11/20；候选 11/20、10/20；配对 +5pp [−10,20]、−5pp [−25,15]，`transfer_not_established`。确认池未打开。NEXT_SELECTION/NEXT_RESEARCH_PLAN 是已完成离线准备，新诊断未执行。 |
| 20261012_coupled_learning | EXECUTED（局部学习信号） | 4×200 匹配更新、8 个已用状态继续回合；耦合状态两候选成功、两控制失败，旋转态四臂失败。局部能力不等于迁移或新方法支持。 |
| 20261007_teacher_anchored_recovery | ACTIVE（代码就绪 `CODE_READY_NOT_RUN`；GPU 阶段未授权未运行） | 教师锚定恢复周期：先同窗口部署误差诊断（旧BC/R-BC 三分支 BN/部署＋hook＋train/serve 对照），再用 28 条教师轨迹做 FTE-6 桥接（24/4 划分→特征缓存→两层256头 pilot/full＋常数基线→4 训练初态重放→闭环→20-reset dev），条件性在线原位纠偏；含 fte_chain 自动衔接（G1 拟合屏/G2 可执行性/G3 训练态能力三道门）、TUI 扩展与 per-stage BAT；pytest 100 项通过；入口见同目录 EXECUTION_AND_DELIVERY_20261007.md |
| 20261001_evidence_repair_and_research | EXECUTED（A00–A09 第一工作包，CPU/离线） | 事实修订＋实现合同＋验收：RC1 任务线实为 CubePlace、主矩阵 1,493/1,500（缺 7 仍为缺）、BC 34/493 两学生非零、weighted−BC primary −7.25 pp 且 weighted≡uniform 平局；采样与 λ 双重混淆已用 manifest 字段确证，关闭决定不变；父级不再把 partial 当完成、一致性项补齐 padding mask、共享可重放 schedule 与新 loss 合同落地；78/78 PASS、0 skip、受保护文件 changed=0；`SOFTWARE_ACCEPTED` 与 `RESEARCH_NOT_YET_CONFIRMED` 并存，B/C/M 仍 `DRAFT_NOT_RUN`＋需独立授权。证据：`reports/research_audit_20261001/rev_001/RELEASE_READINESS.json` |
| 20260915_next_stage | EXECUTED | 最早的"下一阶段"研究计划与证据采集，已消费 |
| 20260919_n6f_complete_n7_ready | EXECUTED | N6F 收尾、N7 启动任务，N7 已完成 |
| 20260919_post_n6f_handoff | EXECUTED | N6F 后交接，已消费 |
| 20260920_n7_complete_analysis_closure | EXECUTED | N7 分析收尾 |
| 20260920_n8_schedule_replication_review | EXECUTED | N8 日程复制审查 |
| 20260921_n8_complete_closure | EXECUTED | N8 完整收尾 |
| 20260921_n8_pause_power_interface | EXECUTED | 暂停/电量守护接口（守护进程与 STOP 约定的来源） |
| 20260921_n8b1000_complete | EXECUTED | N8B 1000 更新配方完成 |
| 20260921_n8b_three_pairs | EXECUTED | N8B 三对 4000u 配方（其检查点即 N9 的 Diffusion 教师） |
| 20260921_n9_spatial_design | EXECUTED | **N9 科学设计书**：78-cell 矩阵；N9 已 78/78 完成（见 findings） |
| 20260921_partial_executor_handoff | HISTORICAL | 部分执行交接快照 |
| 20260922_alternative_research | **CLOSED（未实施）** | 替代研究方向包：`DESIGN_ONLY_NOT_LAUNCHABLE`，仅做了只读资产盘点，研究实施从未启动 |
| 20260922_long_term_generalization | ACTIVE（纲领） | L1 长期泛化研究纲领：获取规则/队列/契约的离线准备；PILOT_DESIGN 仍为 design-only |
| 20260922_manipulation_extension | SUPERSEDED | 抓取放置扩展规划（CubeLift→CubePlace→StackTwo）；已被 CubePlace first-class 路线取代（文内 2026-09-24 修订声明） |
| 20260922_n9_delivery | EXECUTED | N9 交付与下一步，已消费 |
| 20260922_n9_interruption | EXECUTED | N9 中断事故记录与恢复验证（N9 最终完成） |
| 20260922_n9_prelaunch | EXECUTED | 发车前交接与恢复检查协议，已消费 |
| 20260922_next_stage | SUPERSEDED | 恢复探针 runbook：hardened 版 cell 内检查已在真实数据验证；N9 完结后该前置失效 |
| 20260922_project_assessment | EXECUTED | 阶段评估，已消费 |
| 20260922_web_research_handoff | EXECUTED | 网络调研交接（产出已在 webhelp） |
| 20260925_comprehensive_research_plan | SUPERSEDED | 综合 L1 计划，被 post_n9 与后续决策细化取代（保留中文执行摘要） |
| 20260927_post_n9 | PARTIAL / **P1、P2 DEFERRED** | 研究发现已消费；**P1 重复基准诊断：执行器/BAT/监控全部备好但从未发车（DEFERRED）；P2 选择试点：协议件备好、协调器未建（DEFERRED）；P3 未设计**。发车需用户明确指令，DEFERRED ≠ 授权 |
| 20260927_pairing_increment_execution | EXECUTED | 配对增量 CPU 分析：判定 **NO_MATERIAL_AGGREGATE_INTERVENTION**（d_raw=1、d_pairing=1.0 均低于 2 次尝试门槛；2/10 删除过筛）——该 CW/聚合/allocator 版本作为近期候选关闭。证据：`reports/l1_pairing_increment/`，状态：[EXECUTION_STATUS.md](20260927_pairing_increment_execution/EXECUTION_STATUS.md) |
| 20260927_web_research_handoff | EXECUTED | r5 调研交接，产出 r6 候选章程 |
| 20260928_next_candidate | EXECUTED | r6 候选选择：选中 ACT visual-shift 试点；明确"关闭的是配对候选，不是整个研究" |
| 20260928_visual_shift | **ACTIVE（已发车运行中）** | ACT 视觉平移增广试点（L1_VISUAL_SHIFT_PILOT_V1）：双臂 C/T 对照（各 5000u，seed 4401+），用户已发车；运行中有设计性计时前缀暂停（update 100 处），由其自身 operations 入口恢复；结果以 run 冻结合同为准 |
| 20260929_post_v3_d1 | EXECUTED | V3/D1 结果复核与下一步计划；产出 PushT 离线收尾、CubePlace 记账诊断和条件 Stage06 设计 |
| 20260929_d1_stage06 | EXECUTED | CubePlace 释放—撤退条件探针：注册读数 **分支 D（未决）**，阈值未回调；m1 test 示范已暴露入账 |
| 20260929_l1_model_research_master_plan | **ACTIVE（决策与开发合同）** | L1_MODEL_MASTER_20260929_V1_EVIDENCE_GATED：模型路线总计划，`NOT_A_LAUNCH_AUTHORIZATION`。M00/M01/M02 均 CPU 交付；RC0 `L1_RC0_FRAME_PILOT_V1`（digest12 `5ee35b01e37f`）**READY_FOR_AUTHORIZATION**，BAT 运营入口（Prepare/Prefix/Launch/Resume/Pause/Status）已就绪，Prepare 已冻结 `runs/l1_rc0_5ee35b01e37f/FREEZE.json`；发车需用户写入授权标记或明确指令；commit 禁令已解除（[AMENDMENT_20260930](20260929_l1_model_research_master_plan/AMENDMENT_20260930_COMMIT_BACKUP_LIFT.md)，远端备份已验证 ad0327966） |

## CubePlace 支线（extensions/manipulation_lab/plans/，15 个，另有本线自己的 LATEST.md）

| 计划包 | 状态 | 一句话 |
|---|---|---|
| 20260923_learning_repair | EXECUTED | 学习修复阶段 |
| 20260923_sampling_execution | EXECUTED | 采样执行对比（uniform vs motion_balanced） |
| 20260923_sampling_validation | EXECUTED | 采样验证 |
| 20260924_command_target_contract | EXECUTED | 命令目标契约 |
| 20260924_cubeplace_first_class | ACTIVE（纲领） | CubePlace 一等任务研究纲领（本线入口） |
| 20260924_integrated_next_stage | EXECUTED/SUPERSEDED | 整合下阶段，已被后续阶段取代 |
| 20260924_training_budget_audit | EXECUTED | 训练预算审计 |
| 20260925_c5_c7_development | EXECUTED | C5–C7 阶段开发（历史阶段之一） |
| 20260925_m1_phase_balanced | EXECUTED | M1 相位均衡采样训练（种子 876xxx 已运行） |
| 20260925_post_confirmation | EXECUTED/SUPERSEDED | 确认后阶段 |
| 20260926_h8_adjudication | EXECUTED | **H8 判定：主终点未达**（闭环 0/8），结论已记录 |
| 20260927_a1_placement | EXECUTED | A1 放置臂（有 RESULT/DECISION_LOG；深带成功画像来源之一） |
| 20260927_a2_placement | EXECUTED/CLOSED | A2 放置臂（历史阶段，见策略对比报告） |
| 20260927_strategy_comparison | EXECUTED | **策略对比**：S0/S1/S2 三臂——筛选=省钱不提升产出；边界带续跑 0/3 |
| 20260928_d1_deepline | **ACTIVE（备而未发）** | D1 深带画像批量确认：预注册+代码就绪，**等待用户点击 发车D1池1/池2.bat** |

| 20260930_c00_support_audit | EXECUTED | L1-C00 支持池资格审计：cohort_a 与任务/输入合同**兼容**、无等价已做实验（C4 用 c3_x_offset 血统）；C01 可提案，须满足五个绑定条件。证据：`extensions/manipulation_lab/reports/c00_support_audit_20260930/` |

| 20260930_c01_support_freeze | **EXECUTED（负结果，本版关闭）** | C-NOMINAL-SUPPORT-V1 已执行：4 学生 200 episodes，**0/200 完整成功**（200/200 收据哈希验证），0.706h/2h；冻结门两判据均未过 → `CLOSE_DATA_SUPPORT_ROUTE`，不授权空间 pilot。证据：`extensions/manipulation_lab/reports/c01_support_freeze_20260930/C01_DECISION.json` |

| 20261001_rc1_pilot | **EXECUTED（负结果，候选关闭）** | L1_RC1_LOCAL_CONSISTENCY_PILOT_V1：3 臂 × 2 种子 × 2 队列 12 学生全部训练至 step_005000；空间评测 12/12（1,500 episodes）。冻结门判据未过：**VALIDITY_WEIGHTED 0/600**，mean dG = −7.25pp vs BC（UNIFORM 同为 −7.25pp）→ `CLOSE_CANDIDATE_NEGATIVE_RESULT`。唯一有成功的模型是 BC 臂 bc_885001_qb（32/125，集中于 joint_x_−1）。证据：`extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/` |

## 备而未发清单（DEFERRED ≠ 授权）

1. **PushT P1 重复基准诊断**（480 回合，约 3.3h）——`research/generalization/repeatability.py`、`scripts/p1_repeat_eval.py`、五个 P1 BAT 全部就绪；发车 = 用户明确指令（发车 P1 诊断）。
2. **PushT P2 选择试点**（18 模型）——协议件与草稿配置就绪，端到端协调器按依赖链待 W3 统计设计冻结后另建。
3. **CubePlace D1 深带确认臂**（两池 × 6 候选）——预注册与代码就绪，发车 = 用户点击 BAT。
4. **PushT ACT 视觉平移试点**——已发车运行中（2026-09-28 用户发车；两臂 5000u，含设计性计时前缀暂停/恢复）。

以上任何一项都不会因为"代码准备好了"而自动获得授权。
