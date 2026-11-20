# AB-A / AB-B 证据索引与主张边界

版本：v1.0｜日期：2026-11-12

本索引用于把规划书中的结论绑定到当前项目已有的原始报告、closeout、handoff 和 novelty review。它是证据导航，不替代这些原始文件；原始文件中的 archive/hash、journal 和完整失败分母优先级最高。

## 1. 当前项目总状态

| 主题 | 权威位置 | 当前可主张 | 当前不可主张 |
|---|---|---|---|
| 已关闭的 ACT 线 | `.ops/PROJECT.md`；ACT382 final ledger | 已完成描述性比较、失败与资源成本审计；当前不需要重新启动 ACT 计算 | 不能把描述性比较写成新的训练方法或因果机制 |
| 当前长期主线 | `.ops/PROJECT.md`；`plans/20261107_ab_research_v1/` | AB-A、AB-B 作为两个独立长期研究支线继续推进 | 不能把 `plans/20260922_alternative_research/` 的 ALT-A/ALT-B 当成当前主线 |
| 共同门控 | `plans/20261107_ab_research_v1/shared/COORDINATION.md`；`shared/EVIDENCE_AND_LITERATURE.md` | 新合同、独立确认、失败完整保留、停止规则 | 不能在旧合同内热改或通过结果驱动补采挽救结论 |

## 2. AB-A 证据链

| 阶段 | 证据位置 | 结论 | 证据等级 |
|---|---|---|---|
| A01 候选定义 | A 线 novelty review 与 `NOVELTY_MATRIX.md` | A-CPR 是 distinct testable candidate | 候选定义，不是方法证明 |
| A02 工程资格 | A02 restore/processor/RNG/shadow/STOP 记录 | 恢复、处理器、随机流和 shadow 语义可审计 | 工程证据，不是科学收益 |
| A03 机制矩阵 | `.runtime/ab_a_native_env/reports/ab_a/A03/full_matrix_001/A03_REPORT.md`；`MECHANISM_SHARD_004_ACCEPTANCE.json`；`MOTION_SUMMARY_FULL.json` | 288/288 完成；H6 有 23 次 rescue、1 次 H1-only loss；discordance 首次出现在 control 1；H6-shadow 相等 | 描述性必要信号；混合了 replacement、motion scale、chunk、query schedule 和闭环累积 |
| A04 局部干预 | `.runtime/ab_a_native_env/reports/ab_a/A04/A04_CLOSEOUT_001.json`；`formal_002/A04_REPORT.md`；`A04_NEXT_DIRECTION_MEMO_001.md` | 26 ties、2 CONTINUE-positive、2 REPLACE-positive、2 missing；两个 seed 都没有超过 zero predictor | `A04_INCONCLUSIVE_CLOSED_AT_THIS_VERSION`；局部单动作 estimand，不等于完整计划价值 |
| A05–A07 | A04 closeout、A handoff | 当前版本关闭，不自动续跑 | 不得写成 A-CPR 已训练成功 |

### A 线结论门

A 线只有在新的 full-prefix estimand 满足以下条件后，才允许形成正向方法论文主张：

1. 同一 restored state、同一 query clock、同一 deadline 下，完整 new prefix 与完整 old tail 存在可重复的 non-zero variation；
2. root-level held-out 预测超过 zero predictor；
3. 增益不能由 query count、动作幅度、简单平滑、RDE/PACE 或首动作效应解释；
4. 新 roots、至少三个 predictor seed，并尽可能有第二个基础策略得到独立确认。

## 3. AB-B 证据链

| 阶段 | 证据位置 | 结论 | 证据等级 |
|---|---|---|---|
| B01 工程资格 | `.runtime/ops_ab_b/reports/ab_b/B01/GRAPH_MESA_ACCEPTANCE_001.json` | 当前 graph/Mesa runtime 资格通过；历史 CPU/archive CUDA mismatch 保留 | 工程资格，不是训练收益 |
| B02a | `.runtime/ops_ab_b_bottleneck/reports/ab_b/B02a/GRAPH_FINAL_CLOSEOUT.md` | 24 对中 teacher 18/24、FTE 13/24；teacher action envelope refusal 导致 INCONCLUSIVE | 不能把该结果当作 B 方法胜负 |
| B02b 主报告 | `.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/COMPLETE_REPORT_001.md`；`FULL_MATRIX_001.json` | 120 endpoints；FTE256 15/40、FTE384 14/40、FTE256-V 15/40；NO_DIRECTIONAL_DEVELOPMENT_SIGNAL | 关闭具体 width/visual 配方，不等于排除 dose/coverage/representation |
| B02b 独立 addendum | `.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/INDEPENDENT_FINAL_FORMAL_ADDENDUM.md`；`OPS_HANDOFF_012.json` | 20 roots 被多个 endpoint 复用；失败、refusal 和资源成本均保留 | 不能把 40 endpoint 称为 40 个独立根 |
| B 文献与新颖性 | `plans/20261107_ab_research_v1/shared/EVIDENCE_AND_LITERATURE.md` | ETCD 仍是 candidate；必须比较 BC/FTE、KD、student-state/on-policy KD、recovery KD、reweight、anchor、OneDP、Consistency Policy、TILDE、RE-0、Critical Interval MSE、DAgger 等 | 不能用 frozen encoder、smaller head、reweighting 单独包装成新方法 |

### B 线结论门

B 线只有在 supervision-adequacy 审计确定“目标本身”是瓶颈，并且在同数据、同接口、同资源和新 roots 上超过最强基线时，才允许写正向方法论文。若审计显示主要是剂量、覆盖或 out-of-support，论文必须收窄为瓶颈诊断或负结果。

## 4. 规划包文件

- 用户版总览：`README.md`
- A 用户版：`AB_A_HUMAN_PLAN.md`
- A 执行 AI 版：`AB_A_EXECUTOR_PLAN.md`
- B 用户版：`AB_B_HUMAN_PLAN.md`
- B 执行 AI 版：`AB_B_EXECUTOR_PLAN.md`

## 5. 执行纪律

本次只完成证据整理和新合同规划，没有启动训练、教师查询、rollout、GPU 计算、provider mutation 或论文提交。任何新实验都必须先生成新 contract、estimand、预算、STOP/resume 语义和输出 manifest，并通过对应的独立确认门。
