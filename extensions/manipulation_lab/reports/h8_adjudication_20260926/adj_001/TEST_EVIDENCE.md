# 测试证据（TEST EVIDENCE）

日期：2026-09-26  
范围：本轮新增的裁定模块与测试；未受影响的历史验证不重复重跑（按 doastra-research skill 的风险分级原则）

## 1. 新增测试

**`tests_learning/test_h8_adjudication.py`：19 项，全部通过（0.04s，纯合成夹具，无训练/IO）**

覆盖 20260926 对账计划 §4 要求的全部边界：

| 要求 | 对应测试 | 结果 |
|---|---|---|
| 2/2 不能过 3 目标 | `test_two_of_two_cannot_pass_a_three_target` | PASS（`primary_endpoint_met=false`，`preregistered_target_not_met`）|
| 3 齐备且全过才 PASS | `test_three_delivered_all_passing_validation_is_required` | PASS |
| test 过但 validation 不过仍失败 | `test_test_partition_pass_with_validation_failure_still_fails` | PASS |
| 缺分析 ≠ 科学失败 | `test_missing_analysis_is_pending_not_scientific_failure` | PASS（`pending_analysis`）|
| 重复事件不重复计数 | `test_identical_events_collapse_but_count_occurrences` | PASS |
| 技术退出 ≠ plateau | `test_technical_exit_is_never_plateau` + 预算超限=基础设施退出 | PASS |
| 窗口缺/重/越界/非有限拒绝 | 4 项窗口测试 | PASS |
| 池耗尽终态不扩容 | `test_pool_exhaustion_is_terminal_and_does_not_expand` | PASS |
| 恢复保持分母与成本 | `test_resume_keeps_denominators_and_costs` | PASS |
| 未知 schema 拒绝 | `test_unknown_schema_shape_is_rejected` | PASS |

## 2. 全量回归（实现后）

- `tests_learning/`：60 + 19 = 需重跑确认（见 DELIVERY.md 执行记录）
- `tests/`：144 项（裁定模块不触碰运行路径，预期无影响；DELIVERY.md 记录实际命令与结果）

## 3. 真实数据对账（P0 产物核验）

`scripts/reconcile_h8_adjudication.py`（只读）重算结果，输入 = 6 个 run 目录的 checkpoint/report/receipt + 两份决策日志 + 教师诊断 + episode receipts：

- 5 个已完成筛选的种子：窗口均值从 250 连续、唯一、有限 step 重算（`recomputed_250_steps`），与历史手算值逐一吻合（0.519/0.2978/0.4078/0.4737/0.3009）
- 879201：step_001000 不存在 → `window_recompute = unknown`（不凑值）
- checkpoint 收据 hash：879221/879251 的 step_001000 与 step_010000 全部匹配
- 教师诊断分区读取：validation/test 均从原始 JSON 提取，未重跑任何推理
- episode 口径：`recorded_lifted` 与重建抬升门 8/8 一致，`recorded_success` 8/8 = False 与稳定尾 0 一致

## 4. 局限

- 合成测试不覆盖真实 JSON 的 schema 漂移（真实对账以脚本直读，遇缺字段为 None/unknown）
- 879201 的反事实结局不可观测（910 updates，未达筛选点）
- 本轮未重新验收既有 TUI/暂停恢复能力（裁定模块为纯离线新增，未触碰运行路径）
