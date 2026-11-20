# 交付记录（DELIVERY）

日期：2026-09-26  
任务：执行 `plans/20260926_h8_adjudication/NEXT_EXECUTION_PLAN.md` 的 P0–P3（全部离线开发，无训练/无发车）  
性质：对 20260925 会话 H8 实验的科学裁定、报告器修复与失败定位；历史文件未改写

## 1. 实际 diff（本任务新增/修改）

**新增：**
- `src/manipulation_lab/adjudication.py` — 裁定纯函数（窗口重算、筛选判定、事件合并、主门判定、状态机）
- `tests_learning/test_h8_adjudication.py` — 19 项合成夹具测试
- `scripts/reconcile_h8_adjudication.py` — 只读对账 CLI（raw 工件 → ledger/裁定包）
- `scripts/reconstruct_h8_closed_loop.py` — 闭环事件重建（原任务规格门）
- `reports/h8_adjudication_20260926/adj_001/` — 本目录全部交付物
- `plans/20260926_h8_adjudication/` — 计划书本身（他人创建，随提交入库）

**修改：**
- `tests/test_r1_pilot.py` / `tests/test_r2_pilot.py` — ALLOWED_DRIFT 增补 `runtime.py`（合法冻结后演进）
- 无 src 运行路径行为变更（adjudication.py 为新增纯函数模块；runtime.py 的 is_observer 改动属上一交付）

**明确不碰（按计划 §1）：** `learning/doastra-field-guide.html`（他人修改）、N9 未跟踪产物、N9 状态、doastra、lerobot。

## 2. 测试命令与结果

| 命令 | 结果 |
|---|---|
| `.venv-train/Scripts/python.exe -B -m pytest tests_learning/test_h8_adjudication.py -q` | **19 passed** |
| `.venv-train/Scripts/python.exe -B -m pytest tests_learning/ -q` | **80 passed, 5 subtests** |
| `.venv-train/Scripts/python.exe -B -m unittest discover -s tests` | **OK（144）**（r1/r2 白名单增补后）|
| `python -B scripts/reconcile_h8_adjudication.py` | 产出 ledger + adjudication（真实数据）|
| `python -B scripts/reconstruct_h8_closed_loop.py` | 产出 CLOSED_LOOP_EVENTS.csv（8/8 轨迹重建）|

## 3. 真实运行 / 仅计划的区分

**真的运行了**：对账与重建两个只读脚本（CPU）；裁定模块测试。
**没有运行**：任何训练、任何评估 rollout、任何模型推理、test 分区重读、N9 操作、发车。

## 4. 运行与输入身份

- 被裁定 run：`runs/training/m1_rst_seed{879201,879211,879221,879231,879241,879251}_20260925_001`
- 数据集：`datasets/m1_research_20260925_001`（hash 已入 ledger）
- checkpoint 收据：879221/879251 的 step_001000/step_010000 sha256 全匹配
- 教师诊断：`reports/m1_transport_20260925/experiment_007/TEACHER_DIAG_seed{879221,879251}.json`（手工补跑来源已在 CLAIM_CORRECTIONS.md 更正四披露）

## 5. 技术 / 科学状态分离

- **技术状态**：ledger/裁定/重建脚本实现并通过测试；数据链完整可复算
- **科学状态**：`primary_endpoint_met = false`、`scientific_status = preregistered_target_not_met`（计划书裁定的原口径）；H8 两交付模型为条件通过，0/8 任务成功
- 旧 RESULT 的"主门通过/L1-C 达成/5-5判别"表述**已由 CLAIM_CORRECTIONS.md 正式更正**，历史文件未改写

## 6. 下一条精确操作及前提

1. 阅读 `NEXT_EXPERIMENT_PROPOSAL.md`（A1 放置末段收敛臂）→ 冻结 SPEC（清单构造规则）→ 用户发车授权 → 执行（GPU ~1h）
2. 若选选项 B（策略级验证）：先补审计样本预注册
3. PushT P0：独立会话窗口执行 N9 恢复（本支线不触碰）

## 7. Git/备份状态

提交与本交付对应（见 DELIVERY 后的 git log 记录）；推送至 `origin/codex/manipulation-sampling-execution`；未合并主线、未公开发布。远端 SHA 以推送回执为准。
