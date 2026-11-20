# C4 修复与重跑打包交付（`_002` 发车与外部中断、`_003` 就绪）

日期：2026-09-25（晨）。状态：**`_003` 阶梯已打包并通过冻结校验，未发车——资源门报告 GPU 非空闲（N9 正式 campaign 占用），等待窗口**。协议：同目录 [METHODS.md](METHODS.md)（含 `_001` 附录 A 的工程修复、`_002` 附录 B 的外部中断记录）。

## 用户发车经历还原（为什么"点了 BAT 没反应"）

- `_001`（00:30 用户点击 BAT 发车）：训练阶段按 runner 设计把全部 stdout 重定向进内存（`redirect_stdout(io.StringIO())`），每臂约 7 分钟控制台完全静默——用户看到"没反应"。dose-4 训练实际完整完成（1000/1000、预算合规），00:38–00:39 评估阶段开始打印后用户看到"又跑起来了"；随后 runner 在 `compare()` 三参数调用上 `TypeError` 崩溃（`evaluation.compare` 只收两参数）， dose-8/12 未运行。
- 复盘另发现第二处缺陷：`_001` 的"训练前基线"误建在训练后 checkpoint（`step_001000`）上，配对比较空洞；且剂量哈希进入训练身份后，共享基线与 `compare()` 的配对身份合同跨臂必然冲突。修复 = 每臂各自的 `step_000000` 训练前评估（同 seed ⇒ 同初始化）+ `compare()` 两参数调用后单独落盘配对文件。
- `_002`（修复后身份，00:57 发车）：dose-4 训练至 170/1000、活跃 193 秒时，宿主会话于约 01:00 被外部中断，worker 随之死亡。无 STOP、无崩溃栈、无预算违规——非实验缺陷。现场保留于 `.runtime/training/c4_dose_004_20260925_002/`，其死锁（pid 已核实不存在）归档至该 run 的 `recovery_archive/`，另见 [INTERRUPTION_RECORD](../../.runtime/training/c4_dose_004_20260925_002/recovery_archive/INTERRUPTION_RECORD.md)。该时段实测约 1.15 秒/更新（`_001` 约 0.36），与 GPU 被外部 CUDA 进程共享一致。

## 交付内容

1. **runner 修复**（`scripts/run_dose_matrix.py`）：compare 两参数 + 配对文件单独落盘；每臂训练前基线用 `step_000000`；身份后缀参数化（`--suffix`）；臂级心跳打印（训练静默期间臂边界可见，回应"没反应"的体验）。
2. **发车门补全**（`src/manipulation_lab/c4_dose.py`）：`run_ladder` 现在先过 `preflight(render=True, scope="manipulation_lab")`——GPU 利用率非 0 或存在任何其他 compute 进程一律拒绝（`_001` 时段 GPU 被 N9 相关进程共享而未被拦截的缺口已关闭）。
3. **`_003` 冻结身份**：`configs/c4_dose_freeze_20260925_003.json`（41 个钉定输入：配方、三个 manifest、runner、全部 src、launcher、数据 bundle、估计器门 FAIL 守卫、协议）。`validate_freeze` 实测 PASS。三臂 dose-4/8/12 将以 `20260925_003` 后缀全新运行，与 `_001`/`_002` 身份不冲突、不复用。
4. **`_001` dose-4 教师帧 dx 门测量（CPU，只读）**：对其完整训练的 checkpoint 补测，写入 `experiment_001/teacher_diagnostic_dose_004/`。**validation 分区（policy_clipped）**：dx `moving_amplitude_ratio` = **0.0054**（门 ≥0.25，差约 46×）、dx `moving_mae` = **0.9184**（门 ≤0.75）、dy 幅度比 0.0041、dx 符号准确率 0.276。即：4 条剂量在 1000 更新下两项预注册 dx 门条件均决定性失败。这是真实测量证据，不是 `_003` 的官方阶梯结论；dose-8/12 是否过门仍需 `_003` 运行回答。
5. **R3 全套实现与测试**（独立交付，见 `plans/20260924_command_target_contract/R3_OBJECT_REFERENCE_PLAN.md`）：`goal_object_position_v1` 契约（状态 6→10 维）、`r3_pilot.py`、路由（`r3-pilot`/`r3-report`）、`Start_C3_R3_Contract.bat`、冻结脚本参数化；新增 6 项测试全过，`test-learning` 套件 58 项全绿。

## 当前状态与精确重入

- **WAITING_FOR_GPU_WINDOW**：资源门拒绝原因 = GPU 非空闲（N9 正式空间评估 `runs/n9_spatial_response_5703c375964a` 的 worker 正在使用）。按纪律不暂停、不 kill N9。
- **重入（GPU 空闲后）**：双击 `extensions/manipulation_lab/Start_C4_Dose_Matrix.bat`（或 `run.ps1 c4-dose --launch`）。资源门通过后三臂串行约 30–40 分钟，臂边界有心跳打印；完成后自动写 `DOSE_00N.json` / `PAIRED_HOME_dose_00N.json` / `DOSE_LADDER.json`。
- 之后按预注册判据对每臂跑 `scripts/diagnose_policy_20260923.py`（CPU），形成阶梯结论；再依结论执行 R3（冻结 + `Start_C3_R3_Contract.bat`）或 C6 单因素臂。C5 矩阵与 C7 确认按计划规则继续以 home 信号为前置。
- 本次会话内已验证：冻结校验、compare 机制在真实评估对上的运行、`step_000000` 身份完整性、CPU 诊断链路。未验证：`_003` 三臂的实际训练与评估（等 GPU）、R3 的实际训练。

## 限制

`_001` dose-4 的 dx 测量基于其训练身份（基线标签缺陷不影响教师帧测量本身，但该臂的配对证据仍以 `_003` 重跑为准）；单 seed、复用数据与 seed；阶梯是开发探针，不是独立确认。
