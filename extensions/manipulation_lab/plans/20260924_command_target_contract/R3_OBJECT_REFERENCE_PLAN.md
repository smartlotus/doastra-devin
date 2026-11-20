# R3 物体侧参照合同：预注册计划

日期：2026-09-25。状态：**实现与测试完成；冻结未生成、未发车**（排在 C4 `_003` 阶梯之后，需空闲 GPU 窗口与用户点击 `Start_C3_R3_Contract.bat` 或明确指令）。上级计划：`plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md` §3（"当前解释收敛到物体侧"）。

## 假设与单因素

- **背景**：H1（标签稀疏，C3 试点否定）、H3（chunk 平均，P2 否定）、H2（输入缺目标参照，R2 否定）均已阴性。C3 试点与 R2 一致显示 validation dx 预测幅度仅为目标的约 0.2%–0.5%，而 dy 略有恢复。解释收敛到物体侧：dy 是近乎常量的偏置（bias 即可拟合），dx 是有符号差、必须定位立方体，而立方体只存在于像素中、小且易被手臂遮挡。
- **R3 假设**：若把物体平面位置与目标位置一起显式加宽进 `observation.state`，策略不再需要从像素定位立方体，dx 幅度将恢复到门以上。
- **单因素**：相对 R2 唯一变化 = 在 R2 的 goal 通道（`goal_position_v1`）之上**追加**物体平面位置通道。新契约 `goal_object_position_v1`：形状 (4,) = `[goal_x, goal_y, object_x, object_y]`，拼入 `observation.state` 偏移 6（状态向量 6→10 维），同一 `simulator_geometry` 访问方式（bundle episode 的 `initial_goal[:2]` / `initial_object[:2]`，即 env `body_pos`），场景派生归一化常量（goal: center (0.23,0.005) scale (0.06,0.085)；object: center (0.24,0.0) scale (0.06,0.085)），无数据依赖统计、无分区泄漏。

## 不变量（与 C3 试点/R2 完全一致）

| 项 | 取值 |
|---|---|
| 数据 | `datasets/c3_x_offset_20260924_001`（不新采集；bundle 哈希钉定） |
| 配方 | R2 相同（1000 更新、dim 128、2 层、batch 4、chunk 16、action_steps 4、lr 1e-4、uniform 采样） |
| seed | 训练 875201、采样 875202、home 875300–875303（全部复用） |
| 阶段 | operator 四阶段 train → baseline（step_000000 训练前评估）→ evaluate → compare；无空间阶段 |

架构守卫：`tests_learning/test_task_reference_r3.py::test_channel_actually_changes_the_policy_architecture`（状态 (10,)，参数量与 plain/goal-only 均不同）——防止 R1 式"通道被静默忽略"空转。

## 预注册判据（不许看结果再改；与试点/R2 相同）

1. validation dx 归一化运动误差 ≤ 0.75；
2. validation dx 预测幅度/目标 ≥ 0.25；
3. 四个 home reset ≥ 1 成功。

两个预注册开发信号 `dx_signal` 与 `home_signal` 按试点口径判定。测量用 `scripts/diagnose_policy_20260923.py`（CPU）对最终 checkpoint 测教师帧（test 分区不读）。

## 解释规则（预先固定）

- 两信号 true：假设"物体侧不可观测性是 dx 失效主因"在该剂量下成立到开发证据级；下一步按计划是 C3 home 出口复核与多种子确认设计（用 `confirmation_stats.minimum_detectable_effect` 预排规模）。不宣称泛化或学生会。
- dx_signal true 而 home_signal false：进入抓取/搬运/释放阶段分解（C3 阶段诊断），不把教师帧改善称作学生学会。
- dx_signal 仍 false：物体侧参照假设被否定（第 4 个阴性假设）；剩余假设进入 C4 剂量结论与 C6 配方因素，不在旧合同上继续加通道。
- 单 seed 负结果同样不能证明假设错误，只记录"该剂量、该 seed 下未达门"。

## 产物与身份

- 冻结：`scripts/freeze_contract_identity.py --plan configs/c3_r3_plan_20260925_001.json --freeze configs/c3_r3_freeze_20260925_001.json --schema c3-r3-contract-freeze-v1 --launcher Start_C3_R3_Contract.bat --estimator-gate reports/r1_contract_20260924/estimator_001/ESTIMATOR_GATE.json --stages train,baseline,evaluate,compare`（在发车前生成）。
- 运行：`.runtime/training/c3_r3_20260925_001`、`.runtime/evaluation/c3_r3_baseline_20260925_001`、`.runtime/evaluation/c3_r3_home_20260925_001`。
- 报告：`reports/r3_contract_20260925/experiment_001/`（HOME_STAGE_REPORT.json、PAIRED_HOME.json、teacher-frame 诊断、DELIVERY.md）。
- 控制台：`Start_C3_R3_Contract.bat` → `r3-pilot`（P/R/Q；无 --launch 时不自动发车）。

## 边界

development_only 目的、1000 更新上限；单 seed、复用数据；不是独立确认；不修改成功定义、不在旧 bundle 插真值；GPU 需空闲窗口（资源门 `manipulation_lab` scope 仲裁，与 N9 正式 campaign 串行）。
