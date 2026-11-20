# C4 嵌套剂量阶梯：协议（预注册，先于结果写定；修复重跑身份 _002）

日期：2026-09-25。对应计划：`plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md` §4 C4 行与 C2 决策表（H1/H2/H3 全部阴性后的剂量线）。本文在发车前写定；若结果与判据冲突，以判据为准。本文件是 `_001` 身份的修复重跑协议：科学问题、数据、配方、seed 与预注册判据全部不变，只有 runner 的两处工程缺陷被修复（见附录 A）。

## 为什么是剂量，以及为什么这样做

H1（标签稀疏）、H2（输入合同缺参照）、H3（chunk 平均）都在同一剂量（12 条 train episode、1000 更新、单 seed）下被否定。计划规则要求下一步换一个**不同的科学因素**。剂量是其中最直接的一个：同一队列、同一模型/优化器/seed/home reset，只改优化器看到的示范条数。

**不新采集**：直接在同一冻结队列 `datasets/c3_x_offset_20260924_001`（train 12 条）上做**嵌套前缀**剂量 4 / 8 / 12，选择规则冻结为“bundle train 顺序的前 N 条”，manifest 为 `configs/c4_dose_manifests_20260925_001/dose_00N.json`。优点：零采集、数据/split/质量门全部沿用已哈希的 bundle，臂与臂之间只有 dose 一个因素。

**已知代价（必须随结果报告）**：更新数固定 1000，所以剂量与**优化曝光**（看到的梯度步数×批量）部分纠缠；本阶梯回答“在该配方下，更少的示范是否更差/更多是否更好”，不能把差异单独归因于示范数量。等曝光对照留作后续身份。

## 臂与不变量

| 项 | 取值 |
|---|---|
| 数据 | `datasets/c3_x_offset_20260924_001`（bundle 文件哈希 `002b80a3c7…`，train 12/validation 4/test 4） |
| 剂量 | 4 / 8 / 12 条 train episode（嵌套前缀，manifest 见 `configs/c4_dose_manifests_20260925_001/`） |
| 配方 | 与 R2 相同（含 `task_reference=goal_position_v1`、1000 更新、`dim_model=128`、`encoder_layers=2`、batch 4、chunk 16、action_steps 4、lr 1e-4） |
| seed | 训练 875201、采样 875202（复用，锚定与 R2 的单因素比较） |
| home reset | 875300–875303（复用） |
| 基线 | 每臂各一次**训练前**策略评估（该臂 run 的 `step_000000` checkpoint；同 seed+同架构 ⇒ 各臂初始化相同，故等价于共享基线；改为每臂一份的原因见附录 A） |

每个臂只改 `train_episode_manifest`；`TrainSpec` 对该字段有 development_only 限制，manifest 只允许包含 train 成员，写一次，任何篡改都会被 `verify_dose_manifest` 拒绝。

## 预注册判据（不许看结果再改）

每臂沿用试点/R2 的门：
1. validation dx 归一化运动误差 ≤ 0.75；
2. validation dx 预测幅度/目标 ≥ 0.25；
3. 四个 home reset ≥ 1 成功。

阶梯判据（预先固定）：
- **剂量被牵连**：最高剂量（12）过 dx 门，而更低剂量不过；
- **剂量不是约束**：没有任何剂量过 dx 门（即便 home 或 L1 有随剂量改善）；
- **数据/队列问题**：出现技术失败、身份漂移或预算超标——保留现场，定位工程问题，不补跑。

禁止：不调阈值、不换 seed 挑最好、不改 manifest 选择规则、不把验证 L1 下降或教师帧数值称作学生学会、不把本阶梯任一小臂当作独立确认。dx 门用 `scripts/diagnose_policy_20260923.py` 对每臂 checkpoint 单独测量（test 分区不读）。

## 产物

`reports/c4_dose_20260925/experiment_002/`：`DOSE_LADDER.json`（汇总）、`DOSE_00N.json`（每臂）、`PAIRED_HOME_dose_00N.json`（每臂配对）、`teacher_diagnostic_dose_00N/`（每臂教师帧）、`DELIVERY.md`（结论）。冻结身份 `configs/c4_dose_freeze_20260925_002.json`（配方、manifest、runner、源码、launcher、数据集 bundle、估计器门 FAIL 守卫、本协议）。

## 附录 A：`_001` 身份的工程缺陷与修复记录（发车前写定）

`_001`（`configs/c4_dose_freeze_20260925_001.json`）于 2026-09-25 00:30 由用户点击 BAT 发车。dose-4 臂训练完整完成（1000/1000，活跃 394.2/600 秒，预算合规），baseline/home 评估各 4/4 完成（均 0 成功）；其后梯子在 `scripts/run_dose_matrix.py:69` 崩溃：`compare()` 被以 3 个参数调用，而 `evaluation.compare(before, after)` 只接受 2 个（`TypeError`），无任何臂报告或汇总写出。复盘另发现一处更早的设计缺陷：

1. **compare 参数不匹配（崩溃点）**：`PAIRED_HOME_dose_00N.json` 从未被写出。修复：`compare(baseline, home)` 后用 `write_json` 单独落盘配对文件。
2. **“训练前基线”建在了训练后 checkpoint 上**：`_001` 的 baseline 评估 manifest 记录的 checkpoint 是 `step_001000`（训练后），使 before/after 配对成为同一策略的自我比较。修复：每臂 baseline 显式评估该臂 run 的 `step_000000`（初始 checkpoint，真实存在且带完整身份）。
3. **共享基线与配对身份合同冲突**：C4 的修复本意之一是“剂量哈希进入训练身份”（`training_dose_manifest_sha256`），而评估 manifest 的 `training_identity` 取自 checkpoint 的训练身份、`compare()` 要求配对双方 `training_identity`/`spec` 一致——因此建在 dose-4 身份下的共享基线对 dose-8/12 的配对必然被拒绝。修复：改为**每臂各自的训练前评估**（同 seed ⇒ 初始化相同，科学上等价于共享基线；代价约每臂 1.5 分钟评估）。这是对 `_001` METHODS“共享一次基线”文字的显式偏差，原因如上。

**重跑决定与边界**：`_001` 现场原样保留（其 dose-4 训练 run、两个评估 run 与崩溃事实不删除、不复用、不覆盖），本 `_002` 身份在修复后的 runner 下完整重跑三臂。按 METHODS“技术失败→保留现场→定位工程问题”的规则，缺陷已定位并记录；重跑使用新身份而非修改旧 hash，与既有先例（“另建有说明的候选身份”）一致。dose-4 在 `_002` 下重训（同 seed、同数据、同配方），预计结果与 `_001` 一致或仅有 CUDA 非确定性级别的差异；两份证据都随 DELIVERY 报告。
