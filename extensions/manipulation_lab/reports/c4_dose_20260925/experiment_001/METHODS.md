# C4 嵌套剂量阶梯：协议（预注册，先于结果写定）

日期：2026-09-25。对应计划：`plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md` §4 C4 行与 C2 决策表（H1/H2/H3 全部阴性后的剂量线）。本文在发车前写定；若结果与判据冲突，以判据为准。

## 为什么是剂量，以及为什么这样做

H1（标签稀疏）、H2（输入合同缺参照）、H3（chunk 平均）都在同一剂量（12 条 train episode、1000 更新、单 seed）下被否定。计划规则要求下一步换一个**不同的科学因素**。剂量是其中最直接的一个：同一队列、同一模型/优化器/seed/home reset，只改优化器看到的示范条数。

**不新采集**：直接在同一冻结队列 `datasets/c3_x_offset_20260924_001`（train 12 条）上做**嵌套前缀**剂量 4 / 8 / 12，选择规则冻结为“bundle train 顺序的前 N 条”。优点：零采集、数据/split/质量门全部沿用已哈希的 bundle，臂与臂之间只有 dose 一个因素。

**已知代价（必须随结果报告）**：更新数固定 1000，所以剂量与**优化曝光**（看到的梯度步数×批量）部分纠缠；本阶梯回答“在该配方下，更少的示范是否更差/更多是否更好”，不能把差异单独归因于示范数量。等曝光对照留作后续身份。

## 臂与不变量

| 项 | 取值 |
|---|---|
| 数据 | `datasets/c3_x_offset_20260924_001`（bundle 文件哈希 `002b80a3c7…`，train 12/validation 4/test 4） |
| 剂量 | 4 / 8 / 12 条 train episode（嵌套前缀，manifest 见 `datasets/c3_x_offset_20260924_001/dose/`） |
| 配方 | 与 R2 相同（含 `task_reference=goal_position_v1`、1000 更新、`dim_model=128`、`encoder_layers=2`、batch 4、chunk 16、action_steps 4、lr 1e-4） |
| seed | 训练 875201、采样 875202（复用，锚定与 R2 的单因素比较） |
| home reset | 875300–875303（复用） |
| 基线 | 共享一次**训练前**策略评估（同 seed+同架构 ⇒ 同初始化，故一份基线即可） |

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

`reports/c4_dose_20260925/experiment_001/`：`DOSE_LADDER.json`（汇总）、`DOSE_00N.json`（每臂）、`PAIRED_HOME_dose_00N.json`、`teacher_diagnostic_dose_00N/`（每臂教师帧）、`DELIVERY.md`（结论）。冻结身份 `configs/c4_dose_freeze_20260925_001.json`（34+ 输入：配方、manifest、runner、源码、launcher、数据集 bundle、估计器门 FAIL 守卫）。
