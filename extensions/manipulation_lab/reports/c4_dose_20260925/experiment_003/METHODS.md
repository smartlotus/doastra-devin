# C4 嵌套剂量阶梯：协议（预注册，先于结果写定；外部中断重跑身份 _003）

日期：2026-09-25。对应计划：`plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md` §4 C4 行与 C2 决策表（H1/H2/H3 全部阴性后的剂量线）。本文在发车前写定；若结果与判据冲突，以判据为准。本文件是 `_002` 身份的外部中断重跑协议：科学问题、数据、配方、seed、预注册判据与 `_001` 附录 A 的全部工程修复**完全不变**；`_002` 的死亡原因是一次与实验无关的外部会话中断（见附录 B）。

## 为什么是剂量，以及为什么这样做

H1（标签稀疏）、H2（输入合同缺参照）、H3（chunk 平均）都在同一剂量（12 条 train episode、1000 更新、单 seed）下被否定。计划规则要求下一步换一个**不同的科学因素**。剂量是其中最直接的一个：同一队列、同一模型/优化器/seed/home reset，只改优化器看到的示范条数。

**不新采集**：直接在同一冻结队列 `datasets/c3_x_offset_20260924_001`（train 12 条）上做**嵌套前缀**剂量 4 / 8 / 12，选择规则冻结为"bundle train 顺序的前 N 条"，manifest 为 `configs/c4_dose_manifests_20260925_001/dose_00N.json`。优点：零采集、数据/split/质量门全部沿用已哈希的 bundle，臂与臂之间只有 dose 一个因素。

**已知代价（必须随结果报告）**：更新数固定 1000，所以剂量与**优化曝光**（看到的梯度步数×批量）部分纠缠；本阶梯回答"在该配方下，更少的示范是否更差/更多是否更好"，不能把差异单独归因于示范数量。等曝光对照留作后续身份。

## 臂与不变量

| 项 | 取值 |
|---|---|
| 数据 | `datasets/c3_x_offset_20260924_001`（bundle 文件哈希 `002b80a3c7…`，train 12/validation 4/test 4） |
| 剂量 | 4 / 8 / 12 条 train episode（嵌套前缀，manifest 见 `configs/c4_dose_manifests_20260925_001/`） |
| 配方 | 与 R2 相同（含 `task_reference=goal_position_v1`、1000 更新、`dim_model=128`、`encoder_layers=2`、batch 4、chunk 16、action_steps 4、lr 1e-4） |
| seed | 训练 875201、采样 875202（复用，锚定与 R2 的单因素比较） |
| home reset | 875300–875303（复用） |
| 基线 | 每臂各一次**训练前**策略评估（该臂 run 的 `step_000000` checkpoint；同 seed+同架构 ⇒ 各臂初始化相同，故等价于共享基线；改为每臂一份的原因见 `_001` 协议附录 A） |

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

`reports/c4_dose_20260925/experiment_003/`：`DOSE_LADDER.json`（汇总）、`DOSE_00N.json`（每臂）、`PAIRED_HOME_dose_00N.json`（每臂配对）、`teacher_diagnostic_dose_00N/`（每臂教师帧）、`DELIVERY.md`（结论）。冻结身份 `configs/c4_dose_freeze_20260925_003.json`（配方、manifest、runner、源码、launcher、数据集 bundle、估计器门 FAIL 守卫、本协议）。

## 附录 B：`_002` 身份的外部中断记录（发车前写定）

`_002`（`configs/c4_dose_freeze_20260925_002.json`，含 `_001` 附录 A 的两处 runner 修复）于 2026-09-25 00:57 发车，dose-4 臂训练至 170/1000 更新、活跃 193 秒时，宿主会话在约 01:00 被外部中断，训练进程（pid 20076）随之终止：无 STOP、无崩溃栈、无预算违规——死亡原因是宿主环境而非实验代码。现场保留：`.runtime/training/c4_dose_004_20260925_002/`（checkpoint 0/100 已提交，progress 冻结于 RUNNING），其中遗留的单写者锁经核实 pid 已死、run 归属明确后归档至该 run 的 `recovery_archive/`。预检期间另发现：该时段训练实测约 1.15 秒/更新（`_001` 同配方约 0.36），与宿主 GPU 当时被两个外部 CUDA 进程共享一致；`_003` 发车前由资源门重新仲裁 GPU 独占。

**重跑决定**：`_003` 在修复后 runner、同一冻结队列、同一配方与 seed 下完整重跑三臂；`_001`（完整 dose-4 训练+评估，基线标签缺陷）与 `_002`（中断现场）均原样保留、不复用、不覆盖。runner 的身份后缀已参数化（`--suffix`），`_003` 运行与评估目录使用 `20260925_003` 后缀，与既往身份不冲突。
