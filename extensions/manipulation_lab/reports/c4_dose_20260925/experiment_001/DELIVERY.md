# C4 嵌套剂量阶梯：发车前交付

日期：2026-09-25。状态：**READY_FOR_MANUAL_LAUNCH；三个剂量臂均未训练**。用户双击 `Start_C4_Dose_Matrix.bat` 是首次发车指令；本交付没有替用户执行任何 BAT。协议见同目录 [METHODS.md](METHODS.md)（判据先于结果写定）。

## 为什么是这一步

H1（标签稀疏，试点否定）、H2（输入合同缺参照，R2 否定）、H3（chunk 平均，P2 否定）都在同一剂量（12 条 train、1000 更新、单 seed）下阴性。按计划规则换一个**不同的科学因素**：剂量。做法是**不新采集**，在同一冻结队列上取嵌套前缀 4 / 8 / 12 条 train episode。

## 单因素与不变量

| 项 | 取值 |
|---|---|
| 唯一变化 | `train_episode_manifest`（剂量） |
| 数据/split/质量门 | `datasets/c3_x_offset_20260924_001` 原样复用（bundle 文件哈希 `002b80a3c7…`，覆盖门 PASS：train 12 条/1070 帧、dx 运动帧 82 = 7.66%、正 54/负 28） |
| 配方/通道契约 | 与 R2 相同（含 `task_reference=goal_position_v1`，1000 更新、dim 128、2 层、batch 4、chunk 16、action_steps 4、lr 1e-4） |
| seed | 训练 875201、采样 875202、home 875300–875303（全部复用，故阶梯与 R2 的差别只有剂量） |
| 基线 | 共享一次训练前评估（同 seed + 同架构 ⇒ 同初始化） |

剂量 manifest（`configs/c4_dose_manifests_20260925_001/dose_00N.json`）只允许包含 train 成员、写一次、hash 绑定 bundle；篡改或跨数据集使用都会被 `verify_dose_manifest` 拒绝。跑了 `tests/test_dose_manifest.py`（8 项）与 `tests_learning/test_dose_ladder.py`（1 项集成）：**同 seed 下不同剂量训出的模型 digest 与权重确实不同**，且剂量哈希进入训练身份——这正是 R1 空转所缺失的检查。

## 实现与入口

- `src/manipulation_lab/dataset.py`：`create_dose_manifest` / `verify_dose_manifest`（剂量与采样是两个独立因素，不复用 sampling-subset schema）。
- `src/manipulation_lab/learning.py`：`TrainSpec.train_episode_manifest`（仅 development_only）+ `train()` 按 manifest 取子集并把 `training_dose_manifest_sha256` 写进身份。
- `scripts/build_dose_manifest.py`、`scripts/run_dose_matrix.py`（串行三臂 + 每臂报告 + 阶梯汇总）。
- `src/manipulation_lab/c4_dose.py`：冻结校验与只读控制台；入口 `Start_C4_Dose_Matrix.bat` → `c4-dose --launch`。
- 冻结身份 `configs/c4_dose_freeze_20260925_001.json`（38 个被钉输入：配方、三个 manifest、runner、全部 `src/*.py`、launcher、数据集 bundle 文件哈希、估计器门 FAIL 守卫、seed 审计“复用，非新种子”）。
- `c4-dose --once` 已实测：三臂均显示 not run，冻结校验通过。

## 判据（预注册，不允许事后调整）

每臂：validation dx 归一化运动误差 ≤0.75 且预测幅度/目标 ≥0.25；四个 home reset ≥1 成功。阶梯：**剂量被牵连** = 最高剂量过 dx 门而更低剂量不过；**剂量不是约束** = 没有任何剂量过 dx 门；出现技术失败/身份漂移/预算超标则保留现场定位工程问题，不补跑。dx 门由 `scripts/diagnose_policy_20260923.py` 对每臂 checkpoint 单独测量（test 分区不读）。

## 限制

帧数与曝光部分纠缠（固定 1000 更新）；单 seed；复用数据与 seed；这是开发阶梯而非独立确认；未提交 Git。
