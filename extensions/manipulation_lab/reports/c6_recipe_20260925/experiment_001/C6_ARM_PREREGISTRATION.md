# C6 单因素配方臂：容量 256（预注册，先于结果写定）

日期：2026-09-25（自动化守望执行）。上级计划：`plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md` §4 C6 行与 [C5–C7 开发状态](../../plans/20260925_c5_c7_development/C5_C7_DEVELOPMENT.md)。启动条件已满足：C4 `_003` 结论"剂量不是约束"（同目录 WATCH_NOTE.md）。

## 动机与单因素

至此全部阴性假设：H1 标签稀疏（试点）、H3 chunk 平均（P2）、H2 输入缺目标参照（R2）、数据剂量不是约束（C4 `_003`）、物体侧参照不足以恢复 dx（R3 `_002`）。尚未触碰过的因素类只剩**模型容量**。本臂回答：在完全相同的数据、通道、种子与预算下，把 ACT 容量翻倍（`dim_model` 128 → 256，编码器仍 2 层、前馈维随 `dim_model` 按 `model()` 固定规则为 4×）能否让 dx 幅度过门。

## 不变量

| 项 | 取值 |
|---|---|
| 数据 | `datasets/c3_x_offset_20260924_001` 全部 12 条 train（= C4 dose-12 臂的数据，不用 manifest） |
| 通道 | R2 `goal_position_v1`（与 C4 基线臂一致，保持与 dose-12 的单因素关系） |
| seed | 训练 875201、采样 875202、home 875300–875303（全部复用） |
| 配方 | 除 `dim_model=256` 外与 `configs/c4_dose_train_20260925_001.json` 逐字段相同（1000 更新、batch 4、chunk 16、action_steps 4、lr 1e-4、uniform、development_only） |
| 阶段 | 训练 → baseline（step_000000 训练前评估）→ home（step_001000）→ compare → 教师帧诊断（CPU） |

## 预注册判据（不许看结果再改；与试点/R2/C4 相同）

1. validation dx 归一化运动误差 ≤ 0.75；
2. validation dx 预测幅度/目标 ≥ 0.25；
3. 四个 home reset ≥ 1 成功。

**解释规则**：过门 = 容量是此前 dx 失效的约束之一（仍非独立确认、不称学生学会）；不过门 = 在 development_only 预算内，容量也不是约束，配方空间的主要单因素（数据、通道、chunk、标签、容量）全部阴性，剩余方向按计划归入 C6 更深层消融或接受"该开发配方族在 1000 更新内无法恢复 dx 幅度"的负结果。单 seed 负结果不证明假设错误。

## 产物

`reports/c6_recipe_20260925/experiment_001/`：PAIRED_HOME.json、teacher_diagnostic/、本 NOTES（结论追加于 WATCH_NOTE.md 同款记录）。
