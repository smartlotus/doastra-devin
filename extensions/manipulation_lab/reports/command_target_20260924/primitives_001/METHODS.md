# P1/P2 原语协议（预注册，先于结果写定）

日期：2026-09-24。对应草案：`plans/20260924_command_target_contract/OBSERVATION_CONTRACT_HYPOTHESIS.md`。本文在运行任何计算之前写定；若结果与此处的判据冲突，以判据为准，不许回头改口径。路径相对 `extensions/manipulation_lab/`。

## 输入（只读，不修改）

| 数据 | 划分 | 说明 |
|---|---|---|
| `datasets/cube_place_cohort_a` | train 40 / validation 12 / test 12 | 旧队列，split_seed 82001 |
| `datasets/c3_x_offset_20260924_001` | train 12 / validation 4 / test 4 | 新 x 位移队列，split_seed 82001 |

test 分区**不读**。每个 episode 只用 bundle 行里的 `initial_object[0]`、`initial_goal[0]`、`frames`，以及 `episodes/<id>/` 下的 `observation.state.npy`、`observation.images.cam_{top,side}.npy`、`action.npy`。

学生输入事实（写定时已核对源码）：`observation.state` = `data.qpos[qadr]`，即 6 维关节位置，**不含**末端位形、物体位形或目标位形；几何只能来自两路 RGB。

## P1 可观测性：水平位移要求能否从学生已有通道恢复

**目标 `r`**： episodes 级场景水平要求 `r = (goal_x - object_x) × 1000`（mm）。旧队列期望接近 0，新队列期望 ±30 mm。`r` 由 reset 几何决定，是 R1 的精确形式。

**三个探针（全部是岭回归，特征用 train 统计标准化，alpha=1.0 固定）：**
1. **state 探针**：输入 = `observation.state[0]`（6 维）。检验“非视觉通道里有没有几何信息”。
2. **RGB 探针**：输入 = 第 0 帧两路相机灰度（luminance）降采样到 16×16 后展平（2×256=512 维，/255）。只用第 0 帧，因为几何静态；不用任何后续帧，避免泄漏后续运动。
3. **R2 oracle 参照（不是预测器）**：直接引用 `reports/c3_home_pilot_20260924/experiment_001/teacher_diagnostic/CONTRACT_AUDIT.json` 中 `command_target_vs_actual_ee` 的重建误差，作为“基于 target 的参照量”的不可超越误差量级。

**指标与主次**：因 validation 集很小（12 和 4 条），**主指标是 train 上 5 折交叉验证**（不打乱、固定顺序、seed 82001）的 R² 与 MAE；分区口径（fit train → eval validation）作为次指标并附样本量。基线为“预测 train 均值”（其 val MAE 即基线 MAE，R²=0）。

**判据（预先固定）：**
- **H2 保留**：state 探针 CV R² ≤ 0.05（几何不在非视觉通道）**且** RGB 探针 CV R² ≥ 0.5 且 CV MAE ≤ 5 mm（几何在像素里，只是没被组织成输入）。
- **H2 可观测性前提被否定，转 H3**：RGB 探针 CV R² ≤ 0.1 或 CV MAE 不优于“预测 train 均值”基线 10% 以上。
- **H2 需重述**：state 探针 CV R² ≥ 0.5（说明几何已在非视觉通道，谈不到“隐藏”）。
- 介于三者之间（0.05<R²<0.5 等）判为**不确定**，不得择优解释。

## P2 动作表征：chunk 平均能否解释 0.002 的幅度比

对每个 dataset、每个分区（统计量按 train 与 validation 分别报告），逐 episode 计算：

- `dx = action[:,0]`；`moving` = `|dx| > 0.2`（与主管线同阈值）。
- `cm[t] = mean(dx[t : t+4])`（`action_steps=4`、chunk_size=16、主 offset 0，即动作头回归的目标）。
- **R_chunk** = `mean(|cm[moving]|) / mean(|dx[moving]|)`：chunk 平均后运动帧幅度的保留比例。
- **掉出率** = `mean(|cm[moving]| <= 0.2)`：运动帧标签被平均后不再“运动”的比例。
- **时间集中度** = 累计 `|dx|` 达到总量 90% 所需的帧数占 episode 长度比例（跨 episode 取中位数）。
- **运动段** = 连续 moving 帧的段数与段长中位数。

跨 episode 聚合用中位数（同时报均值）。参照值：新队列训练后模型 validation dx 幅度比 0.0019873（`teacher_diagnostic/TEACHER_DIAGNOSTICS.json`，只读引用）。

**判据（预先固定）：** 若 R_chunk 中位数 ≤ 0.25 或掉出率中位数 ≥ 0.5，则“chunk 平均足以把专家 dx 幅度压到约 0.25 以下”，H3（动作表征）成为主导候选；若 R_chunk > 0.6 且掉出率 < 0.2，则表征不构成结构性解释，H2 保持主导。

## 边界

- 原语只做线性/描述性统计，不用神经网络，不代表学生端到端可达性能；它只用于**分开两个假设**，不用于宣称任何一个假设成立。
- 新队列 train 仅 12 条、validation 仅 4 条，任何结论都必须带样本量；单 seed 试点结论不因本原语而升级。
- 产物：`P1_RESULTS.json`、`P2_RESULTS.json`、`RUN.json`（输入哈希与版本）；结论写在 `DELIVERY.md`，不改写任何 bundle 或旧报告。
