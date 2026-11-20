# R1-est 估计器标定与验收门协议（预注册，先于任何标定结果写定）

日期：2026-09-24。对应设计：`plans/20260924_command_target_contract/R1_CONTRACT_DESIGN.md` §2 修订 1 与 §5。本文在运行 `scripts/calibrate_r1_estimator.py` 之前写定；若门不过，按协议报告并停止，不许回头调阈值。路径相对 `extensions/manipulation_lab/`。

## 输入与边界

- 只读两个 bundle 的 train 与 validation 分区（`cube_place_cohort_a`：40/12；`c3_x_offset_20260924_001`：12/4）。**test 分区不读**。
- 每帧只读 `cam_top` 渲染图（128×128×3 uint8）与 `goal_pose[index][:2]`（该 episode 的目标平面坐标，重置时固定）。
- 标定（阈值选择）**只用 train**；validation 只在门里作为报告口径出现，不参与任何选择。

## 相机与几何（常量，来自未修改的场景源码）

`cam_top`：origin `(0.22, 0, 0.65)`，right `(1,0,0)`，up `(0,1,0)`，fovy 48°，输出 128×128；目标标记为桌面平面上的圆柱，平面高度 `plane_z = 0.0005 m`。像素→平面用闭式针孔射线与平面求交（`r1_estimator.plane_point_from_pixel`）；3×3 单应由同一闭式解出并写入合同 JSON，加载时校验两者一致（<1e-9）。

## 估计器

1. 绿色色度 `score = G − (R+B)/2`（0–255 量纲）。
2. 掩膜 `score > GREEN_FLOOR`；面积 `< MIN_AREA` 或质心越界 → `valid=0`、位置填 0。
3. 否则取色度加权质心，反投影得 `[goal_x_est, goal_y_est]`（米），`valid=1`。
4. **可调参数只有 `GREEN_FLOOR` 与 `MIN_AREA`**；候选网格 `GREEN_FLOOR ∈ {20,30,40,50,60}`、`MIN_AREA ∈ {8,16,32,64}`，在两个数据集的 train 上评估，选择规则（预先固定）：主指标为 gt 在画面内帧的检出覆盖率（越高越好），并列时取 MAE 更小者；仍然并列取更小的 `GREEN_FLOOR`。全部候选的 train 指标都写进报告，不只看胜者。

## 验收门（预注册）

在**两个**数据集的 train+validation 全部帧上，逐轴（x、y）比较 est 与 gt：

- MAE ≤ 5 mm；
- p95 ≤ 10 mm；
- `valid` 覆盖率 ≥ 0.98。

任一数据集、任一轴、任一口径不过 → **est 臂不可解释**：只报告 gt 臂作为诊断上界，停止后续实现，不调阈值、不先跑模型再解释。

## 禁止

不用 test 分区；不用 validation 调参；不用学习式检测；不把立方体真值位置补进通道；不改场景/相机/图像分辨率来"让估计器更好"（那属于配方变更，须另起身份）；不用专家动作、相位或 R2 累积 command target。

## 产物

`configs/r1_estimator_calibration_20260924.json`（冻结参数与单应）、`CALIBRATION.json`（候选网格与 train 指标、选择理由）、`ESTIMATOR_GATE.json`（门结果）、`RUN.json`（输入哈希与脚本哈希）、`DELIVERY.md`（结论）。
