# C3 R2 任务参照合同（修正后的通道投递）：发车前交付

日期：2026-09-24。状态：**READY_FOR_MANUAL_LAUNCH；训练、基线、home 闭环与比较均未启动**。用户双击 `Start_C3_R2_Contract.bat` 是首次发车指令；本交付没有替用户执行任何 BAT。

## 为什么有 R2

R1 已跑完但**干预是空的**：`ACTConfig.input_features` 里独立 STATE 特征被 lerobot 的 ACT 静默忽略，训出的模型与 C3 试点逐参数相同。完整记录与证据见 `../../r1_contract_20260924/experiment_001/DELIVERY.md` 的“R1 运行记录”。R1 身份退役，未重跑、未改其哈希。

## R2 改了什么

- 通道改为**拼接到 `observation.state`**：训练侧 batch 的 state = [关节 6 维, (goal_xy − center)/scale 2 维]；闭环侧由 `env.model.body_pos[env.goal_body][:2]` 同样拼接。`observation.state` 变成 8 维，模型输入投影随之改变。
- 归一化：前 6 维用 bundle 的 train-only 统计，后 2 维用固定场景常数 `center=(0.23,0.005)`、`scale=(0.06,0.085)`（无数据依赖，不可能泄漏 validation/test）。
- **永久护栏**：`tests_learning/test_task_reference.py::test_channel_actually_changes_the_policy_architecture` 要求有/无合同的参数量必须不同。
- **发车前功能验证**（同数据同 seed 各 2 步 CPU）：参数量 11,391,268 → 11,391,524，loss 与验证 L1 均不同 → `CHANNEL IS LIVE`。
- 其余与 R1 相同：数据/split/模型配方/优化器/种子/home reset 全部复用试点；不采集、不重建 bundle；阶段 train/baseline/evaluate/compare；无 spatial。

## 冻结身份

`configs/c3_r2_freeze_20260925_001.json`（`status=PREPARED_NOT_LAUNCHED`，34 个被钉输入 + 数据集 bundle 文件哈希 `002b80a3c7…` + 覆盖门 PASS + 估计器门 FAIL 守卫 + seed 审计“复用，非新种子”）。launcher `src/manipulation_lab/r2_pilot.py`：哈希、阶段集合、合同访问方式必须为 `simulator_geometry` 且 `concat_into == "observation.state"`、数据集逐字节等于冻结值、覆盖门 PASS、估计器门必须仍是 FAIL。`r2-pilot --once` 已实测四阶段 WAITING；`r2-report` 返回 `WAITING`。

## 控制、验收与 GPU

入口 `Start_C3_R2_Contract.bat`：只发车一次，重复双击只打开同一 operation 的监控；TUI `P/R/Q`；无 spatial 键。预注册开发门与试点完全一致（validation dx 归一化运动误差 ≤0.75、预测幅度/目标 ≥0.25、≥1/4 home 成功），冻结前写定，不许看结果再改。GPU 只允许独立 NVIDIA 卡：`require_dedicated_gpu()` 对 CUDA 不可用、非 NVIDIA 设备或与 `nvidia-smi` 不符一律拒绝，并把设备事实写进 run 身份。

## R2 运行结果：**两个预注册开发信号均为 false**

2026-09-24 23:03 用户双击 `Start_C3_R2_Contract.bat` 发车，operation `20260924_230342_a0b1d617`：四阶段 `COMPLETE`（train 93.3s 前为 50.4s 活跃、baseline/evaluate/compare 正常），`PAIRED_HOME.json` 与 `HOME_STAGE_REPORT.json`、`teacher_diagnostic/` 均已生成。

**通道活性已验证**：`model_digest = 6ccfe90e…`（≠ 试点/空转 R1 的 `8eb01b94…`），初始验证 L1 0.8175 → 最终 0.5173（优于同数据试点的 0.5829），预算 COMPLETE、overrun 0，`identity.gpu` 记录 `NVIDIA GeForce RTX 5060 Laptop GPU`。所以这一轮的参照量确实被模型消费了。

**预注册门（冻结前写定，未事后调整）**：

| 门 | 试点（同数据同 seed） | **R2** | 判定 |
|---|---|---|---|
| validation dx 归一化运动误差 ≤0.75 | 1.0008 | **1.0011** | ❌ |
| validation dx 预测幅度/目标 ≥0.25 | 0.00199 | **0.00253** | ❌（仍低约 100 倍） |
| home 成功 ≥1/4（875300–875303） | 0/4 | **0/4（4 次全部 240 步超时，七类里程碑全 0）** | ❌ |

附带观察（不是门）：validation **dy** 幅度比 0.00157 → 0.01378（8.8×，但仍低于 0.25）；train dy 0.00163 → 0.01405。说明通道确实改变了行为，但只改变了"容易的那一半"。

## 结论与假设记账

**H2 在该剂量下被否定**（按预注册表：`P1 支持且 P2 不构成结构障碍，新合同幅度比仍 <0.25 → H2 被否定`）：把干净、显式的目标位置直接喂进状态向量，模型拟合更好（L1 0.583 → 0.517）却仍不在水平方向输出幅度。当前的假设状态：

| 假设 | 检验 | 结果 |
|---|---|---|
| H1 水平运动标签稀疏 | C3 home 试点（±30 mm 标签、覆盖门 PASS） | 否（该剂量下） |
| H3 chunk 平均吃掉水平分量 | P2（r_chunk 0.36–0.55，掉出率 0.20–0.33） | 否 |
| H2 输入合同缺少可用的水平参照 | R2（显式 goal 位置进 state） | **否** |

**剩下的解释收敛到一个具体处**：`dy` 的要求在新队列里几乎是常量（`goal_y − object_y ≈ +0.065 m`，符号不变），所以模型用偏置就能拟合（幅度比 8.8× 提升）；`dx` 的要求是**有符号差**（±0.030 m），必须知道立方体在哪里，而立方体只存在于像素中、且尺寸小易被手臂遮挡（估计器实验已证：红色掩膜 1100–2700 px 被手臂污染，质心偏 20–30 px）。因此下一步最有信息量的不是"加数据"或"调阈值"，而是**把物体侧参照也显式给出来**。

## 下一步候选（需新身份 + 你的授权，均未开始）

1. **R3 候选（推荐）**：同一队列、同一配方、同一 seed，把状态向量再加宽 2 维——物体平面位置（与 goal 位置同一 `simulator_geometry` 访问方式）。若 dx 幅度比升过 0.25，则绑定约束是**物体定位/可见性**（观测侧）；若仍不过，则约束在数据量/优化（进 C4 剂量线）。
2. **C4 剂量线**：更多 x 位移示范（开发采集，simulation_expert），同门同配方。注意 `development_only` 的更新数上限 1000，超过即需 research 目的与单独授权。
3. 明确**不做**：不调阈值、不换 seed 挑最好、不重跑已耗身份、不把 dy 的 8.8× 或 L1 下降说成学生学会。

诚实边界：这是单 seed、复用数据与 seed 的开发对照；"H2 否"只覆盖"该剂量 + 该配方 + 该观测通道"下的这个具体干预，不排除别的合同形式（例如给差值而非绝对位置、或换归一化）有效——那需要另起预注册。

## 限制

单优化 seed；复用数据与 seed；参照量用模拟器几何（est 臂因估计器门 FAIL 关闭）；R1 空转一轮已作废；多种子确认、C4–C7 未开始；未提交 Git。测量工具 `scripts/diagnose_policy_20260923.py` 与 `src/manipulation_lab/dataset.py` 在 R2 发车后被改成合同感知（否则无法度量 8 维 checkpoint），因此 R2 launcher 现在 fail-closed，冻结记录未改动。
