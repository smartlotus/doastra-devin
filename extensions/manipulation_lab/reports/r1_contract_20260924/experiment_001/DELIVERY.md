# C3 R1 任务参照合同（gt 诊断臂）：发车前交付

日期：2026-09-24。状态：**READY_FOR_MANUAL_LAUNCH；训练、基线、home 闭环与比较均未启动**。用户双击 `Start_C3_R1_Contract.bat` 是首次发车指令；本交付没有替用户执行任何 BAT。

## 冻结身份

`configs/c3_r1_freeze_20260925_001.json`（`status=PREPARED_NOT_LAUNCHED`，43 个被钉文件 + 数据集 bundle 文件哈希 + 覆盖门状态 + GPU 守卫）。launcher `src/manipulation_lab/r1_pilot.py` 在发车前逐项核对：哈希、阶段集合（`train/baseline/evaluate/compare`，无 spatial）、合同访问方式必须为 `simulator_geometry`、数据集 bundle 必须逐字节等于冻结值、训练前 dx 覆盖门必须为 PASS、**估计器门必须仍是记录在案的 FAIL**（否则说明有人事后改了 est 臂）。`r1-pilot --once` 已验证四阶段 WAITING；`r1-report` 返回 `WAITING`。

## 唯一变更因素

| 维度 | 取值 |
|---|---|
| 学生输入新增 | `observation.task_reference` = `[goal_x, goal_y, valid]`（合同 `goal_position_v1`） |
| 取值来源 | 训练侧：bundle episode 行里已随 payload 哈希校验的 `initial_goal[:2]`；闭环侧：`env.model.body_pos[env.goal_body][:2]`（场景量，与相机所见一致） |
| 归一化 | 固定场景常数 `center=(0.23,0.005)`、`scale=(0.06,0.085)`，不引入任何数据统计量，因此不可能泄漏 validation/test |
| 数据 / split | `datasets/c3_x_offset_20260924_001` 原样复用（bundle `55da9c09…`，文件 `002b80a3c7…`）；不重建、不新建，split 与试点**逐 episode 相同**（同一 bundle，天然一致） |
| 模型 / 优化器 / 种子 | ACT 配方不变；训练 seed 875201、采样 seed 875202、home reset 875300–875303 **全部复用试点** |
| 预算 | 1000 更新 / 600 活跃秒；每臂 home 600 秒；无 spatial |

**声明代价**：这是“同数据、同 split、同 seed、只改输入合同”的开发对照，**不是独立确认**；确认集与 seed 选择偏差必须随结果一起报告。

## est 臂为何关闭

`reports/r1_contract_20260924/estimator_001/DELIVERY.md`：估计器门 FAIL，绑定失败是**可用性**——20 个候选的 valid 覆盖率全部 ≤0.6539（门要求 0.98）；而精度本身达标（floor 30–60、min_area 32–64 时 MAE x 1.60–2.64 mm、y 2.07–3.52 mm、p95 y 6.1–9.6 mm）。按预注册协议（门不过 → 报告并停止，不调阈值、不先跑模型再解释），est 臂不可解释，**不交给任何模型**。gt 臂是设计文档 §2 允许的诊断上界；其结论**不得**称为非特权干预有效，必须与可用性问题一起解释。若将来要提高 est 臂，需要改图像分辨率或检测机制，那属于配方/合同变更，须另起身份与预注册门。

## GPU 约束（按你的要求，fail-closed）

- 训练/评估 `device="cuda"`；新增 `runtime.require_dedicated_gpu()`：CUDA 不可用、设备名不含 NVIDIA、或 torch 设备不在 `nvidia-smi` 列表里，一律 `Blocked` 并拒绝运行，**绝不允许悄悄回落到 CPU 或非 NVIDIA 设备**。
- 设备事实写入 run 身份（训练 manifest 的 `identity.gpu`、评估 manifest 的 `gpu`），因此每次运行都有“用了哪块 GPU”的证据。
- 本机实测：唯一 CUDA 设备 `NVIDIA GeForce RTX 5060 Laptop GPU`（8151 MiB，驱动 592.82），torch 2.10.0+cu128 只看到这一块；核显不提供 CUDA 设备，因此 `cuda` 不可能落到核显。
- 本实验**不渲染、不采集**（collect/prepare 不在阶段集合里），MuJoCo/OpenGL 渲染路径不参与；若将来要跑渲染采集，另见下文“渲染说明”。

## 环境契约未被改动（踩坑记录）

每个 bundle 的 `task_contract.environment` 记录 `env.py` 哈希，`evaluate()` 会拒绝不匹配。开发中我曾给 `env.py` 加了一个取值方法，导致已有数据集在评估时会被拒——已按项目规则处理：**不改旧哈希、不动环境文件**，`env.py` 恢复为与提交版逐字节一致（`git diff --numstat` 为空；三个数据集的冻结环境契约全部恢复匹配），参照量改在 evaluation 侧直接读场景 body 位置。并新增回归护栏测试 `test_environment_file_has_not_drifted_from_the_frozen_contracts`。试点冻结清单因此只在记录在案的 6 个文件上漂移（dataset/evaluation/learning/runtime/__main__、run.ps1），其余 53 个非源码输入逐字节未变，退役的试点 launcher 现在 fail-closed。

## 发车与验收

- 入口：`Start_C3_R1_Contract.bat` → `r1-pilot`（只发车一次；重复双击只打开同一 operation 的监控）→ 完成后自动 `r1-report`。TUI：`P` 安全边界暂停、`R` 核验身份与剩余预算后恢复、`Q` 只关界面。TUI 不提供 spatial 发车键。
- 预注册开发门（与试点完全一致，冻结前写定，不许看结果再改）：validation dx 归一化运动误差 ≤0.75 且预测幅度/目标 ≥0.25；四个 home reset ≥1 成功。
- 读结果的顺序：`HOME_STAGE_REPORT.json`（阶段里程碑、训练账、合同与复用声明）→ `PAIRED_HOME.json` → 原始 `.runtime` 轨迹。

## 测试与实际验收

`scripts/run.ps1 test`：97 项 OK（含试点冻结记录重写后的 6 项、估计器 9 项、原语 helper 6 项、R1 覆盖门负例）。`scripts/run.ps1 test-learning`：本机 .venv-train 全套 50 项（含 R1 合同 9 项、GPU 守卫 7 项、R1 报告等待分支 1 项）**必须串行运行**：`rehearse` 与 `train` 共用同一个 `.runtime/worker.lock`，与 `run.ps1 test` 并发会互相撞锁（本次开发中实测过一次，3 个 ERROR 全是锁竞争，非代码回归）。`r1-pilot --once` / `r1-report` 只读路径均已实测。未运行任何 GPU/渲染/采集/训练。

## R1 运行记录：**干预是空的，结果作废**

2026-09-24 21:24 用户双击 `Start_C3_R1_Contract.bat` 发车，operation `20260924_212415_d7735bb6`：四阶段 `COMPLETE`（train 93.3s、baseline 22.7s、evaluate 33.3s、compare 2.6s），`PAIRED_HOME.json` 生成。训练账：1000/1000 更新、活跃 67.921s/600s、L1 0.701136725289481 → 0.582914196715063、`budget_status=COMPLETE`、overrun 0；GPU 记录 `NVIDIA GeForce RTX 5060 Laptop GPU`（CUDA 12.8，驱动 592.82）。

**但这轮对假设零信息量，判定为作废**：R1 checkpoint 的 `model_digest` 与 C3 试点**完全相同**（`8eb01b94c6d65bd795bc5f2c74a6ed56a7c1f3284678e5f3ad4b1933facbeb35`），逐参数比对 174 个张量形状与数值全部相同。原因：我把参照量做成 `ACTConfig.input_features` 里一个**独立的 STATE 特征**，而 lerobot 的 ACT 只消费 `observation.state`，额外状态特征被**静默忽略**（v1/v2 参数量都是 12,103,908）。也就是说训出来的模型与试点逐位相同，闭环 0/4、基线 4 次 policy failure 也与试点一致——这不是“显式参照无用”的证据，而是干预从未发生。

**处置（按项目规则：不掩盖、不改旧身份、不重跑旧身份）**：
1. R1 身份退役，`configs/c3_r1_freeze_20260925_001.json` 保留为记录；其 launcher 现在 fail-closed（被钉源码已变）。
2. 修正实现：通道改为**拼接到 `observation.state`**（6 → 8 维），归一化用 train-only 统计（前 6 维）+ 固定场景常数（后 2 维）。
3. 新增**永久护栏测试** `test_channel_actually_changes_the_policy_architecture`：有/无合同的参数量必须不同——当初正是缺这条检查，才让空转的干预通过全部测试。
4. 发车前功能验证：同数据同 seed 各 2 步，`n_params` 11,391,268 → 11,391,524，loss 与验证 L1 都不同（`CHANNEL IS LIVE`）。
5. 新身份 **R2**：`configs/c3_r2_*_20260925_001.json` + `configs/c3_r2_freeze_20260925_001.json`（34 个被钉输入）+ `Start_C3_R2_Contract.bat`，run 前交付见 `../../r2_contract_20260925/experiment_001/DELIVERY.md`。

## 限制与未覆盖

单优化 seed；复用数据与 seed；gt 臂用模拟器几何；est 臂未启用；R1 空转一轮（已作废并记录）；多种子确认、C4–C7 均未开始；未提交 Git（提交与否由你决定）。

## 渲染与进程说明

- 本实验不渲染（collect/prepare 不在阶段集合内），MuJoCo/OpenGL 路径不参与；GPU 只涉及训练与闭环评估的 CUDA。
- 若将来要跑渲染采集：MuJoCo 离屏渲染走 OpenGL/WGL， Optimus 笔记本上由 Windows/NVIDIA 决定用哪块适配器，**进程内无法强制指定独显**；要固定到独显需在 NVIDIA 控制面板（或 Windows 图形设置）里把 `python.exe` 设为“高性能 NVIDIA 处理器”。这一点必须在采集类实验的发车前交付里单独声明。
- N9 电池守护与监控是**用户侧后台进程**：agent 侧启动的守护进程可能被本环境的沙箱在回合结束时回收（本次守护曾在 17:35–20:24 存活约 3 小时后停止，已重新拉起）。要长期稳定，请你自己双击 `守护N9电池.bat`（守护）和 `监控N9.bat`（只读监控）。
