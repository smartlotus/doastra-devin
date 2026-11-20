# R1 输入合同设计：显式水平位移参照量的单因素对照

日期：2026-09-24。状态：**设计文档，未发车、未冻结、未改 `src/`、未运行任何计算**。输入证据：[P1/P2 原语结论](../../reports/command_target_20260924/primitives_001/DELIVERY.md)（H2 保留：`goal_x−object_x` 在第 0 帧 RGB 里可线性读出，CV R² 0.79/0.98，但不在 6 维关节状态里；H3 已否）。路径相对 `extensions/manipulation_lab/`。

## 1. 为什么要“阶梯”而不是单点

P1 证明的是“信息在相机像素里、可以被线性读出”，不等于“ACT 端到端能学会用它”。因此合同对照必须能区分三种结果：参照量没用（假设否）、参照量有用但相机估计不够（中间态）、参照量有用且相机估计够（假设支持）。单点实验无法区分后两者，所以设计成三级阶梯，全部共用同一数据、同一 split、同一 seed、同一预算。

| 臂 | 输入 | 状态 |
|---|---|---|
| **control** | 现行合同（state 6 维关节 + 两路 RGB） | **已有结果**：C3 home 试点，validation dx 幅度比 0.00199、home 0/4 |
| **R1-gt** | control + `observation.task_reference`（仿真几何真值差） | 待建：给出“显式参照有用吗”的上界 |
| **R1-est** | control + 同一通道，但由**冻结的相机估计器**从渲染图算出 | 待建：决定性臂，回答“非特权参照够不够用” |

## 2. 通道定义与“不算真值注入”的论证

**修订 1（2026-09-24，跑任何模型之前，依据标定证据）**：原设计把通道定义为“立方体↔目标标记的平面差”。只读标定发现，128×128 渲染图里**绿色目标标记可亚像素检出**（解析投影与色度质心一致到 ~0.5 px），但**红色立方体无法用颜色分离**：两路相机的红色掩膜都有 1100–2700 个像素（来自手臂/支架结构），质心偏离真值 20–30 px（≈90–140 mm）。因此通道改为**可估计的那一半**，其余部分仍由学生自己从图像里找：

`observation.task_reference`，每帧 3 维：`[goal_x_est, goal_y_est, valid]`（米；`valid∈{0,1}`）。

- **R1-gt**：`goal_xy` 取模拟器位姿。它仍是**场景量**（目标标记位置），不是专家动作、不是专家相位、不是 `cumsum(action)` 反推的 command target（R2）。R2 仍被禁止作为输入。
- **R1-est**：同一向量由冻结估计器从 `cam_top` 的绿色色度掩膜算出（协议见 §5）。它才是学生真正能拿到的形式。
- **问题重述（必须随之更新）**：实验问题从“显式差量是否恢复水平动作”改为“**显式、干净的目标位置参照是否恢复水平动作**”。物体位置不给（给不了可靠的），学生仍需自己从图像定位立方体；若 dx 恢复，说明缺的是“被组织起来的目标参照”；若仍不恢复，说明瓶颈在物体定位或更深处。这个重述在任何一个模型运行之前写定。
- **为什么允许 gt 臂**：它是**诊断上界**，用于把“参照量无用”与“相机估计失败”分开；它的失败/成功都不能单独当作结论，必须与 est 臂一起解释。论文或正式结论里只能引用 est 臂。
- **仍属禁止**：R2 累积 command target、专家 phase/动作真值、任何超出场景可见量的量进入学生输入；不得用 `truth()` 里不对应可见物体的量；不得把立方体真值位置以任何形式补进该通道。

## 3. 接口设计（分层、可增、默认关闭）

新增任务合同字段 `observation_contract`（默认 `"v1"` = 现行；`"v2"` = 追加 `observation.task_reference`）。四处改动全部由该字段门控，保证 `"v1"` 路径字节不变、旧 checkpoint 与旧 bundle 仍可验证。

1. **`src/manipulation_lab/env.py` — `observe()`**
   - `observe()` 在 `observation_contract == "v2"` 时追加 `result["observation.task_reference"]`（内容取 `self.reference_frame(R1)`；`v1` 时不得出现该键）。
   - 新增 `reference_frame(source)`：`source="truth"` 取 `body_pos[goal_body][:2]` 与物体 `qpos`；`source="camera"` 调用 §5 的冻结估计器。renderer 未开启时 `"camera"` 必须抛错，而不是悄悄退回 truth。
2. **`src/manipulation_lab/dataset.py` — 特征表与统计**
   - `FEATURES` 增补 `"observation.task_reference"`；`build_dataset` 从每条 source 的 `trace.npz`（`object_pose`、`goal_pose`）计算 gt 值，从记录的图像计算 est 值（或只建 gt 臂 bundle），按既有 `atomic_write` + `file_hash` 缓存。
   - `verify_dataset` 的形状断言从硬编码 `(n+1, 6)` 改为按合同字段派生（v1 时仍为 6）；`normalize()` 的键表把新特征纳入 train-only 统计。
3. **`src/manipulation_lab/learning.py` — `model()`**
   - `ACTConfig.input_features` 增加 `"observation.task_reference": PolicyFeature(type=STATE, shape=(3,))`；`output_features`、动作定义、chunk/步长一律不动。
4. **`src/manipulation_lab/evaluation.py` — 闭环 batch**
   - 第 122 行附近的 batch 组装按 `train_spec`/checkpoint 里的合同字段决定是否放入该键；归一化用同一 `state["stats"]`，保证训练/推理一致。

**兼容性硬约束**：`v1` 与 `v2` 的 bundle、checkpoint、run 身份互不覆盖；`v1` 的 `verify_dataset`、`model()`、`evaluate()` 输出必须与现在逐字节一致（由测试锁定）。

## 4. 数据与 seed 复用：零新采集

| 资产 | 复用对象 | 新路径 |
|---|---|---|
| 新队列示范 | `.runtime/rehearsals/c3_x_offset_20260924_001`（20/20 成功，`c3_x_offset_v1`） | 不变，只读 |
| 新 bundle | 由同一 source、同一 `split_seed=82001` 重建，仅多一个特征 | `datasets/c3_x_offset_r1_20260924_001` |
| 旧 bundle（辅证臂，可选） | `datasets/cube_place_cohort_a` 的 source | `datasets/cube_place_cohort_a_r1_20260924_001` |
| home reset | 875300–875303（与试点相同，**复用**） | 新 run 路径 |
| 训练/采样 seed | 875201 / 875202（**复用**） | 新 run 路径 |

**split 恒等性必须静态核查，不能假定**：新 bundle 生成后，先逐 episode 比对 train/validation/test 的 id 列表与试点 bundle 完全一致（脚本比对，写入交付）；不一致就停下来查 split 逻辑，不许悄悄继续。

**复用代价（必须写进报告）**：home seed 与训练 seed 复用，因此这是“同数据、同 split、同 seed、只改输入合同”的开发阶梯，不是独立确认；确认集选择偏差与 seed 选择偏差都要显式声明。它可以支持“该剂量下显式参照是否恢复水平动作”，不能支持跨位置泛化或多种子结论。

## 5. R1-est：冻结相机估计器协议

估计器是本实验唯一新增的机械部件，必须在跑模型前单独验收。

- **输入**：每帧 `cam_top` 渲染图（128×128×3，uint8）；只用色度阈值，不用学习、不用真值、不用 `cam_side`（侧相机对标记的检出差 ~2 px，且立方体同样被污染）。
- **方法（冻结，不许事后调参）**：绿色色度 `G − (R+B)/2 > GREEN_FLOOR` → 掩膜；面积 `< MIN_AREA` 或质心越界则 `valid=0`、位置填 0；否则取色度加权质心，用写死的 3×3 单应矩阵（由相机内外参与标记平面高度解析求得，存进合同 JSON）反投影到桌面平面，得到 `[goal_x_est, goal_y_est, valid]`。
- **可调参数只有两个**：`GREEN_FLOOR`、`MIN_AREA`；两者**只在 train 分区上选**，选完即冻结。不允许用 validation 调参。
- **估计器门（预注册，跑模型前必须过）**：在**两个**数据集的 train+validation 全部帧上，逐轴（x、y）比较 est 与 gt：MAE ≤ 5 mm、p95 ≤ 10 mm，且 `valid` 覆盖率 ≥ 0.98。不过则 est 臂不可解释——报告并停止，不得先跑模型再解释，也不许再调阈值。
- 估计器实现为独立小模块（新文件），配合合成帧单测与真值比对测试；合同 JSON 与报告哈希一并归档。

## 6. 预注册判据（冻结前写定，不许看结果改）

| 结果组合 | 结论 | 禁止的解释或动作 |
|---|---|---|
| est 门就过，且 est 臂幅度比 ≥0.25 且归一化误差 ≤0.75 | H2 在该剂量下获得开发信号 | 不宣称学生学会；不据此直接进空间或多种子矩阵 |
| est 臂无信号但 gt 臂有信号 | 假设部分支持：问题在相机可用性/估计精度 | 不把 gt 臂结果说成“非特权干预”有效 |
| gt 臂也无信号（估计器门已过） | H2 在该剂量下被否定 | 不调阈值/换 seed 重试；回到配方与优化器假设 |
| 估计器门不过 | est 臂不解释，只报告 gt 臂为诊断上界 | 不用 gt 臂冒充结论 |
| home 成功 ≥1/4 | 记录阶段里程碑，仍需多 seed 与实用门 | 不用 4 个 reset 宣称泛化 |

模型门与试点完全一致（validation dx 归一化运动误差 ≤0.75、幅度比 ≥0.25、≥1/4 home 成功）；成本口径用每阶段实测（试点参照：prepare ~11s、train ~72s、两臂评估 ~50s、compare ~3s）。

## 7. 测试与负例（实现时同批提交）

- `env`：`v1` 时 `observe()` 键集合与现在完全一致；`v2` 时新增键 shape `(3,)` 且有限；renderer 关闭时 `camera` 来源必须抛错；未知 `observation_contract` 抛错。
- `dataset`：v2 bundle 可通过 `verify_dataset`；特征集合不匹配被拒；篡改缓存数组被 hash 拒；train-only 统计不因新特征把 validation 计入。
- `learning`：`v1` 的 `model()` 结构与现在逐参数一致（形状/键集合锁定）；`v2` 只多一个输入特征。
- `evaluation`：v1 batch 键集合不变；v2 正常入栈；`normalize` 对新特征的统计来自 train。
- 估计器：合成帧（已知偏移的红/绿块）质心误差 < 1 px；缺标记时 `valid=0`；同一切割阈值在亮度扰动下不产生越界输出。

## 8. 运行计划、冻结与入口（已实现到发车前）

实现顺序已按计划走完，实际状态（2026-09-24 晚）：

1. 估计器模块 `src/manipulation_lab/r1_estimator.py` + 9 项单测 → 标定脚本 `scripts/calibrate_r1_estimator.py` → 门报告 `reports/r1_contract_20260924/estimator_001/`：**门 FAIL（覆盖率 ≤0.6539，全网格）**，est 臂按协议关闭。冻结参数仍写入 `configs/r1_estimator_calibration_20260924.json`，仅供将来新身份。
2. `src` 门控改动四处（`dataset.TASK_REFERENCE_CONTRACTS` + `ChunkDataset` + `normalize`、`learning.TrainSpec/model`、`evaluation` 闭环 batch、`__main__` 新入口 `r1-pilot`/`r1-report`），默认关闭，v1 逐字节不变（有测试锁定）。**`env.py` 一字未改**——每个 bundle 的 `task_contract.environment` 钉住它，改动会让已有数据集在评估时被拒；参照量改在 evaluation 侧直接读 `env.model.body_pos[env.goal_body][:2]`，并加了回归护栏测试。
3. **不需要新 bundle**：通道值来自 bundle 行里已随 payload 哈希校验的 `initial_goal[:2]`（目标每 episode 恒定），因此同一 bundle、同一 split 天然一致，零新采集；`prepare`/`collect` 不在本 operation 的阶段集合里。
4. 新身份 `configs/c3_r1_{plan,collect,train,freeze}_20260925_001.json`（43 个被钉文件 + 数据集 bundle 文件哈希 + 覆盖门 PASS + 估计器门 FAIL 守卫 + seed 审计标注“复用，非新种子”）。launcher `src/manipulation_lab/r1_pilot.py`，入口 `Start_C3_R1_Contract.bat`，阶段 `train/baseline/evaluate/compare`。
5. GPU 守卫 `runtime.require_dedicated_gpu()`：CUDA 不可用 / 设备名不含 NVIDIA / 与 `nvidia-smi` 列表不符 → `Blocked`，绝不回落到 CPU 或核显；设备事实写入 run 身份。7 项测试。
6. **待你双击 BAT 发车。** 试点 `Start_C3_Home_Pilot.bat` 已消耗；试点冻结清单只在记录在案的 6 个文件上漂移，launcher 现在 fail-closed。


## 9. 明确禁止

不把 R2/专家相位/动作写进学生输入；不改成功判据；不用 test 分区选参或验收；不动试点与旧队列的既有 bundle；不复用已消耗的 run 身份；不因结果调整契约、阈值或估计器参数（要改就另起新身份并说明）；不把本阶梯的任何单一臂说成独立确认。

## 10. 交付物清单（现状）

- 设计：本文、`OBSERVATION_CONTRACT_HYPOTHESIS.md`。
- 估计器：`src/manipulation_lab/r1_estimator.py`、`tests/test_r1_estimator.py`、`scripts/calibrate_r1_estimator.py`、`configs/r1_estimator_calibration_20260924.json`、`reports/r1_contract_20260924/estimator_001/{METHODS.md,CALIBRATION.json,ESTIMATOR_GATE.json,RUN.json,DELIVERY.md}`。
- 合同实现：`src/manipulation_lab/dataset.py|learning.py|evaluation.py|__main__.py`（门控，v1 不变）、`tests_learning/test_task_reference.py`、`tests_learning/test_gpu_device_guard.py`、`src/manipulation_lab/runtime.py` 的 GPU 守卫。
- 发车包：`configs/c3_r1_{plan,collect,train,freeze}_20260925_001.json`、`src/manipulation_lab/r1_pilot.py`、`Start_C3_R1_Contract.bat`、`reports/r1_contract_20260924/experiment_001/DELIVERY.md`（run 前交付）。
- 运行后才会生成：`HOME_STAGE_REPORT.json`、`PAIRED_HOME.json`、原始 `.runtime` 轨迹与 run 前 DELIVERY 的结果补充。
- **未做**：est 臂（门不过，协议停止）；多种子；C4–C7；Git 提交。

