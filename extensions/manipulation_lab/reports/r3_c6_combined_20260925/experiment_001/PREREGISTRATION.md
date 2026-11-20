# R3×C6 组合臂：预注册协议（先于结果写定）

日期：2026-09-25  
状态：**预注册完成，待发车**  
上级计划：`plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md` §4  
前序证据：`reports/c4_dose_20260925/experiment_003/WATCH_NOTE.md`

## 1. 科学假设与单因素验证

### 1.1 已知事实

**R3 通道实验（_002）：**
- 配置：goal+object 平面位置（10维 state），dim_model=128
- 结果：**首次产生闭环抓取行为**（2/4 接触+抬升）
- 限制：validation dx 幅度仍仅 0.56%（门槛 25%）

**C6 容量实验（_001）：**
- 配置：goal 位置（2维 state），dim_model=256
- 结果：**教师帧预测大幅改善**
  - dx 幅度比 1.82%（历史最高）
  - dx 符号准确率 0.90（此前 0.28-0.48）
  - 训练后 0 次越界
- 限制：闭环里程碑全部为 0（无任何接触）

### 1.2 核心观察：指标与行为分离

| 配置 | 通道维度 | 容量 | 教师帧 dx 幅度 | 符号准确率 | 闭环接触/抓取 |
|------|---------|------|---------------|-----------|-------------|
| R3 | 10维 (goal+obj) | 128 | 0.56% | 低 | **2/4** ✅ |
| C6 | 2维 (goal) | 256 | **1.82%** ✅ | **0.90** ✅ | 0/4 ❌ |

**解释：** 两种改进在不同维度有效：
- R3 的显式物体位置使策略产生**水平运动意图和抓取行为**
- C6 的大容量使策略的**预测精度和符号判断**显著改善
- 两者尚未组合测试

### 1.3 R3×C6 组合假设

**假设：** 显式位置通道（R3）提供空间感知，大容量（C6）提供精确建模能力，两者组合将：
1. 保留 R3 的闭环抓取行为能力
2. 保留 C6 的高精度预测和符号准确率
3. 协同效应可能使 dx 幅度过 25% 门槛
4. home 闭环成功率 >0

**单因素验证：**
- 相对 R3：只改容量（128→256）
- 相对 C6：只改通道（2维→10维）
- 所有其他因素不变（数据、种子、预算、评估）

## 2. 实验设计

### 2.1 不变量

| 项 | 取值 | 来源 |
|---|---|---|
| 数据 | `datasets/c3_x_offset_20260924_001` | R3/C6 共用 |
| split | train 12 / validation 4 / test 4 | 不变 |
| 优化器种子 | 875201 | R3/C6 共用 |
| 采样种子 | 875202 | R3/C6 共用 |
| 更新数 | 1000 | development_only 上限 |
| batch_size | 4 | ACT 默认 |
| learning_rate | 0.0001 | ACT 默认 |
| chunk_size | 16 | ACT 默认 |
| encoder_layers | 2 | 不变 |
| home 评估种子 | 875300, 875301, 875302, 875303 | R3/C6 共用 |
| 预算上限 | 600 秒 | development_only |

### 2.2 单因素改变（组合）

| 项 | R3 值 | C6 值 | **R3×C6 值** |
|---|-------|-------|------------|
| **task_reference** | goal_object_position_v1 (10维) | goal_position_v1 (2维) | **goal_object_position_v1** |
| **dim_model** | 128 | 256 | **256** |

**通道守卫：** 必须通过 `tests_learning/test_task_reference_r3.py::test_channel_actually_changes_the_policy_architecture`，确认参数量符合预期

**前馈维度：** 自动按 `model()` 规则为 `4 × dim_model = 1024`

## 3. 预注册判据（不许看结果再改）

**与试点/R2/R3/C4/C6 判据完全一致：**

1. **validation dx 归一化运动误差 (MAE)** ≤ 0.75
2. **validation dx 预测幅度/目标幅度比** ≥ 0.25
3. **四个 home reset** ≥ 1 成功

### 3.1 解释规则

**全部过门：**
- 组合配置是当前 development_only 范围内的有效配置
- 不构成独立确认、不称"学生学会"
- 下一步：多 seed 复验（3-5个独立种子）→ 独立队列确认

**部分过门（如：里程碑改善但 dx 仍未过门）：**
- 进行阶段分解分析（接近、抓取、搬运、放置）
- 量化每阶段的专家覆盖与学生偏差
- 识别下一个具体瓶颈

**全部不过门：**
- 记录为单因素组合的阴性结果
- 执行方案 2（R3 多 seed 复验）验证 R3 信号可重复性
- 考虑更根本的假设修正

**单 seed 负结果不证明假设错误** —— 需多 seed 或独立队列才能下结论

## 4. 运行身份

### 4.1 配置文件

- **训练配置：** `configs/r3_c6_train_20260925_001.json`
  ```json
  {
    "task_reference": "goal_object_position_v1",  // R3 通道
    "dim_model": 256,                              // C6 容量
    "seed": 875201,
    "updates": 1000,
    "purpose": "development_only",
    // ... 其他参数同 R3/C6
  }
  ```

- **计划配置：** `configs/r3_c6_plan_20260925_001.json`
- **冻结身份：** `configs/r3_c6_freeze_20260925_001.json`

### 4.2 运行路径

- 训练：`.runtime/training/r3_c6_combined_20260925_001`
- 评估（baseline）：`.runtime/evaluation/r3_c6_baseline_20260925_001`
- 评估（home）：`.runtime/evaluation/r3_c6_home_20260925_001`

### 4.3 报告路径

`reports/r3_c6_combined_20260925/experiment_001/`
- `HOME_STAGE_REPORT.json` - 完整评估记录
- `PAIRED_HOME.json` - 配对对照
- `teacher_diagnostic/` - 教师帧诊断
- `DELIVERY.md` - 实验交付文档

### 4.4 启动器

`Start_R3_C6_Combined.bat` - TUI 标识 `r3c6-pilot`

## 5. 产物与可追溯性

### 5.1 必需产物

1. **训练记录：**
   - `checkpoints/step_000000` - 训练前基线
   - `checkpoints/step_001000` - 训练后模型
   - `training.log` - 训练日志
   - 初始/终验 L1 loss

2. **评估记录：**
   - 4 个 home reset 的完整轨迹（SHA256）
   - 每个 reset 的里程碑计数：
     - two_jaw_contact（双爪接触）
     - lifted（抬升）
     - object_near_goal（接近目标）
     - supported_at_goal（支撑于目标）
     - released_supported_at_goal（释放且支撑）
     - retreated_after_release（释放后撤退）
     - stable_success（稳定成功）
   - 终止原因（success / timeout / policy_failure）

3. **教师帧诊断：**
   - validation split（4 条轨迹）
   - policy_clipped 模式
   - moving_n=29 窗口（覆盖门要求）
   - 每轴（dx, dy, dz, gripper）：
     - MAE、RMSE
     - 幅度比（moving_amplitude_ratio）
     - 符号准确率（moving_sign_accuracy）

4. **对照表：**
   - 训练前（step_000000）vs 训练后（step_001000）
   - 配对差异（gains / losses）
   - 闭环成功计数

### 5.2 代码指纹

训练/评估/诊断时的 src 代码 SHA256，确保身份一致性

### 5.3 通道守卫验证

执行 `test_channel_actually_changes_the_policy_architecture`，确认：
- observation.state shape = [10]（goal 2维 + object 2维 + 本体 6维）
- 参数量与 dim_model=256 + 10维输入一致
- 不是静默忽略通道（R1 教训）

## 6. 边界与限制

**development_only：**
- 1000 updates 上限
- 单训练种子（875201）
- 复用数据和评估种子
- 不构成独立确认

**不允许：**
- 调整阈值或门槛
- 换种子挑最好
- 删除失败 reset
- 补充采集到显著
- 看结果后修改判据

**负结果处理：**
- 与成功同等记录
- 完整保留原始产物
- 明确阻塞点和下一步

## 7. 与既往实验的关系

| 实验 | 通道 | 容量 | dx 幅度 | 符号准确率 | 闭环里程碑 | 状态 |
|------|------|------|---------|-----------|----------|------|
| C3 试点 | goal (2维) | 128 | 0.20% | 低 | 0/4 | H1 否定 |
| R2 | goal (2维) | 128 | 0.25% | 低 | 0/4 | H2 否定 |
| C4 dose-12 | goal (2维) | 128 | 0.25% | 低 | 0/4 | 剂量非约束 |
| **R3** | **goal+obj (10维)** | 128 | 0.56% | 低 | **2/4** | **行为突破** |
| **C6** | goal (2维) | **256** | **1.82%** | **0.90** | 0/4 | **指标突破** |
| **R3×C6** | **goal+obj (10维)** | **256** | **?** | **?** | **?** | **本次实验** |

**本次实验是首次同时使用两种已证明有效的改进**

## 8. 时间与资源估算

- 训练：约 55 秒（dim_model=256）
- 评估（baseline + home）：约 3-5 分钟（4+4 resets）
- 教师帧诊断（CPU）：约 1-2 分钟
- **总计：约 5-8 分钟端到端**

GPU 需独占（通过 preflight 资源门）

## 9. 预注册签署

**本文档在任何代码执行和结果产生前写定。**

任何与判据冲突的结果以判据为准，不得事后修改判据以"符合"结果。

科学诚信：负结果与正结果同等有价值，都将完整记录和报告。

---

**签署：** ZCode Agent  
**日期：** 2026-09-25  
**状态：** 预注册完成，等待冻结配置和用户发车授权
