
# L1 长期方向执行说明书：抗状态捷径的状态鲁棒视觉控制

**用途：** 本文件单独交给执行 AI 时，作为项目下一条路线的执行合同和阶段说明。  
**项目：** doastraforgpt  
**工作区 ID：** 422414d348a0  
**计划日期：** 2026-10-18  
**执行状态：** PLAN_ONLY。除非用户明确恢复本计划，否则不得训练、采集、仿真、评估、部署、联网继续研究或扩展论文。

---

## 0. 最高优先级规则

### 0.1 只做一条主假设

主假设是：

> 在保持双 RGB、ACT 骨干、二维绝对 XY 动作、数据、成功判定和预算完全一致的情况下，严格屏蔽五维 observation.state，能够减少状态捷径并改善空间外推，同时不显著损失原分布性能。

本计划的名称是 state-input ablation / state-robust policy。完成 state producer 审计之前，禁止使用 state-free、proprioception-free 或 causal 等更强表述。

### 0.2 不得把以下项目并入第一阶段

- 6 维坐标、目标坐标、block_xy、target_xy、mocap_xy；
- privileged_state、环境真值或 readout supervision；
- 几何辅助损失、显式 pose 标签、相对位姿头；
- GRU、8 帧或更长历史、past-token prediction；
- 改 action 坐标、action scaling 或 action chunk 定义；
- RL、Q、SAC、奖励塑形；
- SmolVLA 适配作为本项目主方法；
- 事后挑 seed、root、horizon 或成功指标；
- 扩大 direction 1 或 direction 4 已关闭配方。

### 0.3 暂停状态规则

读取、审计、合同生成、hash、只读测试和文档写入可以执行。训练、收集、推理 rollout、仿真和正式评估必须等待用户明确恢复。若用户恢复，仍需从 P0 开始，不能跳到 P2。

---

## P0：工作区核对和合同冻结

### 目标

确认执行的是正确工作区，确认所有相关证据已经读完，生成不可变的实验合同。

### 必读文件和目录

至少读取并记录 hash、修改时间和关键结论：

- .ops/PROJECT.md
- docs/RESEARCH_TRACKS.md
- plans/20260922_long_term_generalization/LONG_TERM_GOAL_20261018_v3.md
- plans/20260922_long_term_generalization/CURRENT_MILESTONES.md
- plans/20260922_long_term_generalization/EXECUTION_ROADMAP_20261016.md
- plans/20260922_long_term_generalization/RESEARCH_PROGRAM.md
- src/spatial/student_data.py
- src/spatial/expert_data.py
- src/spatial/backend.py
- src/spatial/expert.py
- src/spatial/core.py
- src/spatial/student_train.py
- reports/readout_endpoint_eval_rebuild_20261017/RESULT_REPORT.md
- reports/readout_newid_replication_20261017/RESULT_REPORT.md
- reports/relative_geometry_pilot_20261017/G3_RESULT_REPORT_20261018.md
- reports/geometry_auxiliary_baseline_20261018/RESULT_REPORT.md
- reports/temporal_memory_pilot_20261018/RESULT_REPORT.md
- reports/same_source_data_learning_20261018/RESULT_REPORT.md
- reports/spatial_projection_pilot_20261018/RESULT_REPORT.md
- reports/first_outcome_campaign_20261018/RESULT_REPORT.md
- reports/research_direction_20261018/QUALIFICATION_REPORT.md
- reports/research_direction_20261018/RESOURCE_MEASUREMENT_REPORT.md
- reports/smolvla_training_smoke_20261018_v2/RESULT_REPORT.md
- reports/20261018_smolvla_small_adaptation_pilot/CONTRACT.json
- reports/generalization_adapters_20260922/DEVELOPMENT.md
- reports/generalization_adapters_20260922/PILOT_DESIGN.json

同时用递归索引检查相关的 run、evidence、contract、metric、result 路径。运行时缓存和机器生成索引只能作为导航，不能替代源文件和结果报告。

### P0 必须回答的问题

1. learner 的输入是不是两张 RGB、五维 state、二维 action 和 padding？
2. 五维 state 的五个字段是不是 backend 的 actuator joint state？如果不是，记录准确来源。
3. 图像的 HWC 到 CHW、归一化和 dataset stats 如何处理？
4. action 是二维绝对 XY 还是其他语义？horizon、executed_length 是否仍是 H6=6？
5. success 是否仍是 dxy ≤ 0.015 米且 yaw error ≤ 5 度，最大步数是否 1000？
6. initial success 如何单独处理？
7. 哪些字段属于 expert-only 或 privileged-only，如何保证不泄露到 learner？
8. 当前项目暂停规则是否已经由用户明确解除？

若任一答案不确定，P0=BLOCKED，停止后续阶段。

---

## P1：图像充分性和 state producer 审计

### 目标

在不训练的情况下，确认普通 RGB 是否包含完成 PushT 所需的可观测线索，确认 state 屏蔽语义不会把数据或预处理改坏。

### 检查项

- 从 source 和真实 batch 检查 cam_top、cam_side 的 shape、dtype、帧率和可见区域；
- 用只读可视化或统计确认 agent、T 方块、目标标记和接触区没有被意外裁掉；
- 逐字段追踪 observation.state，从 env.act_names 到 dataset 到 backend inference；
- 确认 learner 没有收到 block_xy、target_xy、mocap_xy、privileged_state；
- 确认普通样本的 state 统计、均值和方差已经保存；
- 记录一份 image-sufficiency audit，不要修改数据。

### P1 阻断条件

- 普通 RGB 无法区分关键任务状态；
- 五维 state 的来源不能逐字段确认；
- 预处理在训练和 backend 推理中不一致；
- 图像或动作 shape 与合同不一致；
- 只能通过环境真值或 privileged 字段补回信息。

满足任一条件：输出 P1_BLOCKED.md，关闭 full state-mask 路线，等待重新规划。不要进入 P2。

---

## P2：匹配的 FULL 与 MASK 开发对照

### 目标

只测试状态输入这个变量。

### 两个条件

- FULL：现有 stateful pipeline，作为冻结基线；
- MASK：完全相同 pipeline，但将五维 state 屏蔽。

### MASK 的正确实现

禁止把原始 state 直接写成数值 0 后再走标准化，因为标准化后可能不是零。优先方案：

1. 在原始 state 位置替换成训练集 state mean，然后走原有 preprocessor，使标准化 state 为零；
2. 或在 preprocessor 输出后显式将 state channel 乘以零。

训练 batch、验证 batch、backend observation 和 rollout inference 必须使用同一方案。为 FULL 与 MASK 分开保存 config、checkpoint、source hash、data hash 和 metric hash。先写单元测试证明 mask 后只有 state 特征发生改变。

### 固定不变量

- 数据快照、过滤规则和 padding；
- 两张 RGB、尺寸、归一化和增强；
- ACT/model backbone、action head、参数初始化；
- optimizer、batch、学习率、更新次数、gradient clipping；
- seed 集合和 device；
- action 二维绝对 XY 语义、H6 horizon 和 executed_length；
- success predicate、initial success 排除规则和最大步数；
- roots、评估顺序和输出格式。

### 开发预算

使用已登记的开发 roots、有限的 seed 和项目既定 GPU/磁盘预算。若没有合法的开发窗口，先写 proposal 和 contract，不能直接自选 roots。禁止为了扩大结果而临时增加 seed、更新次数、roots 或训练数据。

### 预注册晋级门槛

在查看任何新结果前写入 contract：

- MASK 相对 FULL 的原分布成功率下降不超过 5 个百分点；
- MASK 在配对空间外推开发集至少提升 10 个百分点；
- 该提升必须在预先登记的逐 root 配对统计下成立；
- 不能由 initial success、单一 seed、单一来源或单个 root 驱动；
- 若使用区间，采用预注册 paired bootstrap 或 permutation 方法，不得事后换统计规则。

若 MASK 训练不稳定，最多预注册一次 DROPOUT 条件：训练期随机屏蔽 state、推理期均值 state。DROPOUT 不能在看见 FULL/MASK 结果后临时加入。

### P2 输出

必须生成：

- P2_CONTRACT.json
- P2_SOURCE_AND_DATA_HASHES.json
- P2_RESULT_REPORT.md
- per-episode evidence
- FULL 与 MASK 的独立 config、checkpoint 和日志
- mask correctness test 输出
- resource report

P2 结果只能标记为 PASS、FAIL、STOP、UNKNOWN 或 INCOMPLETE。禁止写成“趋势很好”或“基本证明”。

---

## P3：独立 roots 和双来源确认

只有 P2 通过，才可执行 P3。

### 不变量

不增加模块、不换数据配方、不改 camera preprocessing、不改 action chunk、不改 success predicate、不重新挑选开发 roots。

### 必须完成

- 预先固定且未用于开发调参的独立 roots；
- 至少两个历史来源或两个明确空间窗口；
- FULL 与 MASK 的逐 root 配对结果；
- success、距离误差、yaw 误差、步数、initial success；
- 每个 seed、来源和总体结果；
- 统计区间、参数量、推理延迟和内存；
- 失败轨迹分类及原始证据链接。

### P3 晋级

只有在独立 roots 上同时满足原分布保留和空间 OOD 改善，才能输出 METHOD_CANDIDATE。单来源或单 seed 改善只能输出 DEVELOPMENT_SIGNAL。若 P3 失败，输出 ROUTE_CLOSED，并保留完整负结果，不追加模块救援。

---

## P4：固定模型的执行前缀验证

P4 不训练新模型，只研究已经通过 P3 的模型如何在控制闭环中重新观测。

### 设计

- 固定 horizon=6；
- 只比较预注册的执行前缀 m=1、3、6；
- FULL 与 MASK 使用同一 prefix；
- 统计成功、恢复成功率、平均步数、推理时延和动作调用次数。

### 约束

P4 不是新的时间记忆路线。不得加 GRU、长历史、past-token 目标或新的动作表示。若更频繁重查询只增加成本，没有清晰的 OOD 收益，则不把它纳入方法。

---

## P5：方法化和论文准备

只有 P2、P3 已通过且 P4 结果已固定，才可准备方法论文。

论文证据包必须包括：

- state producer 字段审计；
- FULL/MASK 的精确差异；
- mask 和 normalization 语义；
- 数据、roots、seed、config、代码和 source hash；
- 开发与独立结果；
- 逐 episode evidence；
- initial success 处理；
- latency、显存、参数量和专家/数据成本；
- 方向 1、方向 4 及本路线失败分支的结果。

可用的结论是“状态输入消融在本 PushT 空间外推设置中形成可复核的状态鲁棒策略证据”。不可用的结论包括“证明所有机器人都不需要本体状态”“证明因果机制成立”或“已经具有通用空间泛化”。

---

## 结果状态和停止规则

### 状态词定义

- PASS：合同、数据、指标和晋级门槛全部满足；
- FAIL：主要门槛未满足；
- STOP：违反暂停规则、资源边界或注册合同；
- UNKNOWN：关键字段或证据缺失；
- INCOMPLETE：执行中断或存在无效 episode；
- DEVELOPMENT_SIGNAL：开发集有信号但尚未独立确认；
- METHOD_CANDIDATE：P2、P3 和证据审计均通过；
- ROUTE_CLOSED：预定路线失败，停止扩展。

### 必须立即停止的情况

- initial success 混入策略成功；
- state mask 实际没有改变 learner 输入；
- HWC/CHW、归一化、action scaling 或成功条件在条件间不一致；
- 使用了 privileged truth；
- 事后改变 roots、seed、更新次数、统计规则或模型选择；
- 通过增加模块、重做 geometry/readout/GRU/chunk 搜索来挽救失败；
- 违反 .ops/PROJECT.md 的当前暂停或 owner 边界。

---

## 交付目录建议

建议在项目结果目录中创建：

- reports/state_robust_visual_control_20261018/P0_CONTRACT.json
- reports/state_robust_visual_control_20261018/P1_IMAGE_STATE_AUDIT.md
- reports/state_robust_visual_control_20261018/P2_CONTRACT.json
- reports/state_robust_visual_control_20261018/P2_RESULT_REPORT.md
- reports/state_robust_visual_control_20261018/P3_RESULT_REPORT.md
- reports/state_robust_visual_control_20261018/P4_EXECUTION_PREFIX_REPORT.md
- reports/state_robust_visual_control_20261018/INDEPENDENT_EVIDENCE_INDEX.json

若用户尚未明确恢复，不得创建这些运行结果文件，不得启动任何阶段；本地计划文档可以先交付。

---

## 外部参考

- State-free Policy： https://statefreepolicy.github.io/
- Do You Need Proprioceptive States in Visuomotor Policies?： https://arxiv.org/abs/2509.18644
- Bidirectional Decoding for Action Chunking： https://arxiv.org/abs/2408.17355
- SmolVLA： https://arxiv.org/pdf/2506.01844v1
- LeRobot SmolVLA docs： https://huggingface.co/docs/lerobot/smolvla

外部论文和文档只用于形成假设、比较成本和避免重复；任何通过标准都必须来自本项目自己的合同和证据。
