# 下一步执行计划：先选好策略，再决定是否蒸馏

版本：`DEPLOYMENT_DIRECTION_20261002_V1`  
适用项目：`C:\Users\28389\Desktop\doastraforgpt`  
本次交付：实施规格，不是已实现代码，也不启动任何正式实验。  
阅读前提：[00_START_HERE.md](00_START_HERE.md)、[01_GOAL_AND_RESEARCH_DIRECTION.md](01_GOAL_AND_RESEARCH_DIRECTION.md)、[03_EVIDENCE_AND_REVIEW.md](03_EVIDENCE_AND_REVIEW.md)。

## 0. 唯一目标和默认边界

目标是形成一个能交付的闭环策略，并用独立的指标说明它是否够准、够快、够小。不以“已完成新方法论文”作为软件交付前提，也不保证蒸馏必然优于原策略。

本轮建议本地 Agent 首先领取 **G00–G02**，全部是已有证据核对、离线开发与验收。G03 起涉及新 GPU 计算或 rollout，必须有新协议身份和相应明确许可。旧 S1→S3 链已到终局，不因其曾获自动续跑许可而覆盖本计划的新实验。

只操作本项目；外部 LeRobot 中已经明确指定的模型、环境与生产解释器仅只读使用。不改其他项目、不升级依赖、不自动下载新权重、不删除历史 checkpoint、不重新采集旧 RC1、不补其七个缺失回合。保护当前工作树，不自动 reset、clean 或覆盖旧文件。

最新索引并非真相优先级最高。顺序是：用户当前目标与相应授权 → 冻结合同及其事前修订 → 原始运行收据 → 经核验的分析 → 摘要/入口。发生冲突时保留两者并出勘误，而不是强行选一个让流程变绿。

## 1. 分阶段总表

| 任务 | 具体作用 | 运行级别 | 完成后下一动作 |
|---|---|---|---|
| G00 | 收口最新链与 RC0 门判据冲突，更新人可读状态 | CPU 离线 | 不重做 A00–A09；交 G01 |
| G01 | 找到真实可用的 ACT、Diffusion 与新 ACT checkpoint，明确合同和大小 | CPU 离线 | 有可比较资产才交 G02 |
| G02 | 实现计时、质量对比和成本记录工具；冻结首个测量协议 | CPU 离线；真实前缀另需许可 | `READY_FOR_MEASUREMENT`，不是完成研究 |
| G03 | 同机测量现成策略质量、batch=1 延迟和大小 | 有界 GPU 测量＋仿真 | 选一条路线，不能三路自动发车 |
| G04 | 合格教师的少步对照与蒸馏实现准入 | 先离线；真实推理另授权 | 少步已够用则交付；否则选一个蒸馏方案 |
| G05 | 单一压缩候选与必要对照的开发比较 | 另行定额授权 | 通过才设计确认；失败关闭本版 |
| G06 | 新材料上的冻结确认与模型打包 | 先功效/成本设计，再授权 | 完整正向或负向终局 |
| G07 | 交付和范围说明 | 文档/软件 | 一个明确入口和使用边界，不留自动扩张任务 |

每个任务都可以结束于具体阻塞或有限负结果。`CODE_ACCEPTED`、`RUN_COMPLETE`、`QUALITY_ACCEPTED`、`COMPRESSION_ACCEPTED`、`CONFIRMED` 分开，不以一个 PASS 代替全部。

## 2. G00：一次性终局对账，不再开全仓审计循环

### 输入

必读最新版：
- `reports/l1_s1_s2_s3_chain_20261001/CHAIN_FINAL.json`
- `runs/l1_rc0_replication_v2_ef603edb6933/{ANALYSIS.json,CAMPAIGN_CONFIG.json,FREEZE.json}`
- `scripts/l1_rc0_replication_v2_operations.py`
- `research/generalization/rc0_replication_v2.py`
- `extensions/manipulation_lab/reports/c_base_competence_v2_20261001/S2_DECISION.json`
- `reports/l1_m00_admission_20261001/M00_LICENSING.json`
- `reports/research_audit_20261001/rev_001/ADDENDUM_A05_INSTALLED_LATENT_PATH.md`

### 执行步骤

1. 保存当前项目身份、Git 差异与相关运行状态。确认没有活跃 worker 使用待修改入口。不能由终局文件直接推断整台 GPU 空闲。
2. 用独立、只读解析器读取 RC0 复验 40 个 gate 及对应计划成员；重新计算每条件、每队列×种子、每队列和总体差值。缺失或无法验真的收据单列，不能用 ANALYSIS 的摘要补齐。
3. 逐条枚举冻结 gate，确保每个字段均有明确实现、计算值及判定。重点是 `require_each_seed_dG_positive`。回查冻结前计划、修订和配置，确定它指每个队列内的种子，还是跨队列平均的种子。
4. 若事前定义是四个队列×种子差值均正，记录 `[10.5, 8, -3.5, 10]`，这一项失败。若存在明确事前证据定义为跨队列种子平均，则按该定义补检。没有事前可裁决定义时，写 `GATE_SEMANTICS_UNRESOLVED`；不能用结果好坏选解释。
5. 保留原 `POSITIVE_DEV_REPLICATION` 输出和原分析字节；在新目录写 `DECISION_ADDENDUM.json`，说明“平均正效应”与“全部注册门是否通过”是两件事。修分析器需要新增针对性测试，不能热改旧 run。
6. 核查 RC0 两队列真实 train ID、来源条件和权重，说明它们不是原提案的纯 home 支持分布；新数据影响实验范围，而不使已观察数字自动作废。
7. 成本表分别列训练、评测、采集、准备、计时、失败尝试与未知项。7.10369h 只能在目前可核对范围内称训练＋评测账本；缺成本不能写零。
8. 更新 `plans/LATEST.md`、轨道索引和一页 `CURRENT_STATE.md`，优先显示终局事实。保留历史段落，明确“论文轨道 S1”与“运行链 S1”不同。

### 输出与验收

拟新增 `reports/deployment_direction_20261002/rev_001/`：
`CURRENT_STATE.md`、`RC0_GATE_AUDIT.json`、`DECISION_ADDENDUM.json`、`COST_SCOPE.md`、`INDEX_UPDATE_NOTE.md`。

验收应包括：数字与本文算术附件一致或逐项解释差异；所有冻结 gate 都被消费，未知 gate 字段导致拒绝而非忽略；故意植入一项负种子、缺单元、预算超限后均不能输出全门通过；原冻结产物未变。对 `each_seed` 两种解释分别测试，但只能绑定事前认可的那一种。

**终点：**这次对账有结论或明确无法恢复的证据缺口，就结束。不追加种子，不重新跑复验，不把全项目代码阅读列为接下来每一步的前置条件。

## 3. G01：教师与部署资产清单

### 先查实际资产，不先训练

已核实 `src/spatial/core.py:source_files()` 指向以下历史资源，须由本地执行器再验证存在性、许可和哈希：

```text
C:/Users/28389/Desktop/lerobot/so101-workspace/work/outputs/01-new-stage/training/act/checkpoints_2026-08-27_23-14/final_model
C:/Users/28389/Desktop/lerobot/so101-workspace/work/models/so100-pusht-diffusion
```

本项目的新 ACT 参考是 `runs/l1_rc0_replication_v2_ef603edb6933/train_*` 中的固定最终 checkpoint。它们不自动成为合格教师，也不能按本轮已见结果挑最好一个再冒充未经选择的模型。

### 每个模型必须记录

```text
model_id, task_id, weights_path, weights_sha256, config_sha256
training_data_provenance, exposure_role, checkpoint_selection_rule
input_keys, shape, camera_order, observation_history
action_units, frame, horizon, executed_chunk_length, queue_reset_rule
preprocess_path, postprocess_path, normalization_stats_sha256
inference_sampler, training_noise_timesteps, actual_sampling_steps, measured_NFE
parameter_count, inference_weights_bytes, dtype
installed_library_versions, relevant_source_hashes
loadable, comparable, blocked_reason
```

`training_noise_timesteps` 与实际采样步数/NFE 分开。队列弹出一次动作不一定产生一次网络前向。Diffusion 可能使用两帧历史，而 ACT 使用一帧；现成系统选型可以保留这种差别，但必须披露，不能叫等信息架构消融。

模型大小只统计部署需要的权重和配置，不把优化器/RNG 恢复状态算进去；参数量同时报告视觉编码器和动作头。没有 loadable 权重就不能用目录名估算参数数目。加载只限已验证的本地可信 checkpoint；不执行不明来源的 pickle。

### 固定第一轮候选范围

默认首轮只纳入历史 ACT A0 和历史 Diffusion 两个可用实例。这是现成系统选型，不是架构排名，也不是必须再训练一批新教师。新 RC0 模型仅在事前说明“为什么它属于拟部署方案”并绑定唯一选择规则后加入新版本，不能无限增加候选。

资产缺失时先输出 `ASSET_UNAVAILABLE` 和缺失路径，不静默用低能力 checkpoint 替换，不把恢复下载/训练自动算进现有预算。

### 验收

输出 `MODEL_CATALOG.json`、`OBSERVATION_ACTION_TABLE.md`、`CHECKPOINT_AVAILABILITY.md`。改变输入维度、统计、权重或动作 frame 的假 fixture 应被拒绝；重读同一字节清单结果一致。只盘点必要资产，不重新读取全部历史视频和 run。

## 4. G02：实现小型测量工具并冻结协议

### 拟新增位置——不是本轮已存在的命令

建议在新命名空间开发：
`research/deployment_efficiency/`、`tests/deployment_efficiency/`、`scripts/deployment_efficiency.py`。

可复用已有日志、STOP、锁与写入工具，避免改变历史训练导入闭包。以下为实现接口要求，不得直接对用户宣称已经可执行：

```text
inspect-models --catalog ...
validate-protocol --protocol ...
benchmark-latency --protocol ... --authorization ...
evaluate-fixed-models --protocol ... --authorization ...
analyse --run ...
status --run ...
```

无参数只展示帮助；inspect/validate/analyse/status 不发车。运行命令必须检查任务、预算、源字节和对应许可。重复进入不重复已提交单元；父级状态由子收据推导，预算中断不能转换为完成。运行入口准备好再生成 BAT，监控只读，关闭监控不影响 worker。

### 延迟口径

主性能测量采用 `batch=1`，模型在 eval/inference 模式：
- `chunk_decision_ms`：从已准备好的原始观察张量进入预处理开始，到反归一化并解码为可执行物理动作片段结束。包含相关传输和同步，不包含相机/仿真渲染。
- `queue_pop_ms`：已有动作队列弹出动作的开销，单列，绝不能替代 full-chunk 延迟。
- `cold_start_ms`：加载/首次初始化单列。
- `peak_allocated_bytes`、`peak_reserved_bytes`、进程显存、设备状态、dtype、实际 NFE。
- 主表显示 p50、p95、最大值、超过 100ms 的比例；每个原始测量值都保留。

CUDA 计时前后同步；不能只测异步提交耗时。若使用 CUDA events，另计主机预处理/后处理，不把纯 kernel 时间写成端到端时间。两种计时要有各自字段。

预案为每模型每轮 20 个 warm-up、100 个完整片段测量，共 3 轮。输入取固定的已暴露训练/开发观察集合，按片段和帧 ID 固定，不取确认帧；每次测量必须真实触发新片段预测，不能只反复从队列取动作。轮次顺序在前缀前冻结，记录温度、功率/频率与其他负载，避免只把热机更慢归因模型。

现有仿真可能等待推理而不推进模拟时间，因此“仿真闭环成功”和“真实 10Hz 下可运行”是两个结论。先分别报告；除非额外实现、验证并授权延迟/动作陈旧模型，不宣称已经通过实时闭环验证。

### 首个测量协议 P-EVAL-V1（建议）

在 G01 两个模型可比的前提下：
- 任务：现有 MuJoCo 机器人臂 PushT。
- 条件：home，joint x/y ±20mm，沿用本地成功定义，不改成别的 PushT benchmark。
- 两模型共享 25 个新的、注册无碰撞的基础 reset，五条件同源；两模型共 250 个计划 episode。
- 每个实例沿用其冻结历史执行模式，显式记录动作 horizon/执行长度/观察历史。不得将其伪装成纯架构差异。
- 神经推理种子和环境 reset 种子分字段，Diffusion 不重复直到成功。
- 质量主表为每条件率、home 与四 shifted 等权平均、配对输赢、失败类型；不以 episode 总墙钟衡量神经网络加速。

建议申请 **最多 3 active hours** 的首个测量预算，包含真实计时前缀、加载、评测与失败尝试。这只是支出上限建议，不是耗时预测或已授许可。前缀需许可并计费；完成前缀后，用实测保守投影决定完整 250 episode 能否在剩余额度内完成。不能完成则在首次正式质量读数前退回新版本，不删掉慢模型或失败条件。

教师“够好”的研究筛查建议：home 至少 60% 点估计，四 shifted 均值至少 40%，且无条件低于 20%。这是防止压缩完全不具任务能力模型的拟议筛查，不是最终 80% 产品目标或统计可靠性证书。最终绝对产品目标和模型资源上限必须在正式测量前写进目标合同；未接受时只能报告探索性选型，不能宣布产品通过。

### 自动验收

使用假时钟与 mock device 检验：GPU sync 被调用、100 次测量对应 100 次 full-chunk 前向、queue-pop 不混入、单位正确、冷启动和 warm-up 独立、延迟分位数可复算。无授权、无权重、部分单元、source drift、STOP、缺预算均拒绝运行。

真实前向与显存验证只能在获准的工程前缀中进行；CPU mock PASS 不等于本机真实 GPU 可行。G02 结束输出 `MEASUREMENT_PROTOCOL.json`、`CPU_TEST_REPORT.json`、`LAUNCH_REQUEST.md` 与经验证的确切命令，停在等待测量许可的状态。

## 5. G03：根据现成策略的实测结果只选择一条路径

按冻结协议一次执行并分析。用于选择的结果今后是开发资料，不再称盲测。

### 决策顺序

1. **ACT 满足质量、延迟和大小要求：**交付 ACT；记录蒸馏无必要。不存在“必须用上 Diffusion 才算完成”的规定。
2. **ACT 质量够，大小仍超要求：**选择 ACT 为教师，只研究一个紧凑学生，不默认开启 Diffusion 蒸馏。
3. **Diffusion 质量值得保留，ACT 不满足质量要求或有明确质量差距，且 Diffusion 超出延迟要求：**进入 G04。
4. **两者均不满足最低教师质量筛查：**输出 `NO_QUALIFIED_TEACHER_AT_CURRENT_SCOPE`。只允许另行提出一个有证据支持的 PushT 学习修复问题；不压缩低能力学生、不同时启动 CubePlace。
5. **两者质量相近且已满足需求：**按预先声明的资源要求选择，而不是追求显著差异或新的融合结构。

“谁质量更好”以固定任务域和实例为限；历史训练数据不同，不能得出算法家族整体胜负。选择教师可以基于开发结果，但确认必须用未参与选择的新材料。

输出 `PORTFOLIO_RESULTS.json`、`LATENCY_QUALITY_SIZE.md`、`TEACHER_SELECTION.json`，含所有候选和失败，不只保留最优者。

## 6. G04：先做不重训的少步对照，再选择一种蒸馏

只在 G03 选出 Diffusion 教师时适用。其他路线不能强行进入此任务。

### 少步推理对照

先审查本地 scheduler 与权重参数化的兼容性，固定原教师配置和最多一个少步配置。候选采样器、步数和随机性必须在新质量评估前冻结。不能把训练噪声的 100 个时间步改成一个数字就假定得到合法少步推理，更不能用其他任务论文默认值替代本地测试。

少步配置的速度和质量用相同口径重新测量；它不是额外模型训练，但仍是新推理方案和新的 GPU 工作。原教师和少步配置共享新一轮 reset，不能拼接不同 reset 下的结果作配对统计。

若少步已经满足需求，交付少步策略并关闭蒸馏支出。不允许为了论文叙事把简单强基线排除掉。

### 蒸馏实现选择

原始 OneDP 与本地 DDPM 路线有可比性，优先作实现级核验，但不自动承诺复现成功。[R03] 要核对条件编码器、epsilon/x0 参数化、噪声时间标度、动作归一化、历史帧、chunk anchor 和采样 schedule。

首版只选择一个已知蒸馏实现。若采用 OneDP-S，其教师、生成器和辅助 score 的显存都计入；若采用 OneDP-D，披露确定性带来的表达范围改变。缓存教师的固定目标可以用于监督模仿基线，但不能静默替代需要对学生当前动作查询 score 的目标。

禁止把“直接拟合教师动作”的实现命名为已完整复现 OneDP。后者的分布匹配梯度和训练过程必须与选定原文/版本对应。Consistency Policy 和 One-Step Flow Policy 仅作边界参考，不同时建立三个算法分支。[R04–R05]

### 明确快与小

`ACCELERATION_ONLY`：先保持教师同型结构，压缩推理步数，只承诺测量计算成本，不宣称参数减少。  
`PARAMETER_COMPRESSION`：确需模型更小时，另冻结一个紧凑学生架构；它需要同架构、相同输入的直接 BC 对照。

在正式训练前选定一个模式。不得把两个模式合在同一试验中解释成单因素，也不得在同型单步策略成功后声称“小模型交付”。

## 7. G05：有界开发比较——可执行合同而非无限调参

这里给出完整准入条件；具体蒸馏步数/架构依 G01/G04 的真实接口绑定，不捏造当前不存在的可运行命令。

### 一次开发版本至少冻结

```text
protocol_id, parent_protocol_id, task_contract_hash
selected_teacher_id + weights/config/source hashes
mode = ACCELERATION_ONLY | PARAMETER_COMPRESSION
algorithm_version, student_architecture, optimizer, scheduler_total_updates
dataset_ids, source_families, split_exposure, sampler_sequence_hash
teacher_target_rule, teacher_rng_rule, target_cache_hash or online_query_rule
preprocessing, normalization, chunk_frame, padding_masks, action_limits
training_seed_list, final_checkpoint_rule
evaluation_resets, conditions, metrics, complete_and_missing_rules
primary_comparator, quality_margin, latency_gate, parameter_gate
active_budget_cap, peak_vram_gate, disk_reserve, technical_retry_policy
authorization_reference
```

首版推荐两个预先指定学生训练种子。训练数据只来自固定的 train 材料；已用于 G03 的评测状态不能偷偷变成蒸馏样本。需要新数据时将采集另列有上限的组成部分。

### 对照不省略

- 加速模式：冻结原教师与 G04 的少步基线是主要成本/质量参照；新学生两个种子。不需要为了形式另训一个不同架构 BC，但不能把 warm-start 与随机初始化比较说成纯蒸馏效果。
- 参数压缩模式：同一个紧凑架构的 `BC_ONLY` 与 `DISTILLED`，各两个种子，共四学生；共用初始化配对规则、样本序列、预处理、更新上限和主评测 reset。原教师也在同一评测窗口上运行，以验证能力保留。
- 匹配 update 不等于匹配总算力。教师查询、额外 forward、缓存准备和少步筛查全部入账，至少同时报告更新数、样本曝光、活跃时间与查询数。

蒸馏不是让学生访问 object/target 真值。教师曾用什么数据训练与学生当前输入什么信息是两份合同。教师应冻结、eval、不接收专家未来动作作为部署输入，参数梯度为 None；学生输出与教师标签必须在同一物理单位/片段坐标下比较。相对表示一个 chunk 一个 anchor；教师/学生观察历史不一致时不能宣称等信息压缩。

### 数学与软件验收

若采用监督动作蒸馏基线，显式区分专家动作 \(a^E\) 与教师预测 \(a^T\)，定义
\(L=(1-\alpha)L_E+\alpha L_T\)，并在看闭环结果前冻结 alpha；BC_ONLY 是同样数据的 alpha=0。对所有 loss 用两侧有效 padding 的明确定义，记录物理量/归一化空间，不能跨样本错误广播。此公式只定义基线，不替代 OneDP 的算法。

多模态教师的多个动作样本不能直接平均成“专家动作”，除非该平均规则本来就是注册干预，并接受其可能破坏有效轨迹的后果。固定噪声 ID 可用于可复算监督样本；它不是证明保留了完整教师分布。

测试应覆盖：变更专家 action 不改变部署预测；教师无梯度且权重不变；归一化恰一次；尾端 padding 不影响有效 loss；正确重置观察/动作队列；暂停恢复重现样本/RNG/优化器进度；改变已冻结字节拒绝恢复。

### 成本与结束点

G05 的真实 cap、更新数和评测量须在实测工程前缀后同时冻结。默认不继承旧 15h/2h/8h 额度，不给尚未测量的蒸馏路径编造成本。前缀必须有单独许可；计费且保存。无可承受的完整比较方案时，结束为 `NOT_ADMISSIBLE_WITH_CURRENT_RESOURCES`，不缩掉必要对照。

开发建议门沿用附件 01 的新提案：相对教师 home/shift 差不低于 −5pp、full-chunk 延迟至少改善2倍；若主张小参数，参数与部署权重均不超过教师50%。只是方向筛查，不是统计非劣证明；还要并列报告绝对质量是否满足最终目标。

未通过即关闭该版；不加第三种子、不挑中间最好 checkpoint、不看正式结果后调 alpha/lambda/NFE。确有新的错误修复或新证据，要新版本且保留失败。

## 8. G06：独立确认与 G07 交付

### 先设计，后解封

确认只对一个已冻结方案。需提前说明主张对象：
- 只确认一个固定部署 checkpoint：在新 reset 上验证该实例，不冒充对训练随机性的结论。
- 声称训练/蒸馏方法可重复：需要新学生训练种子；涉及数据分布变化时，还需要独立训练队列，不能用同一数据池的多次 rollout 替代。

用开发记录完成可负担的精度/功效模拟后，绑定队列数、训练种子数、每条件 reset 数以及非劣界限。不能先跑确认集再决定样本量。少量队列不能依靠 bootstrap 名称获得保证。

质量、延迟、模型大小和成本需一起验收。若最终目标要求每个条件成功率至少80%，应报告每条件区间；如果只能达到平均80%，不能改口成“所有位置可靠80%”。低能力教师的相对非劣不能代替绝对成功率。

### 最终交付清单

`MODEL_CARD.md`、部署权重与校验、明确 config、输入/动作接口、离线可运行入口、只读监控、停止/恢复说明、逐条件结果、原始延迟样本、资源表、已知失败、许可证与来源、复现命令。

权重只从本任务许可的资产导出；本计划书不授权向外公开发布。实机未验证则写 simulation-only。没有实机安全、急停、碰撞边界和监督安排时，不执行真实机器人运动。

最终状态可为：
`DELIVERED_EXISTING_POLICY`、`DELIVERED_ACCELERATED_POLICY`、
`DELIVERED_COMPACT_POLICY`、`DEV_RESULT_NOT_PRODUCT_QUALIFIED`、
`CLOSED_NEGATIVE_RESULT`、`BLOCKED_WITH_PRESERVED_EVIDENCE`。

软件流程完整交付与科学正结果分开，不能为了达到最后一页而伪造能力。

## 9. 每次给用户的汇报模板

只回答五句话，不再堆编号：

```text
现在目标：……
这一轮实际完成：……
模型能力到哪里：成功率……；延迟……；大小……；尚未测量的项……
与目标还差什么：……
唯一下一步：……；预算/许可边界……
```

旧论文事务不阻塞模型开发；CubePlace 仅在 PushT 主线有可用结果且有明确跨任务问题时重新安排。不能因“它也是长期目标”自动恢复并列大矩阵。

## 10. 可直接交给本地 Agent 的第一工作包

> 将本计划包保存为 `plans/20261002_goal_reset/` 的新版本，目录已占用则使用不覆盖的版本后缀。只领取 G00–G02：核对 2026-10-02 终局链，离线裁决 RC0 复验 gate 字段遗漏和数据支持变化；盘点现成 ACT／Diffusion 及相关 checkpoint；实现、CPU 验收并冻结 batch=1 延迟与固定模型闭环对比工具。复用既有控制和日志，不重建平台，不重做已完成的 A00–A09。保留原始分析、旧授权和工作树；不启动 GPU、采集、rollout、蒸馏训练或实机，不续跑旧 RC1/CubePlace。交付 CURRENT_STATE、gate 勘误、MODEL_CATALOG、测量协议、测试证据和真实可运行命令；停在 READY_FOR_MEASUREMENT 或具体 BLOCKED 状态。后续真实测速与比较使用新身份和明确许可。
