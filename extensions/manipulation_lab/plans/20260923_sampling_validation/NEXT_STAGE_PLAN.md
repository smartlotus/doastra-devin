# CubePlace 下一阶段：运动感知采样的有界开发对照

日期：2026-09-23。性质：分析与开发交接计划，不是正式研究发车指令。
首稿生成时只完成了分析计划；后续执行记录以本节和 `reports/sampling_validation_20260923/analysis_001/` 为准。

## 执行修订记录

- 最新执行方已完成 S0–S3；S4于用户明确支线隔离、N9主线暂停后完成规格冻结。冻结版见 `reports/sampling_validation_20260923/analysis_004/EXPERIMENT_SPEC.json`，交付记录见同目录 `DELIVERY.md`。P4双臂训练及S5–S7尚未运行。
- `diag_002/PHASE_AXIS.csv` 实测为 1,664 行，即 52 个 train/validation episode × 8 个 phase × 4 个 action axis；当前文件缺少 episode_id，不能当成聚合表。已从 `CHUNK_PREDICTIONS.csv` offset 0 生成 episode-keyed 表和样本加权汇总表，输出在 `reports/sampling_validation_20260923/analysis_001/`。
- 最近 18 项 test-learning 包含一个 4-update CPU ACT 恢复对照和一个不渲染的 MuJoCo 几何/reset 检查。已更正 `diag_002/TEST_EVIDENCE.md`，不再称测试套件“没有 optimizer 或 simulator”。
- 用户告知 N9 当前未运行、资源空闲；该声明由用户提供，执行方未独立读取 N9 状态。既有“不触碰 N9”边界仍有效，P4–S7 不得调用会访问主线 STOP/lock/process 的 preflight。
- S2 实现约束：旧 uniform 调用必须保持原 episode/frame RNG 调用次序；新 sampler 独立 RNG，subset、候选 M、阈值、窗口、分支概率与 seed 进入 manifest/checkpoint；训练 trace 记录每个 update 的 episode ID 与起点。subset校验还会重算episode帧数、动作哈希、移动帧数与候选数，防止摘要和源数据脱节。
- S3 已通过：8项sampler合同测试、14项operator测试和1项短CPU恢复夹具均通过。该夹具共4个CPU优化更新，不代表P4 arm，也不验证采样收益；精确命令和耗时见 `reports/sampling_validation_20260923/analysis_001/TEST_EVIDENCE.md`。
- 初版草稿中的85201/85202/85203曾是候选值；S4已在支线 `.runtime/training` 与已知历史ACT训练run的manifest/report中完成精确seed审计（12份记录、无冲突），并冻结到analysis_004。若训练代码或环境身份变化，启动optimizer前必须另写新版本规格和identity。
- 用户最新明确要求：夹取支线与N9主线完全分离，当前N9主线暂停。S4仅做branch worker lock/GPU使用核验、seed审计和初始化，不查询主线STOP/进程、不修改主线；S5需先消除当前支线runtime对父项目STOP/campaign.lock/全局Python进程枚举的依赖，再做支线局部验证和GPU即时核验。
- 2026-09-23后续执行：已按第8节整理 `reports/sampling_validation_20260923/analysis_001/EXPERIMENT_SPEC.json` 的不可变资源阻塞草稿。用户空闲状态声明仍未独立核验，种子审计未执行，初始化hash与run路径未分配；没有启动P4或读取/修改N9。
- 2026-09-23 S4只读资源门检查：项目根 `STOP` 存在；campaign lock与支线worker lock不存在；24个Python进程中有3个非观察进程的命令行命中`n9`标记；GPU利用率为0，但有compute-app条目。按第8节保持阻塞，不清除STOP、不查看完整命令行、不停止进程、不冻结规格。摘要见 `reports/sampling_validation_20260923/analysis_002/RESOURCE_GATE_CHECK.json`。
- 2026-09-23 22:18+08重查：项目根 `STOP` 仍存在；23个Python进程中3个非观察进程的参数basename含`n9`。GPU利用率仍为0，但资源门仍失败。完整命令行未保存，任何进程均未操作；见 `reports/sampling_validation_20260923/analysis_003/RESOURCE_GATE_RECHECK.json`。

## 1. 执行摘要与目标

上一阶段已完成主要接口检查和全 train/validation 教师帧诊断。下一步不重新执行旧计划 P1/P2，也不直接扩训练或跑空间矩阵；先补齐诊断产物的可追溯细节，再实现并验证一个候选变量：**chunk 起点的采样分布**。

固定一个训练 episode，比对 uniform 与 motion-balanced 两个训练 arm；模型、动作、观测、归一化、初始化、优化器和预算全部保持一致。该实验回答：在同一小数据拟合问题中，提高水平运动相关 chunk 的采样概率，是否改善实际执行段的 dx/dy 预测？

这是候选解释的可证伪检查，不是已确认根因的修复。若出现代码缺陷，必须先单独修复并记录，不能把接口修复和采样干预混为一个变量。学生闭环学会、空间泛化有效、科研新颖性均不属于本阶段可自动宣布的结果。

本计划承接 [上一执行计划](../20260923_learning_repair/EXECUTION_PLAN.md)，以 [diag_002 交付](../../reports/learning_repair_20260923/diag_002/DELIVERY.md)为当前诊断入口。冲突时以用户当前指令、AGENTS、原始输入与本计划明确的新判定口径为准，旧报告不覆盖。

## 2. 精确路径与读取边界

```text
PROJECT = C:/Users/28389/Desktop/doastraforgpt
LAB     = C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab
PLAN    = LAB/plans/20260923_sampling_validation/NEXT_STAGE_PLAN.md
DIAG    = LAB/reports/learning_repair_20260923/diag_002
DATASET = LAB/datasets/cube_place_cohort_a
OLD_CKPT= LAB/runs/training/cube_place_act_a/checkpoints/step_003000
```

上面的 LAB 等是文档路径缩写，不是自动存在的环境变量。命令从 PROJECT 执行；模块 CLI 的 dataset/run 参数由模块按 LAB 解释。

先读根 `AGENTS.md`、`docs/AGENT_WORKFLOW.md`、`docs/RESEARCH_TRACKS.md`。本支线属于 L1，不修改 S1 论文。然后只读以下相关文件：

- DIAG 下 `BASELINE.json`、`CONTRACT_AUDIT.json`、`TEACHER_DIAGNOSTICS.json`、`LOSS_SEMANTICS.json`、`HYPOTHESIS.md`、`METHODS.md`、`TEST_EVIDENCE.md`。
- LAB 下 `scripts/diagnose_policy_20260923.py`、`src/manipulation_lab/{dataset,learning,evaluation,storage,runtime}.py`，按需要读 `operator.py`、`telemetry.py`。
- LAB 下 `tests_learning/test_dataset_recovery.py`、`test_policy_diagnostics.py`、`test_data_learning.py`。
- CSV 对账只读取明确的 `CHUNK_PREDICTIONS.csv`、`CHUNK_OFFSET.csv`、`PER_EPISODE.csv`、`PHASE_AXIS.csv`；不扫描全部 runs。phase修正版在 `reports/sampling_validation_20260923/analysis_001/`，不覆盖 diag_002 原文件。

本次规划时 HEAD 为 `388b0953c412d550a5c9d2be745530a8552c2e5e`。用户的两个数据恢复 mock 修复仍未提交；新增诊断脚本、测试、报告和旧计划也有未跟踪文件。保留所有这些工作，不自动提交、stash、reset、清理 N9 产物或重建环境。

最新交付明确记录执行方曾受“不得检查 N9 状态、锁、进程”的边界约束。本计划不撤销该边界；若当前执行会话仍适用，不得通过 generic preflight、测试或全进程枚举间接读取 N9。也不能仅相信一份静态“GPU空闲”文字就启动共享资源计算。资源冲突处理见第8节。

## 3. 已得到的阶段结果

### 3.1 保留的真实任务结果

- 原独立 SO100/MuJoCo 环境与专家、数据、ACT、评估、运行控制链路已实现。
- 64/64 专家示范成功；分区为40 train /12 validation /12 held-out test。
- 原 ACT 3,000 updates 完成；验证 L1 0.987763 → 0.365184。
- 原闭环训练前0/20、训练后0/20；训练后均超时，没有双侧夹持或抬升。没有新的学习成功证据。

### 3.2 新诊断已经排除/发现了什么

`diag_002`覆盖40条训练轨迹3,552帧、12条验证轨迹1,061帧，所有有效chunk offset 0–15；对应逐预测CSV有52,032条train和15,536条validation记录。本次规划直接从该CSV的offset0重算下表，没有执行模型推理：

| 分区/轴 | policy raw MAE | 零动作 MAE | 运动帧数 | 运动帧 MAE |
|---|---:|---:|---:|---:|
| train dx | 0.037702 | 0.036208 | 154 | 0.825125 |
| train dy | 0.150311 | 0.148636 | 553 | 0.950816 |
| validation dx | 0.039694 | 0.038198 | 47 | 0.854277 |
| validation dy | 0.149938 | 0.148282 | 164 | 0.957215 |

“运动帧”指 `abs(target)>0.2`，只是诊断分层，不是物理成功阈值。水平轴预测未优于零动作，不能被更好的 dz/gripper 或全局L1掩盖。

P1 对时间索引、缓存、训练集统计、预处理输入等价、chunk padding与真实ACT四步队列/reset的检查通过：输入差异0，动作归一化往返约1e-7量级。结论是“这些检查未建立实现缺陷”，不是“所有模型/数据问题都已排除”。

ACT训练L1的padding为零贡献但分母仍包含padding位置；当前均匀起点下平均有效比例约0.9155，存在约8.45%的尾部权重差异。它不足以单独解释水平近零；本轮不要顺手改loss归约或KL权重。

竞争解释仍存在：

- 水平动作稀疏：train dx运动约4.34%，dy约15.57%，两者训练中位数为0。
- 八个中点观测的小范围打乱试验中，state/RGB敏感性很低；不能外推为所有场景完全不使用输入。
- command target是累加控制状态，没有进入学生观测；与实际ee的误差约为train z平均3.67mm、transport y平均4.83mm。它是可观测性候选，不是已证实缺陷。
- 带动作标签的posterior probe平均KL约0.00018，不能据此宣称潜变量塌缩，也不能作为部署学生预测。

diag_001读取过test的源/缓存做完整性核对，没有test预测或指标；diag_002只读取train/validation样本、test只用成员元数据。保留这项访问历史，不把“从未读取过test”作为结论。

## 4. 先做小范围证据整理，不重复昂贵诊断

本次代码/文件核查发现的两项证据整理已完成：

1. `PHASE_AXIS.csv`有1,664行，但表头没有episode_id，实际是52个episode各自的phase/axis行，不是全局聚合。已从 `CHUNK_PREDICTIONS.csv` offset0重新生成 `PHASE_AXIS_BY_EPISODE.csv` 与 `PHASE_AXIS_AGGREGATE.csv`。后者按样本逐帧计算微平均，同时记录样本帧数、episode数及等episode宏平均，见 `reports/sampling_validation_20260923/analysis_001/`。
2. TEST_EVIDENCE已更正：18项测试包括4-update CPU ACT optimizer/recovery对照和不渲染MuJoCo几何/reset检查；训练夹具mock了模块preflight/stop，未启动GPU、renderer、正式评估或N9。不能称为“没有optimizer或simulator”。

另纠正诊断脚本 cautions 中“12 old home reset seeds”口径：12是held-out示范分区成员数；历史baseline/home评估分别用了20个reset，seed为840000–840019。新脚本的后续输出已更正；旧JSON不覆盖。

产物写入新的 `LAB/reports/sampling_validation_20260923/<id>/`：`EVIDENCE_RECONCILIATION.md`、两个phase CSV及其输入hash。旧diag_002原样保留。直接聚合旧CSV即可，不重跑52条教师推理。

## 5. 实现要求：唯一变量为起点采样

### 5.1 选择与冻结

固定原train ID：`078b9f6ad66e1d92a7bc`，seed `830005`，88个有效动作帧。它是字典序最小train成员，只有3个dx和14个dy运动帧。执行时重新核对ID属于原train、源hash和长度一致；不因难学而换episode。

使用新subset manifest `reports/sampling_validation_20260923/analysis_001/SUBSET_AND_CANDIDATES.json`引用原bundle，不修改原split、文件或40条train统计量。manifest包含候选M、source action hash和dataset bundle hash。统一从随机初始化开始，不从原step_003000继续训练。旧模型只作背景，不作为这两个新arm的同预算对照。

固定配方候选（共享资源门通过后、首次optimizer update前写入独立 `EXPERIMENT_SPEC.json`，之后不得依据结果调整）：

```json
{
  "common_train_spec": {
    "purpose": "development_only",
    "train_subset_manifest": "reports/sampling_validation_20260923/analysis_001/SUBSET_AND_CANDIDATES.json",
    "updates": 500,
    "max_seconds": 300,
    "batch_size": 4,
    "learning_rate": 0.0001,
    "seed": 85201,
    "sampler_seed": 85202,
    "chunk_size": 16,
    "action_steps": 4,
    "dim_model": 128,
    "encoder_layers": 2,
    "checkpoint_every": 100,
    "device": "cuda",
    "movement_threshold": 0.2,
    "movement_window": 4,
    "motion_branch_probability": 0.5
  },
  "normalization": "original_40_train_statistics",
  "initialization": "random_resnet18_random_act_no_download",
  "arms": [
    {"name": "uniform", "sampling_mode": "uniform"},
    {"name": "motion_balanced", "sampling_mode": "motion_balanced"}
  ],
  "arm_order_seed": 85203
}
```

`train_subset_manifest`引用原40条train中的固定成员，不生成或改写bundle，不重算统计量。候选seed 85101/85102已被短CPU恢复测试使用，不能用于P4；当前提议值为model seed 85201、sampler seed 85202、arm order seed 85203。执行前只审计本模块关联记录并冻结；若冲突，在看新结果前另定。sampler_seed与模型Torch RNG分离。common spec与arm sampling_mode合并后分别生成两份train config，除此字段外需完全相同。运行默认CUDA，但必须先满足第8节；如改CPU则在两个arm启动前统一冻结，并承认既有时间预估不适用。不能跑完一个arm后换另一个的设备。

### 5.2 采样定义必须可重现

对长度T的episode，合法起点为 `0..T-1`。候选集合：

```text
M = {t | 存在 k∈{0,1,2,3}，t+k<T，
         abs(action[t+k,dx])>0.2 或 abs(action[t+k,dy])>0.2}
```

- uniform：每个合法起点等概率；保持旧默认算法及其RNG调用顺序，旧配置不被悄悄改变。
- motion_balanced：每个batch样本独立抽Bernoulli(0.5)，运动分支从M等概率抽，另一分支从全部合法起点等概率抽。
- 50/50指分支概率，**不是最终移动/静止样本各半**。均匀分支也可能抽到M：`P(t∈M)=0.5+0.5*|M|/T`。对每个t属于M，概率为 `0.5/T+0.5/|M|`；其余为`0.5/T`。
- 不把尾部padding复制动作当作有效未来运动；动作阈值基于原始动作、归一化前判定。
- 本对照M为空时直接拒绝并报告，不静默退化成uniform。以后通用多episode支持如需fallback，应另有明确合同，本轮不扩展。
- subset来源、M成员、M哈希、采样算法版本、模式、阈值、窗口、概率、rng state进入manifest/checkpoint与恢复校验。

建议最小改动：在支线dataset/learning增加可选sampler配置或小型sampler类；默认仍为uniform，subset默认None。不要改只读LeRobot、loss、模型骨干、VAE设置、动作语义、env、专家或成功判据。测试能读出每批选择的实际episode/t，而不仅是一个难以审计的batch hash；记录全500步索引或可重放日志。

两个arm模型初始化后的完整参数hash必须相同；数据排序、stats、归一化、样本总量、更新数、优化器超参、checkpoint规则一致。sampler使用独立局部RNG，不能消耗模型/VAE的Torch RNG从而混入第二个变量。若需要改训练配置结构，旧checkpoint读取采用显式legacy默认映射，新run身份体现新字段；绝不修改历史manifest为新schema。

## 6. 评价设计与有限结论

### 6.1 主评价集

每个arm在最终step_000500上，用所选88帧的每个合法起点作同样的离线评估，保持天然分布，不能用motion-balanced抽样来评价自身。保存全部有效offset0–15预测；主指标只用每起点前四步有效目标，即实际执行段0–3。尾部无效位置不进入分母。

对dx、dy分别定义：

```text
moving = abs(target_axis) > 0.2
E_axis = mean(abs(prediction_raw_axis-target_axis) | moving)
Z_axis = mean(abs(target_axis) | moving)
normalized_error_axis = E_axis / Z_axis
H = (normalized_error_dx + normalized_error_dy) / 2
```

dx/dy等权，避免dy样本多而掩盖dx；显式报告各轴moving_n。这里一个目标帧可能进入多个起点窗口，因此这些行不是独立统计重复，不能以数千行生成虚假的高精度p值。另报offset0-only和每目标帧唯一化结果作辅助解释，不临时替换主指标。

### 6.2 两道预先固定的判定

**拟合信号门（延续上轮意图，补清歧义）**：候选arm在dx、dy各轴 `E/Z≤0.5`，且预测不是常量。常量检查用固定评价集上预测P95−P05>0.05（原动作单位）；原始与裁剪后指标都报告，主判定用raw。无运动样本不能PASS。

**干预增益门（本轮新增的必要对照）**：motion-balanced的H至少比同预算uniform低20%，并且任一水平轴归一化误差不比uniform恶化超过0.05。若uniform H接近0，则标为天花板/无可判定空间，不除以零，也不强行认定候选成功。

这两门仅用于判断是否值得后续研究，20%和0.05是预先约定开发选择标准，不是显著性检验或已知最优阈值。全部40train和12validation的教师指标可作为固定次要面板，test不打开；本次不再用全validation反复调整采样概率。

同时报告静止帧各轴误差、dz/gripper误差、重建/KL、loss曲线、实际采样概率和训练时长，检查是否只是用静止动作错误换来移动动作改善。不能仅报告最有利phase、offset或clip后指标。

### 6.3 可选的极小闭环检查

只有两arm离线完成且候选通过上述门、共享资源及开发运行授权都满足后，最多每arm两个reset：一个为所选训练场景seed830005（明确标记复现），另一个在发车前审计并冻结的全新开发seed（建议854000，冲突时先另定）。总计最多4次、原240步/10Hz、原成功判据，保留每次失败；不启动20次或空间矩阵。

原 `evaluate()` 会拒绝训练源seed；不要放松生产评估的泄漏检查。训练场景复现应使用独立的fit-diagnostic模式/入口，强制 `development_only`、拒绝进入正式结果统计；新seed仍走现有正常评估路径。phase、专家action和真值不得进入学生。

若离线未通过，跳过闭环而不是反复跑到成功。若达到预算只更新到N<500，本对照为incomplete，不拿一方500与另一方N的结果当同预算比较，也不重建同一方案多次来规避限额。

## 7. 开发与验收步骤

| 顺序 | 工作 | 必交产物/完成条件 |
|---|---|---|
| S0 | 读取明确诊断输入、保留用户diff、写范围和身份 | `BASELINE.json`；不沿用“唯一未提交文件”旧描述，新现场以git状态为准 |
| S1 | 修正phase表聚合与测试口径，复算已有CSV | `EVIDENCE_RECONCILIATION.md`及两种phase表；不重跑模型 |
| S2 | 实现sampler、subset和配置/恢复合同 | uniform向后兼容；M计算正确；标签只用于训练采样 |
| S3 | 不启动GPU或仿真的逻辑测试与短CPU恢复验收 | 边界/padding/空M/概率/恢复/身份拒绝/默认行为测试；短夹具做4个CPU优化更新 |
| S4 | 冻结两arm计划 | 已冻结：记录初始化hash、subset/M/stats哈希、无冲突种子和预算；见 `reports/sampling_validation_20260923/analysis_004/EXPERIMENT_SPEC.json` |
| S5 | 串行执行两arm，有界计时、正常保存 | 每arm≤500 updates且≤300活跃秒；不复用/覆盖旧run |
| S6 | 相同天然评价分布下重算两道门 | `SAMPLING_COMPARISON.json`、分轴/offset/phase表；所有分母完整 |
| S7 | 符合条件才做≤4次闭环，最后交付 | `DELIVERY.md`；区分代码、拟合信号、闭环和科研结论 |

需新增的针对性测试：

- M包含窗口offset3的运动，不包含offset4才出现的运动；最后不足4帧的起点正确；padding不误计。
- 使用固定伪RNG/枚举验证分支与候选，而不是只靠容易偶发失败的频数检验；可另加固定seed的大样本概率sanity check。
- 拒绝val/test成员进入subset、拒绝空M和未知sampler模式、拒绝旧bundle被更改；统计量仍绑定40条原train而非小subset重算。
- uniform默认采样序列与旧算法固定seed的索引序列相同；新增模式不改变既有默认行为。
- sampler RNG保存恢复产生相同后续索引；影响训练时补一个有界CPU模型/优化器恢复集成测试，明确它实际进行短训练。
- 修改sampler配置、subset、M或stats后恢复拒绝；最终未完成运行不能输出完整比较结论。
- 模型推理输入仍仅六维state与双RGB；配方变化不混入loss/kl/pretrained/action_steps。
- 保留 `test_dataset_recovery.py` 首次模拟暂停、恢复阶段 `should_stop=False` 的用户修复。只在测试夹具mock，真实运行不允许mock生产STOP。

S3测试命令和逐次尝试记录见 [`analysis_001/TEST_EVIDENCE.md`](../../reports/sampling_validation_20260923/analysis_001/TEST_EVIDENCE.md)。sampling subset CPU checkpoint/resume夹具共4个CPU优化更新（control2、paused1+resume1），不等同P4双arm，不含GPU/renderer，且训练子集验证只读train/validation。不得据此宣布学习或泛化。

前序18项test-learning整体通过仍保留为历史证据；该套测试包含4-update CPU ACT优化恢复夹具和不渲染MuJoCo几何/reset，不应说成“没有optimizer或simulator”。本轮只重跑受影响的定向测试；TUI和调度器未受影响，不重做完整链路或强杀演练。

## 8. 资源与授权：不触碰 N9 的执行边界

上一执行方未运行P4，因为所需资源检查与“不得检查N9状态/锁/进程”边界冲突。用户随后明确说明主线暂停、支线完全隔离，并要求启动S4。本次按该最新指令将S4限定为不运行optimizer的规格冻结，只核验支线worker lock和GPU使用；没有读取主线STOP或进程。

下一Agent按当前会话处理：

1. 不得读取、写入或控制N9主线；支线与主线的停止/worker控制必须分开。S4冻结不运行optimizer，可依用户当前“主线暂停”指令核验支线worker lock和GPU compute使用，不读取主线STOP/进程。
2. S5–S7使用共享GPU前，必须在启动前即时核验GPU compute使用，并使用支线局部STOP/lock。不要调用会读取父项目STOP/campaign.lock或枚举N9的generic preflight；若GPU有其他compute writer则等待。
3. 当前 `runtime.preflight()` 与 `should_stop()` 仍引用父项目STOP/campaign.lock及全局Python进程清单，因此S5尚未就绪。先在支线内改为branch-local控制并做相应定向测试；这会改变代码identity，需重新冻结实验规格。不得通过删除STOP、清锁或kill进程绕过。
4. STOP存在或计算writer活跃时尊重它；不删除锁、不解除STOP、不重命名别人的run、不改变GPU串行约束。不要为了实验关闭监控或其他项目进程。
5. 本文件只安排有界开发实验。正式批量重训、正式对照、空间验证必须另有明确发车指令和冻结预算。先前64示范/3,000更新的授权已经履行，不能无限沿用。

总开发计算上限：两arm合计≤1,000优化更新、≤600训练活跃秒；离线教师诊断按实际规模记录耗时，超出预定窗口可partial；闭环≤4次，各不超过240步。资源不足先完成开发交付，不能将开发profile上限调大。

## 9. 结果解释与后续分支

| 实际结果 | 可写结论 | 下一步 |
|---|---|---|
| 两arm都拟合失败 | 此预算下未建立基本拟合能力；采样单因素未解决问题 | 不唯一否定采样机制；核查优化/输入条件化等竞争解释，另写方案 |
| 两arm都通过，差异不足 | 小集拟合可行，未发现采样干预额外优势 | 保持较简单uniform；不得宣称采样是根因 |
| balanced通过拟合门及增益门 | 支持该小样本/预算下的采样收益 | 在有授权的新独立队列/种子上确认，不能直接推广40条数据或实际闭环 |
| 水平改善但静止/dz/gripper明显退化 | 干预存在代价 | 完整报告代价，不自动叠加loss权重继续调参 |
| 教师帧改善，闭环仍失败 | 离线拟合不充分预测闭环 | 分析已保存短轨迹；控制target缺失/隐状态为候选，需独立任务合同方案 |
| 少量开发闭环成功 | 小范围工程学习信号 | 单独冻结正式home确认；不立即称空间泛化或论文方法有效 |
| 任一arm技术失败/资源终止 | incomplete/blocked | 保留最后checkpoint与预算计数，按同身份恢复或交付阻塞，不计科学失败为技术重试 |

**与旧HYPOTHESIS表述的差别：** 500步小集试验未达门槛只能否证“该预定干预在该预算下足以改善”的强预测，不足以否证所有采样机制。弱输入敏感性、稀疏监督和隐藏target可能并存；失败后也不能自动认定隐藏target就是唯一根因。

## 10. 交付文件与 Agent 重入

所有新输出放在新的唯一目录，不覆盖diag_001/002、旧teacher_diagnosis、正式0/20结果或用户测试修改：

```text
LAB/reports/sampling_validation_20260923/<unique-id>/
  BASELINE.json
  EVIDENCE_RECONCILIATION.md
  PHASE_AXIS_BY_EPISODE.csv
  PHASE_AXIS_AGGREGATE.csv
  EXPERIMENT_SPEC.json          # 未执行时明确draft/resource_blocked
  SUBSET_AND_CANDIDATES.json
  SAMPLING_COMPARISON.json      # 未运行不得捏造数值
  TEST_EVIDENCE.md
  DELIVERY.md
LAB/.runtime/training/sampling_<id>_uniform/
LAB/.runtime/training/sampling_<id>_balanced/
```

报告至少包含：状态、输入路径/hash、原数据与subset成员、完整超参、唯一差异、两arm初始化hash、采样概率/实际索引摘要、实际更新和预算、raw/clipped指标、分母、失败清单、没有运行的步骤及原因。新CLI示例必须在实现后提供真实可执行命令，不能把本文件中的候选接口当成已存在。

用户可复制给下一Agent：

> S0–S4已完成。请从S5继续执行本计划：先在 `extensions/manipulation_lab` 内将训练的STOP/worker-lock检查与父项目/N9完全解耦，再补定向测试；代码identity变化后，从当前冻结规格复制为新版本并重新计算所有身份与初始化hash。只用支线局部控制和启动前GPU compute使用快照，不读取/修改N9文件、STOP、锁或进程。两arm仍按各500 updates/300秒、CUDA串行执行，唯一变量为采样模式；全程保留固定subset、原40条train统计量、动作/观测、loss和评价门。正式训练/闭环授权依本计划及用户后续指令判断；保留当前S4证据、用户diff和历史0/20，不扩大预算，不清STOP或kill进程。
