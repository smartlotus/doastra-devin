# CubePlace 学习失败：诊断与最小修复执行计划

日期：2026-09-23。
交付类型：供后续执行 AI Agent 使用的开发交接；本次只写计划，没有运行新训练、仿真或修改实现。
所属轨道：L1 长期研发中的独立 manipulation_lab 支线，不改写 S1 已完成论文。

## 0. 给执行 Agent 的任务

在保持当前 SO100/MuJoCo CubePlace 任务、成功判据及支线隔离的前提下，查明 ACT 的接近/搬运平移动作预测为何接近零，完成有证据支持的最小修复和相应开发验收。

按顺序执行：**来源与接口核查 → 扩展离线诊断 → 选择一个可证伪假设 → 最小修复或单因素开发实验 → 回归与闭环检查 → 交付证据。** 不允许从“动作接近零”直接跳到扩大数据、延长训练或重写架构。

当前用户要求本文件作为后续开发输入。本文件不是正式采集/训练/评测发车授权。后续 Agent 得到“按此计划执行”的开发指令后可以实现诊断、代码和必要的局部开发验证；正式实验仍按根 AGENTS 和当时会话中的明确授权执行。若只收到审阅请求，不执行开发。

本次完成标准不是强求正结果：能够复现的缺陷修复应提交；若证据只支持学习配方不足而非代码缺陷，应提交诊断及一个有界的单因素方案，不能伪装成已修好。学生学会、泛化改善另有证据门槛。

## 1. 路径、优先级与现场

所有命令的工作目录默认是：

```text
C:/Users/28389/Desktop/doastraforgpt
```

下文相对路径 `extensions/manipulation_lab/...` 均相对此项目根。模块 CLI 参数里的 `.runtime/`、`datasets/`、`runs/`、`configs/` 则由模块解析为相对 manipulation_lab，**不要混淆两类相对路径**。

| 名称 | 绝对路径 |
|---|---|
| 项目根 | `C:/Users/28389/Desktop/doastraforgpt` |
| 支线根 | `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab` |
| 本计划 | `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab/plans/20260923_learning_repair/EXECUTION_PLAN.md` |
| 后续报告建议根 | `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab/reports/learning_repair_20260923/` |

规则优先级：用户当前指令 → 项目 AGENTS → 当前运行合同/本计划 → 其他历史说明。只允许项目指定的 OpsPipeline 方法参考；本任务不要求加载其他 skill、分派子 Agent、安装框架或新建全局调度器。单 Agent 推进，GPU/渲染串行。

规划时现场（不是未来状态保证）：

- HEAD：`388b0953c412d550a5c9d2be745530a8552c2e5e`。
- 唯一已跟踪且未提交的修改：`extensions/manipulation_lab/tests_learning/test_dataset_recovery.py`。
- 另有未跟踪目录：`reports/n9_intracell_recovery_hardened/`、`runs/n9_spatial_response_5703c375964a/`。它们是无关 N9 产物，应保留。
- **根 `STOP` 存在**；主 campaign 锁、支线 worker 锁和支线 active 锁在此观察时不存在。锁不存在不等于所有计算进程已经空闲，执行前仍需查 PID/创建时间和资源。
- 不读取、不修改 `C:/Users/28389/Desktop/doastra`。
- lerobot 只允许明确指定的模型/环境/历史与依赖实现只读访问；不能写源码、缓存、checkpoint、状态或 Git。

用户刚修复了两个数据恢复测试：首次暂停仍由 mock 触发，恢复部分显式 mock `manipulation_lab.dataset.should_stop(return_value=False)`，避免受真实主线 STOP 干扰。**保留这个修改，不能回滚或扩散为运行代码忽略 STOP。** 用户报告最新 test-learning 为 `12 tests, 75.161s, OK`；本次检查了测试 diff，没有重新执行该套测试，也未找到或指定此次新日志文件。该计时应标注为用户提供的执行证据，不能用旧日志冒充新日志。

## 2. 已知事实与证据定位

| 事实 | 权威输入 |
|---|---|
| 独立环境、仿真专家、数据审计、ACT 训练/评估、TUI/运行控制已实现 | 支线 `src/manipulation_lab/`、`README.md`、`docs/OPERATOR_GUIDE.md` |
| CubePlace 专家 64/64 成功 | `runs/expert/cube_place_cohort_a/manifest.json`、`episodes/*/episode.json`、`trace.npz`（本表 run 路径在支线内） |
| 训练40、验证12、保留测试12 | `datasets/cube_place_cohort_a/bundle.json` |
| 3,000 更新，验证 L1 0.987763 → 0.365184 | `runs/training/cube_place_act_a/TRAINING_REPORT.json`、manifest 和 checkpoint |
| 训练前0/20，训练后0/20 | `runs/evaluation/cube_place_baseline_a/`、`runs/evaluation/cube_place_home_a/`、`reports/cube_place_cohort_a/paired.json` |
| 训练后20次均超时，无双侧夹持或抬起 | 训练后评测的原始动作、状态、接触轨迹及 episode 记录 |
| 少量教师帧上出现近零平移动作 | `reports/learning_repair_20260922/teacher_diagnosis.json`、`scripts/diagnose_policy.py` |

上述表内支线相对路径均位于 `extensions/manipulation_lab/`，不是主项目 `runs/`。

固定模型：`extensions/manipulation_lab/runs/training/cube_place_act_a/checkpoints/step_003000`；未训练参考为同目录父级下的 `step_000000`。不寻找“最新”或“最好”checkpoint。

已有 teacher_diagnosis 的准确边界：

- 代码使用 `dataset.rows[:4]`，即训练、验证分区各前四条轨迹；分别352、353帧。
- 逐教师观测帧调用 `predict_action_chunk(batch)[:, 0]`，没有覆盖后续 chunk offset，也没有复现 `select_action` 的四步动作队列执行。
- 接近阶段 train x/y 目标均值约0.404/0.938，预测约0.00119/0.00215；搬运 y 目标约0.868，预测约-0.00162；下降 dz 目标约-0.538，预测约-0.083。validation 也有相似现象。
- train x 轴 `abs(action)>0.2` 的比例约3.4%，y约15.9%，z约42.0%。这只是稀疏性线索，不能单独证明 L1 目标导致动作塌缩。
- `runner.py` 在 `expert.action()` 调用之后保存 `expert.phase`，而该调用可推进阶段。因此旧 `phase` 标签不必等于产生动作的阶段；尤其边界帧须按代码重建语义，不能直接用旧标签训练阶段分类器。
- 不把这份旧 JSON 当成根因结论、完整数据审计或学生能力证明；后续结果写到新目录，不覆盖它。

## 3. 必要读取表

只读以下相关范围，按阶段增量读取；不要遍历所有 runs、历史日志和全局环境。

1. 根 `AGENTS.md`、`docs/AGENT_WORKFLOW.md`、`docs/RESEARCH_TRACKS.md`。
2. 支线 `src/manipulation_lab/dataset.py`：`build_dataset`、`verify_dataset`、`ChunkDataset.sample/batch`、`normalize`。
3. 支线 `learning.py`：`TrainSpec`、`model`、训练循环、`validation`、checkpoint/RNG恢复；`evaluation.py`：输入构造、队列、反归一化、clip与终止。
4. 支线 `env.py`：reset、observe、step、target累加与IK；`expert.py`：阶段机、控制目标和时序。
5. 支线 `runner.py`：记录时点、phase语义、轨迹验收；`specs.py`：动作/任务/成功规则。
6. 明确的旧 checkpoint 及 bundle 仅按需读取。先解析manifest/receipt，再加载state.pt；只加载本地可信、校验通过的文件。
7. 需要确认 ACT 内部时，只读既有运行记录指定版本对应的 LeRobot `policies/act/configuration_act.py`、`modeling_act.py`；不得修改其 site-packages。
8. 相关测试：`tests/test_contracts.py`、`tests/test_environment.py`、`tests_learning/test_data_learning.py`、用户修改的 `test_dataset_recovery.py`；仅当触及运行控制时再读 operator/recovery 测试。

## 4. 范围约束

允许的默认开发范围：支线的 `scripts/diagnose_policy.py` 或新诊断脚本、`src/manipulation_lab/{dataset,learning,evaluation}.py` 中被证据指向的最小部分、对应 tests/tests_learning、新开发配置、支线报告与说明。

如需要改变环境动作语义、观测维度、专家策略或数据协议，先输出影响说明并将其视为新任务/数据版本；不要为了让学生动作通过而直接改变原环境。这类变更不能沿用旧实验身份或与旧结果作“仅修代码”的对比。

禁止：

- 修改主线 `src/`、根 `scripts/`、`configs/`、N9 或研究论文来配合本修复。
- 覆盖旧 expert/student run、模型、数据、manifest/hash/gate、旧诊断和失败日志。
- 将真值目标、物体pose、接触标记、专家phase或专家动作塞给学生推理。
- 放松成功标准、偷偷延长240步时限、改变物体质量/摩擦来凑成功。
- 同时更换动作表征、模型、数据分布、种子和训练预算，然后归因给一个“修复”。
- 用保留12条 test示范调参；旧20个闭环 reset已被查看，后续诊断可复用但必须标为开发窗口，不能再称新独立确认。
- 移除生产 STOP/资源检查；删除锁、忽略存活进程或 hot patch 正在使用的源码。

## 5. 执行步骤与验收门

### P0 — 保存基线与确定可以执行的范围

操作：读取 Git 状态、目标文件、STOP、模块/主线锁和相关进程，记录时间、HEAD、源码指纹；对本任务明确使用的bundle/checkpoint receipt和旧结果建立输入清单。记录用户测试修复的 diff，不提交、覆盖或混入其他改动。

若 STOP 仍在：继续只读文件分析、诊断脚本开发和不干扰真实控制的单元测试；**不启动计算/渲染长进程，不从集成验证中 mock 掉 STOP**。在交付中列出需要恢复资源使用的具体步骤，由已有授权范围决定是否解除；本计划不授权自行清除根STOP。用户的测试mock仅用于独立测试夹具。

产物：`BASELINE.json`，含明确路径/哈希、分区成员数量、checkpoint更新数、资源快照、未提交修改清单和测试证据来源。

验收：来源和状态可定位；没有写入历史目录；没有把模型失败当成基础设施异常来自动重跑。

### P1 — 先排除可复现的接口/数据缺陷

实现小而独立的合同检查，失败时保留最小反例：

| 检查 | 具体做法 | 判定 |
|---|---|---|
| 时间对齐 | 明确 `obs[t] → action[t] → obs[t+1]`；对训练chunk起点、中段和末端逐项比较原trace | 不允许偏移1帧、跨episode或把最后无动作观测当样本 |
| 归一化闭环 | 固定原训练stats，真实动作 normalize→denormalize；覆盖正负/零、四轴及两种构造路径 | 浮点容差事先固定，如float32绝对误差≤1e-6；不能双重归一化 |
| 训练/推理输入等价 | 对同一记录RGB和关节状态分别走 `ChunkDataset.batch` 与评估输入构造 | shape、通道顺序、数值、dtype和相机顺序一致；无额外真值字段 |
| chunk/mask | 检查16步目标和尾部padding；未来offset是否真的指向 t+k | padding不能贡献重建误差；归约分母的现实现状如实记录 |
| 四步队列 | 用可识别序列的假policy输出，验证 `select_action` 执行前4个动作与reset清队列 | 无重复首动作、漏reset或错误offset；不加载GPU |
| 动作单位与目标 | 审计 [-1,1]、8mm/步、夹爪正闭负开、10Hz；专家相对 `control_target` 计算，环境对内部target累加 | 记录内部命令target与实际ee的区别；不直接认定此区别为bug |
| 记录phase | 复核专家阶段迁移与记录时点，对边界帧重建 action-generating phase | 原始phase不覆写；新诊断明确 `phase_before/phase_after` 或排除边界 |

必要时增加纯预处理函数，确保训练/推理共用同一实现，但仅在等价测试下提取，不全库重构。对真实已保存专家动作做至多两条 CPU replay（在资源许可时），比较保存轨迹及最终成功；这是动作合同验证，不是新增专家资格/数据采集。

产物：`CONTRACT_AUDIT.json`、最小负例测试、必要时 `REPLAY_RECEIPT.json`。

验收：每个失败都有输入和可重现差异。若接口都通过，明确写“未发现上述接口缺陷”，不要据此宣称训练配方正确或根因已唯一定位。

### P2 — 扩展教师帧诊断，避免全局L1掩盖关键动作

将旧脚本升级为参数化、可重入审计工具；建议增加明确的 `--checkpoint`、`--dataset`、`--partitions train validation`、`--out`、`--device` 参数。它们是待实现接口，当前不能直接照抄执行。输出目录已存在则拒绝覆盖；默认不接触test，不运行rollout或优化器。

按固定顺序覆盖全部40条train和12条validation，记录真实ID、seed、帧数、样本选取方式和hash；若预算不足，仅交付明确partial，不把前四条包装为全集。

最少输出：

1. 各轴在原动作单位上的 MAE/RMSE；总体、运动帧、静止帧分开。运动标记固定使用 `abs(target)>0.2`，只用作诊断分层，不修改成功阈值。
2. 各阶段、每episode的目标/预测均值与幅度分布，样本数和phase重建规则；同时保留逐帧或明确索引的聚合来源，避免只有均值。
3. 对运动帧的方向符号正确率、幅值衰减、夹爪切换附近误差；空集合用null及n=0，不用0假装结果。
4. chunk offset 0、1、2、3（实际执行段）和4–15（预测段）分别统计；不再只看 `[:,0]`。
5. 零动作、训练集常量中位数预测、真实policy三者的误差对照。中位数只能由train计算，不能使用validation/test。
6. 正常训练模式下的重建/KL分量与 inference latent=0 预测分开记；若做posterior对照，明确它访问动作标签，仅诊断，绝不作为学生性能。
7. 记录重要数据流是否真的使用RGB和state。固定少量输入做相机遮挡/打乱、本体状态打乱敏感性检查只提供线索；任何输出变化不等于模型理解物体/目标。

产物：`TEACHER_DIAGNOSTICS.json`、`PER_EPISODE.csv`、`PHASE_AXIS.csv`、`CHUNK_OFFSET.csv`、`METHODS.md`；写明谁是train、谁是validation，保留样本分母。

验收：能解释“哪些阶段/轴/offset已学到，哪些仍近零”；不能只用聚合loss下降验收。当前0/20和旧教师诊断只作基线，不由新脚本重写原产物。

### P3 — 根因决策：按证据进入一个分支

| 候选原因（均未证实） | 支持/排除证据 | 允许的下一步 |
|---|---|---|
| 时序、维度、单位或归一化错误 | P1同一输入两路径产生不一致；修复前稳定失败的回归用例 | 修正该缺陷，先证明用例修复，其他训练配方不变 |
| 队列或chunk训练/执行错配 | offset0与offset1–3的误差差异、序列合同负例或一次有界执行方式对照 | 修正实现错误；若只是策略选择，作为配方变量另记实验 |
| 静止标签占比大、目标函数偏向近零 | 分轴运动/静止统计、常量基线、运动帧梯度/误差、固定样本拟合结果共同支持 | 只选“采样分布”或“损失权重/形式”之一作对照，不同时调整 |
| VAE训练与推理潜变量差距 | 重建/KL与零latent诊断、同观测下的预测差异；不能仅凭kl_weight数值判断 | 只对一个VAE设置做诊断；不更换数据或环境 |
| 视觉/本体表征未学到、可观测性不足 | 输入路径通过但固定样本/阶段依赖失败；控制target/等待阶段的隐藏历史审计 | 先区分实现缺陷、容量/优化和POMDP；观测扩展需新合同与授权范围说明 |
| 小数据或更新预算不足 | 接口通过、固定小集能拟合、留出教师/闭环仍弱 | 给出独立学习校准方案，不自动延长旧run |

在第一次优化更新之前写 `HYPOTHESIS.md`：观察、反例、尚未排除原因、唯一干预、保持不变项、预期指标和否证条件。没有足够证据时不改默认生产配置，可先交付诊断工具与结论“根因未定”。

### P4 — 最小拟合诊断与修复验证

仅在P0的资源/授权检查允许后执行，走模块入口或新增的受同等约束的开发子命令，不能绕开锁、STOP、预算、恢复身份。

建议的本轮开发上限（不是正式发车授权）：

- 固定一个训练episode，从train成员按ID稳定排序选择；不依据结果挑容易成功的一条。
- 最多两个训练arm：现有实现与一个证据驱动的改动。各最多500 updates、各最多300活跃秒；固定相同初始化seed、样本ID、batch、chunk与checkpoint规则。验证不合格时不临时加到3,000或40,000。
- 不修改原bundle/split。使用新subset manifest引用原train中的精确ID；统计量沿用原训练stats，避免把重新归一化混入唯一干预。
- 记录每轴、运动/静止与phase分层误差，训练中保留重建/KL及采样信息。固定数据拟合只是实现/优化校准，不能称泛化。
- 预先冻结“最低拟合信号”候选：运动帧MAE相对零动作基线至少降低50%，且关键非零轴不是恒零；阈值若不适合具体缺陷，在读取新结果前说明并固定，结果出来后不得修改。
- 闭环最多每arm两个预先指定开发reset，每次仍遵守原240步和原成功判据；合计不超过4次。先验收离线/固定拟合，失败时不浪费rollout。
- 新seed需对本模块已有manifest审计，保存选定列表和用途。可先使用所选训练示范的reset作“训练场景复现”，再用一个独立开发reset；两者分开报告，不能把训练场景复现当新样本推广。
- 日志/轨迹全部保留。工程错误在相同预算内恢复，科学负结果不触发技术重试；若改变输入或代码则建立新身份，不能改旧hash或借重建run反复突破总上限。

新开发run建议位于模块 `.runtime/training/repair_<id>` 和 `.runtime/evaluation/repair_<id>`，输出诊断到新的报告目录。不能让现有A/E正式流程自动消费尚未验收的修复配置。

若需要新sampling mode/loss option，默认必须维持旧行为，选项应进入TrainSpec/manifest/checkpoint并验证恢复；不修改只读LeRobot实现。若需通过本地包装实现损失，核对mask分母及VAE项，不复制整个上游模型。

产物：`EXPERIMENT_SPEC.json`、`REPAIR_COMPARISON.json`、原始训练/评测路径、所有失败与预算记录。

### P5 — 回归、交付及下一正式实验的边界

按改动跑最少必要测试：

- 数据/预处理：时序、round-trip、缓存来源、split无泄漏、padding、phase边界；保留用户两个恢复测试的显式mock。
- 训练/采样/损失：真实更新有限、参数变化、非有限拒绝、损失mask、优化器/RNG/采样器的保存恢复等价。新选项变更必须使旧run恢复身份检查拒绝。
- 评估：同输入两路径一致、队列reset、动作输出/裁剪、无真值泄漏、成功判据仍拒绝假成功。
- 如未改运行控制，不重做整个硬终止/全流程实验；如影响它，补对应测试和有界真实暂停恢复，不能沿用不覆盖改动的旧PASS。

交付 `DELIVERY.md`，逐项说明：代码改了什么、为何改、输入/输出hash、实际命令、实际测试数/耗时、正式运行有无发生、旧结果是否保持、新闭环分母、支持与不支持的结论、未完成项及精确重入命令。

若开发验证出现正信号，准备一份单独正式确认草案：固定新run与预算、明确基线与唯一干预、独立确认reset、checkpoint规则、原成功判据、统计对比。不在本开发阶段自动发车，不恢复N9，不自动追加StackTwo/Diffusion或空间矩阵。单seed/少量开发成功不能声明新泛化方法有效。

## 6. 测试入口与操作提示

现有可执行入口（项目根目录下）：

```powershell
# 只读核验/状态；不会发车
.\extensions\manipulation_lab\scripts\run.ps1 status

# 只对实际受影响的测试执行；PowerShell短参数通过-Rest传递
.\extensions\manipulation_lab\scripts\run.ps1 test-learning -Rest @('-p','test_dataset_recovery.py')
.\extensions\manipulation_lab\scripts\run.ps1 test-learning -Rest @('-p','test_data_learning.py')

# 必要时才执行整套支线学习测试
.\extensions\manipulation_lab\scripts\run.ps1 test-learning
```

用户已报告最新12项test-learning通过；未改相关行为前不要仅因换Agent/跨日期就重跑昂贵检查。当前直接运行 `scripts/diagnose_policy.py` 会加载模型并只诊断前四条，不是新的完整诊断入口；实现P2后再使用新接口。

测试执行前读取是否有真实计算进程。单元测试可在自己的夹具中注入控制状态；真实GPU或仿真预演不能注入假的“空闲”。禁止为跑测试清除用户的根STOP。

## 7. 输出契约与完成判定

建议单个报告包结构（这些文件是未来应产出内容，本计划不声称它们已存在）：

```text
reports/learning_repair_20260923/<unique-id>/
  BASELINE.json
  CONTRACT_AUDIT.json
  TEACHER_DIAGNOSTICS.json
  PER_EPISODE.csv
  PHASE_AXIS.csv
  CHUNK_OFFSET.csv
  METHODS.md
  HYPOTHESIS.md
  EXPERIMENT_SPEC.json        # 仅实际进入P4时
  REPAIR_COMPARISON.json      # 仅实际进入P4时
  TEST_EVIDENCE.md
  DELIVERY.md
```

每个JSON至少标明schema版本、status（complete/partial/blocked）、purpose、明确输入路径/hash、样本范围、实现版本和限制；完整报告的计数来自原始记录，不只相信摘要。程序返回失败也必须保留已完成步骤及原因。

| 层级 | 可以宣布完成的证据 |
|---|---|
| 诊断工具完成 | P1/P2可重复运行，覆盖声明准确，指标可从来源重建 |
| 实现缺陷已修复 | 修复前失败/修复后通过的回归例 + 被影响路径真实验收 |
| 配方开发出现信号 | 固定小样本指标及闭环阶段改善，明确只是开发证据 |
| 学生学会任务 | 在预先固定、足量的新闭环评测中真正完成原任务；不是loss下降或单次成功 |
| 泛化改善成立 | 后续独立空间/数据干预研究，不能由本修复计划自动得出 |

必须停下受阻步骤并给精确重入的情形：真实STOP/资源冲突、冻结身份不符、输入损坏、开发预算耗尽、需要改变任务/成功定义、需要未获授权的正式运行。停止计算不等于停止全部开发：仍应完成不依赖该条件的脚本、测试设计、证据整理和可执行交接。

## 8. 可复制给下一执行 Agent 的指令

> 请执行 `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab/plans/20260923_learning_repair/EXECUTION_PLAN.md` 的开发与有界诊断任务。先完成P0/P1/P2，再按证据只选择一个修复/配方变量，必要时在开发授权与资源条件允许下进行P4。保留用户对test_dataset_recovery.py的两个恢复mock修复，保留历史0/20结果、数据、checkpoint和全部无关N9产物。当前根STOP曾存在，必须重新核对，不得为运行清除或绕过。正式发车不由此文档自动授权。完成后交付本地报告包、实际验证和剩余限制；若根因仍不确定，如实提交可证伪结论，不编造修复成功或学生已学会。
