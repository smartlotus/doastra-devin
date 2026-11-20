# AB-A 执行 AI 任务书

版本 v1.0 / 2026-11-07。本文是用户授权研究方向下的执行设计，不是已冻结科学运行。先读 shared/COORDINATION.md、EVIDENCE_AND_LITERATURE.md 和 PAPER_BOUNDARIES.md；用户版用于目标解释，本文用于任务验收。

## 0. 目标、状态和禁止混淆

LONG_TERM_GOAL：以固定基础策略为对象，建立预算受控的计划采纳方法，完成机制控制、强基线、独立确认、跨模型/任务与复现，形成完整创新方法论文。

CURRENT_STATE：PLANNED_WITH_CPU_STARTER。当前包没有宿主写入、真实子agent派发、GPU、教师查询或仿真结果。所有新模块名在本文中标记为PROPOSED，不能假装现成。用户已明确要推进A/B；不要再次问是否选择这个方向。实际重资源启动由Root的资源/权限准入控制。

NAMESPACE：AB-A。不得复用CubePlace B1/B2、旧F3/F4、N33或已有ACT合同身份。旧6页论文是先导记录，不计本方法完成。

## 1. 首次接手读取与输出

必读项目路径及范围：

- .ops/PROJECT.md：当前Root、活动运行、资源与STOP；重新观察时间必须入账。
- reports/execution_split_20261010/RESULT_REPORT.md：已有F2及其混杂与重放缺口。
- reports/feedback_cycle_20261010/F1_RESULT_REPORT.md：原H1/H6现象和不相交开发池。
- reports/project_realignment_20261021/evidence_digest/paper_review/MANUSCRIPT_OVERLAP.md：F3/F4/Pool B完整序列。
- papers/20261031_component_attainment_rss2027/manuscript.tex、VERIFICATION_SUMMARY.json：旧稿主张边界。
- research/skill_recovery/teacher_feature_bridge.py：完整文件及实际依赖，不能仅沿用本轮前210行审查。
- research/execution_split/、research/ensemble_split/、research/pool_confirmation/：定位真实入口后只读审查。

运行本包tools/preflight_inventory.py生成只读文本清单；它不读取模型权重，不构造神经网络。另由E按本阶段白名单全量散列实际模型、normalizer、数据split和环境源；不能把HEAD代替dirty工作树快照。

输出 reports/ab_a/A00/BASELINE_IDENTITY.json、FAILURE_HISTORY.md、INPUT_AVAILABILITY.json。对每个文件标为EXISTS_UNHASHED、HASH_VERIFIED、MISSING或UNREADABLE，不用“应该存在”。当前无法验证的云端/大文件只记引用，不推定可用。

## 2. 候选与正式研究问题

候选名：Continuation-Value-Constrained Plan Replacement（内部工作名，CVPR缩写不得使用，以免混淆会议；用A-CPR表示候选，不作首创声明）。

H-A1：新观测条件下的每次新计划并非必然优于合法旧尾；有害替换的结果不能完全由查询次数、一般动作平滑或时间延迟集成解释。
H-A2：使用配对干预标签学习计划采纳，可在共同查询预算下优于强执行基线。
H-A3：效果可在冻结后新池、另一策略家族和第二任务保留。

反证：匹配查询和随机状态后差异消失；简单双向平滑/随机延迟解释全部收益；标签不能预测验证状态的替换结果；只在旧已看根或一个模型有效。反证出现时按阶段规则关闭，不改假设含义。

## 3. 可执行语义

### 3.1 时间对齐

每个动作块存储source_query_control=s、available_control=r、served_targets C_s[0:K]、K、raw_lane_map、input_history_hash、model_hash和policy_rng_id。C_s[k]表示对实际控制时刻s+k的预测，不能把数组位置直接当无时间含义的动作编号。

时刻t候选必须满足r<=t且0<=t-s<K；采用索引k=t-s。FTE服务序列K=6，教师原始16维服务映射[1:7]须adapter测试确认，ACT原生预测16/执行前6另登记。比较主要阶段统一可执行K=6，不能偷偷让某臂使用更多未来动作。

固定步长同步仿真中，推理不推进物理时间；这只支持算法比较，不支持真实墙钟频率。延迟压力测试必须显式把推理完成时刻映射为available_control并丢弃过期lane，所有方法同规则。不在主实验中偷偷混用同步和异步执行。

### 3.2 查询与采纳分开

Q_t为查询决策，G_t为采纳决策。机制比较固定Q_t及资源上限，仅变化G_t；自然部署比较各方法原生Q_t/G_t，形成单独成本曲线。

新预测到达后：若无合法旧计划，采用新合法计划；若旧计划仍有效，由g_theta(v_t)比较replace与continue；旧计划过期不允许“继续最后一个动作”。非法新动作按冻结原生包络计失败/拒绝，不能做未披露clipping。fallback和强制选择都写日志。

v_t可包含：真实允许的视觉条件、关节与过去执行动作、对齐的新旧chunk、剩余长度及年龄。禁用goal/object真值、success、未来frame、teacher_phase、groundtruth contact。若额外视觉编码或特征网络用于门控，计入全模型和成本；不得藏在免费观测模块中。

### 3.3 监督

对每个训练cut保存完整状态/历史/队列/RNG；continue与replace分支分别执行事前固定的首干预，随后使用同一冻结续跑策略至原剩余deadline。标签优先为完整task success差 {-1,0,1}，用回归或三分类预测；同成同败为tie，不任意挑阈值把位置改善改成成功。

短时位移、yaw、合法性和输入变化用于诊断；若把它们变为训练损失，必须在采集前独立冻结权重与解释。正负局部效应不代表从标准reset的全局收益。门控训练仅使用train切点，validation选择阈值，confirm一次性评估。

局部标签在冻结参考续跑者下成立，不保证门控连续多次介入后的全局改进；完整reset评测必须检验这个分布变化。若要在新门控诱导状态上再采集，必须新版本、新批次预算与盲测隔离，不能循环采到通过。

第一版门控<=500000参数，最多2层MLP，基础策略权重不变；不同时添加残差控制器、端到端视觉适配或学生再训练。参数上限是复杂度约束，不是新颖性。

## 4. 工作包与验收

### A00 / 输入与历史（CPU）

依赖C00资源所有权读取。读取上述E源、登记所有已关闭版本和缺失字段。输出SOURCE_MANIFEST、模型候选表、历史池黑名单、动作映射表及EXPOSURE_GRAPH。验收：可逐项解释F2为什么不是完全因果分离，能区分F3与Pool B，未假装历史像素/完整chunk存在。

### A01 / 新颖性准入（CPU，可与A00并行）

全文检查PACE v4、BCP、随机延迟集成与动态horizon预测[L01–L03、L11]。输出NOVELTY_MATRIX.md：状态输入/决策变量/训练信号/代价/已发表范围/本候选不同点/所需证据/反例。记录代码URL、许可、下载版本和本地hash；没有取得代码时不编造commit。

准入仅为DISTINCT_TESTABLE_CANDIDATE，不是NOVEL_PROVEN。若区别仅是继续/重规划头、低速阈值、RL查询惩罚或TE重命名，结果NOT_DISTINCT，停本候选。查新待补全文时为UNRESOLVED，不启动规模训练。

### A02 / 工程资格（8×2×32=512控制上限，1小时活动上限）

开发新的isolated adapter与recording wrapper，所有目录均PROPOSED：research/ab_a/interface.py、bank.py、gate.py、tests/ab_a/。对原模块采用import/参数adapter，冻结旧文件只读。工程fixtures来自train源，绝不动confirm。

必须测试：绝对XY与单位；raw→served lane；t-s对齐；动作块过期；两帧邻接与reset首帧重复；环境/策略RNG分离；相机与模型输入hash；影子query不改变实际执行；完整状态restore重复；STOP/resume连续序列；非法动作计数；缺失不当失败。

任何资格失败先返回CODE_NOT_QUALIFIED。误差容忍度事前冻结；不能因为字节不一致就扩大到足以抹去成功差。通过后工程数据仍标ENGINEERING_ONLY，不进入科学表。

### A03 / 新开发机制矩阵（288回合，4小时活动上限）

2个源模型 × 24个新开发根 × 6臂：H6、H1、TE、论文对应的随机延迟对照、PACE、H6_shadow。每回合最多1000控制，共最多288000控制；按50子步实现时上限14400000子步。选择实际源模型hash，而不是只写seed6101/6102。

24根在第一回合前冻结，与所有旧根/后代及本计划train/confirm隔离。根内臂序随机化；跨模型的同一根保持簇身份。TE的同一物理时刻对齐、权重方向和startup数量必须按版本实测；不得把历史执行动作平滑冒充TE预测融合。

输出每步chunk与实际lane、五类组件事件、完整success、查询数、推理/物理/日志时间；schema见第7节。影子H6与自然H6若不同，先判观测/RNG/延迟污染，不能直接将差异解释为机制。

下一步门：至少在非地板状态存在可复核替换损失，并且记录能够区分简单动作恒定混杂。这个门只为是否值得学g；不是新方法成功门。保留全零源，后续限制总体声明。若无法建立有区分力的预测，STOP_CANDIDATE。

### A04 / 最小门控学习（32×2续跑，2×1000更新，4小时活动上限）

32个训练cut按事前规则从至少16个train根抽取，最多每根2cut，禁止按未来候选胜负挑cut。continue/replace各1分支，原剩余deadline上限1000，续跑最多64000控制；16个训练根的capture另计最多16000控制，阶段合计上限80000。局部参考续跑规则保持相同，所有技术失败与标签缺失保留。

两个门控种子各最多1000更新，batch64；相同训练/验证split、样本暴露与目标。训练endpoints固定，优化器/RNG/sampler全部存储。只有验证可定阈值；盲测未打开。标签只有ties或信号不稳定则INCONCLUSIVE，不事后增采到出现正样本。

### A05 / 验证筛选（480原生回合＋320共同查询机制回合，8小时活动上限）

2个固定基础头 × 40验证根 × 6臂。四个基线为固定horizon最强验证候选、最强集成、PACE、BCP；另两臂为门控seed1/2。baseline家族选择使用开发资料并在A05前固定，所有尝试和资格保留。

原生日程主矩阵为上述480回合。另以2基础头×40验证根×2门控seed×{learned adoption, always replace}=320回合，在相同查询日程下隔离采纳作用；合计800回合、最多800000控制。重复的always-replace参考仍计费但不当作独立训练复制。二者报告分开，不把两套设计都塞进480分母。按budget adaptation移植的基线还需其原生资格结果；若BCP未通过移植资格，不能给它0分或删去后宣布超过最强先例。PACE/BCP的开发调参与训练必须另在BASELINE_QUALIFICATION预算绑定，不能藏在A05评测额度外。

开发提升建议门：按固定模型等权平均成功差>=0.05、任一基础源退化不超过0.05、无预算违约。报告配对区间、rescues/losses和完整分层。门过只许可筹备确认，不宣称p<0.05或独立效果。

### A06 / 确认设计与执行（n尚未冻结）

S使用先导discordance与聚类结构拟定n；至少3门控训练seed。新的confirm模型与根在endpoint sealed后由独立角色绑定。计划主比较、比较家族、alpha、最小有意义差、缺失界、预算与停止规则全部写入确认合同。

固定停止点，技术进度不显示效果；无结果驱动的可选停止。主要比较区间需控制对应家族，不拿点wise CI作同时性结论。训练seed很少则明确有限总体；把多seed×同root作为独立伯努利样本是错误。

确认执行仅在明确新增预算和现有任务不冲突时启动。若UNKNOWN使最坏/最好界跨越主要结论，结果INCONCLUSIVE。未知不能重放；新身份后续研究不抹去旧缺失。

### A07 / 跨策略任务与论文

至少两策略家族、两任务；先完成基线能力资格，再冻结域与原生success定义。FTE和ACT优先；DDIM/大型VLA仅在预算/延迟可比时增加，不以模型新旧凑数。CubePlace不自动算合格第二任务。

PROPOSED输出papers/ab_a_method/。五项必要图表：机制臂、success-cost Pareto、盲测各层、去除采纳特征/监督的消融、完整失败与UNKNOWN表。主张表逐项映射原始run+脚本+输出hash。最终会刊与截止/AI披露政策在线重查；不替人类编作者、费用或投稿事实。

## 5. 必要消融，不允许一次改所有因素

Ablation-1 固定query但总是replace，对比learned adoption；检验是否只是更多观察。
Ablation-2 相同参数只看计划年龄/速度谷，对比完整输入；对应简单horizon解释。
Ablation-3 去掉对齐新旧chunk差异；检验计划替换信息是否必要。
Ablation-4 简单平滑和论文随机延迟集成；检验常规连续性/集成解释。
Ablation-5 同训练数据用非配对/随机标签的诊断，仅在训练/开发、固定预算；禁止进入确认主对照或用其弱表现制造优越。

消融需最少支持主机制，不每个都扩成完整大矩阵。具体优先级由A03证据预注册，不能在确认结果后追最有利图。

## 6. 资源与恢复边界

每阶段执行enabled默认false，Root绑定source/data/code/runtime/owner/lease/budget/STOP后才可转true。R0拥有provider与共享写入，A不创建并行远端控制器。云端失败不自动换实例重试；先核对原attempt是否已有提交、是否未知，以及release状态。

建议单阶段新增输出<=2GiB、剩余物理盘>=8GiB；不能把E与D当两块盘。初态/分叉点保存无损图像，常规轨迹至少完整数值、chunk和输入hash；若省略像素，replay_scope必须写NUMERIC_AND_FEATURES_ONLY，不称end-to-end pixel reproduction。

恢复必须携带权重、optimizer（若训练）、所有RNG、采样器、成本计数与已提交单位。恢复不是重放UNKNOWN的许可，也不重置额度。预算内修复只可改变技术身份，若科学语义改变则新合同并保留原矩阵。

## 7. 最小日志与代码接口（均为待实现规范）

每回合episode.json：contract_id、source hashes、split、physical_root_id/hash、condition、policy_checkpoint、training_seed、gate_seed、arm、order、rng_ids、attempt_status、termination_reason、first_success_control、native_controls、physics_steps、teacher_calls、policy_queries、encoder_calls、wall_seconds、active_seconds、output_bytes。

每步trace：control_id、observation source times、processed_input_hash、proprio、candidate chunk hash/value、source query/arrival time、selected_plan_id、lane、gate logits/score、forced_reason、normalized_action、physical_action、envelope_status、distance/yaw audit fields、success；truth fields独立存储，不向PolicyObservation结构暴露。

接口草案：ObservationAdapter / PolicyQuery / PlanBank / AdoptionRule / CounterLedger / EvidenceWriter。代码加入导入级测试，证明evaluation truth不进入AdoptionRule。所有数组写shape/dtype/unit；NaN、越界lane、未来查询、重复unit和改hash必红。

## 8. 首批交接任务卡

A00给E：输入身份与历史池，禁止模型执行，输出A00三文件。
A01给N：先例全文和差异矩阵，输出NOVELTY_REVIEW.json，不自动批准方法。
A02-design给A工程角色：新wrapper API、单元测试、预算计数设计，只有Root准入后才运行512-control资格。
A06-design给S：根据假设q范围生成样本量敏感性；本包规划工具可先运行，输出标PLANNING_ONLY。

R0会合条件：四角色的实际回执齐全、candidate DISTINCT_TESTABLE、字节输入可用、旧运行无冲突，然后签发下一具体阶段。缺项时写BLOCKED_BY列和可继续CPU动作；不要唤醒历史对话或假装已派发子agent。

## 9. 验收总表

通过：模型不变、作用仅在执行器；输入合法；状态恢复资格明确；强基线合理；公平预算；没有历史测试污染；所有分母守恒；主要效果校正正确；全零源与UNKNOWN保留；独立确认和第二任务真实完成；论文主张对应证据。

不通过：只比H1；在更多查询下胜出却称同成本；把配方成功当算法普适；重复旧F2/F4；以近似重放冒充真实chunk；根据测试挑头/阈值；把新A+B组合当A单独结果；只交PDF不交原始证明。

完成状态允许SCIENCE_FAIL或INCONCLUSIVE。只有通过独立证据与新颖性审查后，才进入METHOD_PAPER_READY；它仍不等于SUBMITTED或ACCEPTED。