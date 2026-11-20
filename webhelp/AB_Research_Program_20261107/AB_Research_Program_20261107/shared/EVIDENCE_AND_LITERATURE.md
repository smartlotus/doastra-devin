# 证据与文献索引

版本：2026-11-07 / v1.0。E 为项目证据，L 为外部一手文献。

本次通过 doforastra 读取文本与目录，不等于重新运行模型、核验所有原始大文件或对整个仓库做穷尽审计。项目状态采用其文档自身时间戳；原始文件字节哈希由本地执行者在 C0 阶段补齐。

## 项目证据

### [E01] 当前协调与资源快照

.ops/PROJECT.md

文档时间 2026-11-07 12:04 +08：ACT044 已接受，112 accepted / 2 UNKNOWN / 270 known unexecuted，46/112 成功；ACT045 被记录为运行中。E: 是 D: 的 SUBST 别名，约 16 GB 可用；旧 ACT/Smol 文件经历恢复。

对规划的约束：首轮重新核对 Root、进程及 provider 状态，不抢占 ACT；完成382个可执行单元也不能把2个UNKNOWN改写为有效结果。资源数字不是实时保证。

### [E02] FTE 数据、动作、模型及训练语义

papers/20261031_encoder_reuse_submission/manuscript.md

绝对XY米制动作；成功为15mm与5度同时满足；上限1000控制。教师raw16动作服务切片[1:7]，FTE直接输出6动作。24训练+4诊断轨迹；945/223窗口；FTE输入266、动作头138252参数、全模型11335340参数。教师历史预训练成本未知。

对规划的约束：不能称从零只用24条数据；必须验证lane对齐、终端掩码、归一化和两帧历史。轻量化主指标必须计算整个部署模型。

### [E03] FTE源代码接口

research/skill_recovery/teacher_feature_bridge.py

源码明确将FTE称为bridging baseline；复用TeacherChunkServer全局条件路径；缓存真实执行H6窗口；训练含优化器、RNG、采样器与原子checkpoint。

对规划的约束：只通过独立adapter复用，不改冻结旧运行源文件；新缓存和训练身份要重新绑定。源码此轮只检查前210行，不代表全文审计。

### [E04] F1：新初态反馈诊断

reports/feedback_cycle_20261010/F1_RESULT_REPORT.md

240/240完成；H1相对H6为-55pp/-30pp，扰动平均收益未在新开发池复现。H1同时刷新观察并丢弃后续动作。

对规划的约束：不能把更多反馈本身有害当作已识别机制；不重复关闭的扰动版本。

### [E05] F2：观察刷新与队列截断拆分及局限

reports/execution_split_20261010/RESULT_REPORT.md

40新回合，复用F1锚点；冻结输入重复lane0为1/20、4/20，对比H6为13/20、11/20。该对照把不推进与动作恒定捆绑；完整预测chunk未归档；记录动作重放后837/1000帧哈希不符。

对规划的约束：A必须超越已有F2；不可虚构历史完整chunk或忠实视觉重放。新的反事实分叉必须在新收集的完整状态/历史/RNG上资格验证。

### [E06] F3、F4、独立池与稿件重叠审计

reports/project_realignment_20261021/evidence_digest/paper_review/MANUSCRIPT_OVERLAP.md

F3 H6/H1/TE为18/3/18、21/6/21；独立Pool B为20/5/17、0/0/0，完整模式未确认。F4执行对齐训练的H6差值-40和0pp。两篇旧能力稿多项数值资产相同。

对规划的约束：保留全零单元；不能声称TE普遍等价H6，不能重新包装F4或将共享数据算独立复制。

### [E07] N33恢复学习与保持损失

reports/recovery_learning_20261012/N33_RESULT_REPORT.md

恢复候选1/4、对照0/4；旧收尾候选1/2、对照2/2；冻结200-update替换配方停止。首块误差与整轨MAE可能相反；旧接触布尔只采特定body边界，成功推动时也可全false。

对规划的约束：B不能重复简单混入恢复数据；新保持约束要有等数据等训练对照，接触标签未资格验证前仅辅助描述。

### [E08] 有限历史GRU试验

reports/temporal_memory_pilot_20261018/RESULT_REPORT.md

四模型3000更新，80回合；8帧历史对照为9/20 vs10/20、6/20 vs7/20，未获得合格增益。两臂容量/计算匹配；该精确版本关闭。

对规划的约束：不能以再加GRU/历史长度作为新方法；需要可区分的新信息或新的干预机制。

### [E09] 监督歧义未识别

reports/spatial_projection_pilot_20261018/supervision_ambiguity/RESULT_REPORT.md

1116完整H6窗口的最近邻动作差不证明多模态；10个最近配对目标位置均不同20-40mm，缺匹配同状态重复教师查询及完整速度/接触历史。

对规划的约束：B不能先验断定均值回归损坏多模态或编码器丢失目标；先做同物理状态、同历史、受控RNG诊断。

### [E10] 直接任务结果残差SAC已失败

reports/first_outcome_campaign_20261018/RESULT_REPORT.md

fresh和held残差最终均5/20，对照11/20；60有效评测，非独立新池；闭环原始记录完成。STOP_EXACT_OUTCOME_RECIPE。

对规划的约束：禁止热改奖励/种子/训练时长救旧配方；候选必须有新的预测、控制及新运行身份。

### [E11] 已有组件达成论文的边界

papers/20261031_component_attainment_rss2027/VERIFICATION_SUMMARY.json

6页本地匿名候选；4200有效分层记录、480主要轨迹；回溯分析，没有新增训练、有效新控制器或实机结果。

对规划的约束：旧稿是A的研究起点，不是A新方法论文完成证明。其数据只作为开发/动机，不能充当本计划盲测。

### [E12] 最新强模型稿件快照

papers/20261105_strong_model_comparison/README.md

ACT新384单元合同与旧100状态ACT不是同一实验；SmolVLA两端均1/12、不同成功根；pi0 5000更新后0/12，8包络拒绝、4超时。

对规划的约束：不把新模型负结果充当FTE全面优越证据；A/B起步不依赖再训练pi0，也不从跨协议数值比较估计方法收益。

## 一手文献与新颖性边界

### [L01] PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking

https://arxiv.org/html/2606.00537v4

从预测动作的速度谷选择执行边界；v4已有更广基线与跨策略实验。

对规划的约束：自适应执行长度/低速边界不是本项目新颖点；A必须对照当前v4，不停留在v3。

### [L02] Continue or Replan? Bernoulli-Continuation Policy Learning for Adaptive Horizon Execution

https://arxiv.org/html/2608.03483

冻结基础VLA，用轻量继续/重规划头及强化学习权衡成功与查询效率。

对规划的约束：A不能以小门控头或成功-查询奖励本身主张创新；需要与BCP的决策变量/监督信号实质不同。

### [L03] Why Does Action Chunking Improve Behavioral Cloning Performance in Robotic Control?

https://arxiv.org/html/2608.02547

讨论延迟条件、非马尔可夫表达和隐式集成，并提出随机延迟集成解释/对照。

对规划的约束：A必须加入对齐的延迟/集成对照，不能预设时间连续性是唯一因果解释。

### [L04] One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation

https://proceedings.mlr.press/v267/wang25ba.html

将扩散策略蒸馏为单步动作生成器。

对规划的约束：B需与有效快速生成基线比较，不能仅用DDPM100制造巨大速度优势。

### [L05] Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation

https://roboticsconference.org/2024/program/papers/71/

利用一致性蒸馏加速视觉运动策略。

对规划的约束：至少复现OneDP/CP之一，并对另一种做实现或明确的技术差异审查；不能把少步蒸馏概念本身称为新方法。

### [L06] Geometry-aware Policy Imitation

https://arxiv.org/html/2510.08787

视觉PushT实现复用任务训练的冻结Diffusion ResNet18，并采用几何流控制。

对规划的约束：B不能将冻结任务编码器复用作为新颖贡献。

### [L07] TILDE: Teacher-in-the-Loop Distillation from Embodied Foundation Models

https://arxiv.org/html/2610.25376

结合学生诱导状态的教师监督与教师实际执行恢复轨迹，含AutoDAgger。

对规划的约束：仅混合离线数据、学生状态和恢复轨迹不构成B的新颖性；必须同数据对照。

### [L08] RE-0: Verified Recursive Improvement of Embodied Code-as-Policy Agents through Local On-Policy Distillation

https://arxiv.org/html/2609.32416v1

通过反事实验证局部教师干预并投影回学生，讨论投影误差。

对规划的约束：B不能把验证局部教师收益或投影误差本身标成首创；连续低层控制的新主张仍需实质区分。

### [L09] Critical Interval MSE: Toward Reliable Offline Validation for Robot Manipulation Policies

https://arxiv.org/html/2606.29898v2

关注任务关键区间与部署动作对齐的离线验证。

对规划的约束：关键阶段加权/动作对齐不是天然新方法；B须证明训练目标与闭环能力的新关系，而非只给新指标。

### [L10] A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning

https://proceedings.mlr.press/v15/ross11a.html

DAgger处理学习者诱导状态上的监督问题。

对规划的约束：B必须有同查询/同数据DAgger或on-policy KD对照。

### [L11] Dynamic Execution Horizon Prediction for Chunk-based Robot Policies

https://arxiv.org/abs/2606.11408

针对动作分块策略的动态执行长度预测。

对规划的约束：A0扩展查新必须全文核对；本次不把未读全文的机制当作已排除先例。

### [L12] OneDP author project

https://research.nvidia.com/labs/cosmos-lab/onedp/

给出单步蒸馏方案、实验范围及与CP比较。

对规划的约束：外部成功率不得直接填入本地排行榜；代码版本、授权和接口另行冻结。
