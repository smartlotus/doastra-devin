# AB-B 执行 AI 任务书

版本v1.0 / 2026-11-07。先读shared/COORDINATION.md、EVIDENCE_AND_LITERATURE.md、PAPER_BOUNDARIES.md。本文给出可执行研究设计；新模型/新模块尚未实现，不得把规划当作结果。

## 0. 长期目标与执行边界

LONG_TERM_GOAL：在固定执行接口及明确总资源约束下，形成无教师在线辅助的轻量策略训练方法；以新鲜标准reset、同数据强对照、保持与恢复、多个训练种子、第二任务及部署测量支撑完整创新论文。

命名空间AB-B，不是已有CubePlace B1/B2。主实验固定H6、两帧/双相机、原成功定义；不使用A门控建立B主效应。原FTE/ACT稿是基线资产，不因本计划而成为新方法稿。

当前仅PLANNED_WITH_CPU_STARTER。此包没有修改远端仓库，没有训练/仿真/真实子agent。用户已经授权推进方向和规划，不要重复问方向；每个科学阶段仍由Root完成具体资源准入和输入冻结。

## 1. 必读原件与第一轮盘点

1. .ops/PROJECT.md：重新核对ACT活动、磁盘别名与provider归属。
2. papers/20261031_encoder_reuse_submission/manuscript.md，重点59-142行及结果/限制。
3. research/skill_recovery/teacher_feature_bridge.py：完整路径与依赖，实读配置、缓存、训练、服务。
4. reports/recovery_learning_20261012/N33_RESULT_REPORT.md：恢复与旧收尾相互干扰。
5. reports/temporal_memory_pilot_20261018/RESULT_REPORT.md：历史包未获益，旧精确版本停止。
6. reports/spatial_projection_pilot_20261018/supervision_ambiguity/RESULT_REPORT.md：动作歧义尚未识别，不能凭最近邻主张多模态。
7. reports/first_outcome_campaign_20261018/RESULT_REPORT.md：STOP_EXACT_OUTCOME_RECIPE。
8. reports/project_realignment_20261021/evidence_digest/paper_review/MANUSCRIPT_OVERLAP.md：共享证据及原统计边界。

只读盘点输出PROPOSED路径reports/ab_b/B00/：MODEL_INVENTORY.json、DATA_SPLIT_GRAPH.json、STOP_LINEAGES.md、ACTION_SEMANTICS.md、SOURCE_MANIFEST.json。模型byte hash要实际计算；无法读取只写MISSING/UNVERIFIED，不凭旧manifest确认新磁盘字节。

旧教师全量预训练来源未知必须保留。24/4新增轨迹、945/223 FTE窗口不等于完整教师数据；新96/192专家池和旧教师执行轨迹不同，不能只因任务名相同就混合成同源训练。

## 2. 候选、瓶颈与新颖性门

主假设H-B1：固定容量学生的动作点误差忽略状态相关的可执行容差，导致小误差引发大闭环损失。
H-B2竞争解释：主要瓶颈其实是视觉表示/动作头容量或训练不足。
H-B3竞争解释：主要瓶颈只是学生状态/恢复覆盖不足，普通on-policy KD已足够。

工作候选：Execution-Tolerance-Constrained Distillation，内部ID B-ETCD。不是已经有效或已证明独特的算法。

全文差异审查至少包括OneDP、Consistency Policy、GPI、DAgger、TILDE、RE-0、CI-MSE[L04–L10]，并补查set-valued imitation、task-aware distillation、control-sensitive loss和constrained imitation。记录已读版本、算法方程、代码资格及允许结论。搜索没找到精确名字不等于首创。

若差别仅为换MLP、冻结encoder、加恢复数据、teacher收益筛选、首块重加权、普通保持正则或已有集合监督的换名，判NOT_DISTINCT。允许保留为强基线，但不能占用“已准入创新方法”预算。

## 3. 不能改变的动作与观察语义

主任务动作是米制绝对XY mocap目标，不是速度、关节或delta。成功是同一原生记录时刻distance<=0.015m且abs(wrapped_yaw)<=5deg，最大1000control。初始满足的处理依每个冻结新合同，所有尝试仍留账。

FTE输出6×2；教师原始16-action服务slice[1:7]；ACT16预测执行前6。必须对已知样例逐元素核对adapter，不把所有模型强制用raw[:6]。两帧是相邻t−1/t，reset重复首帧；不是每次查询上次的t−6/t。图像大小、通道、归一化、GroupNorm/BN模式、joint/action stats与padding完全记录。

推理输入允许RGB、关节和显式声明的过去已执行动作；禁止goal/object真值、success、未来帧、teacher phase或未资格接触字段。仿真真值可以生成训练标签，但写明训练特权，且等标签预算对照也可访问。

## 4. 方法定义：有限可执行动作集合

### 4.1 新鲜训练状态与提案

在一个train根的预定cut，保存完整模拟器、task wrapper、历史RGB、关节、队列、RNG和当前base模型。禁止从旧hash-only轨迹伪造完整cut。使用新的capture或者已经通过同版本恢复资格的真实bank。

首版对每个可用cut预先定义6个物理H6块：u0=冻结学生块；u1=教师块；u2=0.75u0+0.25u1；u3=0.25u0+0.75u1；u4/u5为u1沿预先冻结方向的正/负有界扰动。方向与半径来自train action stats或训练配对差分，不能看valid/test结果选；中间块可能无效，必须真实执行/拒绝，不预先假定线性可行。

所有提案经过相同原生动作包络。超界按协议拒绝并保留，不能clamp后仍叫原提案。相同提案可去重计算但必须保留其映射和计费身份，不能重复计为多个独立样本。

### 4.2 一致的续跑与标签

每提案执行最多6个控制，然后交回同一冻结参考学生、同H6执行器，续跑至原剩余deadline。不能某提案之后用教师，另一提案之后用学生。完整原生task success是主要标签，位置/yaw和物块位移是辅助。

U_plus(x)是该已测参考续跑下成功的合法提案集合，U_minus(x)是该续跑下失败的合法提案集合。它们是有限采样集合，非数学安全集合、非全局可达性证书。技术UNKNOWN不算负样本；不成功的教师也不自动变成正样本。

可另外记录教师续跑作为“教师可达性”诊断，但这些标签不混入学生续跑正集。失败cut、没有正提案的cut与无法建立bank的计划cut仍在总表；不得靠替换困难根凑32个正cut。

### 4.3 首版目标与保持

部署学生pi_theta(x)为一个完整H6块。W是仅用train数据确定的尺度变换，首版固定对角缩放，不引入未经诊断的动力学Jacobian。

定义d_plus=min_{u in U_plus} ||W(pi_theta(x)-u)||²，d_minus对U_minus同定义。
候选损失 L = mean(d_plus) + lambda_neg mean(max(0, margin+d_plus-d_minus)) + lambda_anchor L_anchor。

无U_plus的状态不计算正回归项，也不强迫模仿失败教师；进入证据/失败表，负项仅在其定义充分且合同已允许时使用。无U_minus的状态不计算负间隔项。避免NaN或用空集合默认0。目标只是候选，不预设它优于常规目标。靠近一个离散成功提案并不保证学生输出仍然成功；有限负集也无法覆盖全部危险动作。必须检查实际预测块、随后自主续跑和完整reset，不能把训练距离收敛写成控制容差保证。

L_anchor来自事前固定的原train锚点集合，监督旧base的合法输出/真实动作；锚点采样频率与新数据比例在训练前固定。不用最终测试中base成功的根反向定义保持集。lambda与margin只在开发数据中的最多三组预注册组合选择，全部尝试计费；选择规则在看到结果前封存。

若同状态、同完整历史且受控RNG尚无多模态证据，首版不添加混合头。确认需要多个模式才允许一个新方法修订，并配同参数多头BC控制；不在本合同内无声换模型。

## 5. 工作包与硬上限

### B00 / 证据与查新（CPU）

完成第1、2节。首轮只使用本包只读工具及项目文本/源码；新数据、模型forward、GPU、仿真和teacher query均为0。输出METHOD_ADMISSION.json状态DISTINCT_TESTABLE / NOT_DISTINCT / UNRESOLVED，不能写NOVEL_PROVEN。

### B01 / 接口与恢复资格（最多512控制，1小时活动）

8个train状态×2恢复副本×32控制。真实模型/环境/精度绑定后验证输入、动作slice、hist、RNG和prefix restore。与A的共同基础设施若hash完全相同可复用工程证明；教师特有接口仍须差分资格，不能假定A的FTE证明覆盖teacher。

测试known-pose/known-action fixture只作工程检查，不能混进task evidence。STOP、恢复、缺失/非法动作计数和budget累计必须实测。恢复不能忠实复制则BLOCKED_RESTORE，暂停分叉标签路线。

### B02 / 教师资格与瓶颈（6小时活动）

首先24个新train根×{教师,base学生}=48回合；不使用confirm。冻结教师版本、DDIM配置及绝对动作包络。报告全部24对成功、wins/losses与能力差，不按结果换teacher。

建议教师能力投入阈值：原生成功点估计>=0.5且对学生有正向差，且失败机制/动作映射没有工程异常；此阈值仅为是否值得采标签，不是教师总体能力或显著性证明。若门未过，该环境/teacher组合不进入蒸馏。

对8个train状态进行4个预定teacher RNG采样（32策略查询），区分同状态随机多样性与跨状态合法不同动作。不能从输出方差推断多模态有益，必要时用实际作用对照。

受控诊断3臂×2seed×1000更新：原冻结头、加宽头、小视觉adapter。每臂固定训练来源/窗口和终点，120完整开发评测=3×2×20。诊断剂量不宣称收敛。全部科学控制上限168000；teacher策略查询建议上限5000，每调用的NFE另计。24教师回合在H6最坏需要约4008次query，不能记成24。

若合理的容量/表示对照已经解释主要增益，回到候选定义，不给复杂目标优先权。已有最近邻分析不能被重复包装成“证明信息歧义”。

### B03 / 有限容差库（8小时活动）

最多16个新train根，每根在预定120与360控制处捕获2cut，共32计划cut。capture最多16000控制；提前成功导致cut不可用时记录CUT_NOT_AVAILABLE，不补抽到凑满。每可用cut6提案、每条最多1000控制，续跑上限192000；另对事前按hash排序选定的最多8个训练cut采集真实教师恢复轨迹，每条最多1000控制，共8000；所有成功和失败均保留，用于B04恢复KD成分对照，不能把教师续跑标签混进U_plus。阶段合计最多216000控制；teacher额外策略query上限1600，实际NFE逐次记录。8个恢复cut的不可用情况不补抽，不能按成功挑选。

cut选择、提案半径、方向、参考续跑、标签和有效性规则在采集前冻结。输出BANK_INDEX、PROPOSAL_TABLE、PAIRING_PROOF、TEACHER_QUALITY、FAILURE_AND_MISSING、COST_LEDGER。U_plus不存在比例也是结果。

同一cut派生6个提案是相关样本，16根才是来源簇。train/valid按根分，不把同cut不同提案拆到两边。正集数据量不足、恢复不稳定或标签信号消失时INCONCLUSIVE/STOP_CANDIDATE，不临时扩采。

### B04 / 八臂开发（12小时活动上限）

八臂：
C0 同新数据标准BC/FTE；
C1 on-policy action KD；
C2 加实际恢复轨迹的KD（TILDE式成分对照，移植不是官方复现须明示）；
C3 同数据首块/关键区间重加权；
C4 容差集合目标无anchor；
T  完整容差+负集+anchor候选；
C5 OneDP；
C6 Consistency Policy。

前六臂每臂2seed×固定3000更新、同模型/同batch64/同数据暴露；总36000更新、2304000窗口呈现。对集合目标与单标签控制，按预注册hash规则选择单个正提案，不能给候选更好的提案和控制更差的提案；各臂访问相同信息预算。B03的真实教师恢复轨迹是共同数据资产，按冻结规则向需要该类监督的各臂提供；若实际恢复数据未取得，C2为DATA_UNQUALIFIED，不能拿提案标签冒充执行恢复数据。

OneDP/CP为两种强基线，使用官方合理目标与单独预注册训练budget，不能套FTE更新上限后宣称它们已充分训练。两个基线的optimizer steps、teacher/NFE、GPU时长和数据都显式报告；如果上限不足以使其基本资格，强比较BLOCKED而不是默默删除。

验证矩阵8臂×2seed×40物理根=640完整回合，固定H6。另在16个事前固定的开发/验证cut上对2个候选种子执行投影后真实块检查，最多32条1000-control续跑；阶段科学控制合计上限672000。该检查不生成同轮训练标签，不使用confirm。同一根跨所有臂和seed配对但不增加独立根数。原24/4旧数据可以用于train背景，不当作40个新验证根。

建议开发主门：完整候选比预先锁定最强同资源学生平均至少+5pp，任一种子无超过5pp保持退化，whole-policy资源合格。该门不替代确认统计；candidate只赢无anchor弱臂不算方法增量。

### B05 / 冻结确认与成本

至少3训练seed，尽量5；数据队列重复和初始化重复分别记录。确认样本量由S根据配对discordance、训练seed变异和多重家族模拟冻结，不在本文填“100就足够”。

主张选择在打开confirm前锁定：
P1 对最强同资源学生的优势：校正后区间下界>0且点效应>=事前实用阈值；
P2 对合格teacher的非劣效：candidate-teacher单侧合格下界>-0.05，且满足部署成本目标。
若同时主张两者，用预注册层级或多重方案。不能看到P2失败就把P1临时换成唯一主要结果。没有显著差异不代表非劣效。

部署目标建议：全部推理参数<=15M、head<=1M、同硬件p95生成速度比DDIM25>=10、峰值allocated<=256MiB；实际阈值在工程profiling后、confirm前冻结。5个独立进程，每进程10 warmup+100 measured，同步device，包含预处理/编码/CPU动作回传。记录reserved和NVML进程总显存，未获取时写NA，不填allocated。

成功评测与profiling区分：真实仿真控制时间/传感器/调度不被单次policy latency替代。比率使用共同device/precision/batch及对应置信区间；所有失败尝试计入成本。teacher history cost unknown不得伪造总训练效率。

### B06 / 第二任务与论文

优先标准PushT或已资格的标准任务，保留原生success定义。若CubePlace没有合格教师/学生基线，不作为已完成跨任务。新任务先完成固定基线资格，再锁定候选，不重复用测试调lambda。

PROPOSED输出papers/ab_b_method/。主图必须呈现瓶颈、有限控制容差、同数据消融、能力成本、保持/恢复与独立确认。部署必须teacher-free；任何teacher assistance单独列，不纳入方法成功率。公开weights、数据和代码要经过许可及作者审批。

## 6. 必须实现的测试（PROPOSED）

research/ab_b/下拟实现teacher_adapter.py、bank_capture.py、proposal_builder.py、effect_labels.py、dataset.py、objective.py、train.py、evaluate.py、profile.py。不得声称这些文件已存在。import旧模块前检查其副作用、默认路径和自动授权写入。

测试用例：
- action绝对单位、raw served slice与mask末端一致；
- teacher proposal不等于executed action；不同续跑者标签不混合；
- 空正集/负集、NaN与非法提案按协议处理；
- 整root分区，所有cut/样本继承祖先，验证未来字段禁止；
- 同输入同权重前向一致，冻结encoder训练后hash不变；
- 训练停止恢复的optimizer/RNG/sampler与计数连续；
- 每臂真实窗口与更新数守恒，microbatch不是effective batch；
- 显存测量包含encoder/constructor，部署包不加载teacher；
- 真假接触fixture与子步/body覆盖，未资格接触不进机制标签；
- 缺失UNKNOWN不变成0成功、旧STOP不可被新的默认值清空。

## 7. 数据结构与审计

bank row：root_id、split、source_rollout_hash、control_cut、native_state_blob_hash、RGB/history_hash、rng_state_hash、base_checkpoint、teacher_checkpoint、proposal_id、proposal_kind、action_units、served_lane_map、proposed_chunk、actual_actions、continuation_policy_hash、remaining_horizon、termination_reason、native_success、support_label、unknown_reason、cost。

training row还需original_ancestor、normalizer_hash、valid_mask、anchor_role、selected_positive_id、all_proposal_ids和sampling_weight。不得删除负集后宣称所有teacher提案都成功。teacher_rng重复采样和state数量分开报告。

每个run输出result/table必须可从episode rows重算；文档中数值不能手填。模型整体大小、推理活动组件和训练-only参数分别列。可恢复checkpoint与可部署inference bundle不是同一种工件。

## 8. 止损及后继决策

保持旧N33、GRU和残差SAC关闭。新方法若只能改善loss或局部接管而无自主reset收益，SCIENCE_FAIL。若普通KD/常规权重解释全部增量，NOT_DISTINCT_OR_UNNECESSARY。若样本和预算不足以判断，INCONCLUSIVE。

当前周期最多两个有区别候选；下一版本必须有可区分的新预测，而非调seed、换名字或放宽success/保持门。保存所有失败/未知与cost，不能把没有positive的cut替换掉。

若瓶颈确实是表示缺失，提交NEW_INFORMATION_ROUTE_PROPOSAL而不是继续强行使用ETCD；比较其所需新监督、可部署信息与已有几何/历史失败的差别。新候选另定合同，旧结果不改。

## 9. 第一批实际交接

R0接受AB-B长期目标、确认现有运行所有权；E执行B00清单与祖先图；N并行做直接先例全文审查；B工程角色只实现/测试无副作用adapter设计；S提供双主张和功效草案。没有合格输入/资源时继续这些CPU任务，不宣称GPU已启动。

下一次HANDOFF必须回答：瓶颈证据是否新的？直接先例是否已排除等价描述？teacher是否资格？哪些数据真实可用？预算/存储谁负责？最小下一动作是什么？所有数字来自哪个原件？

当前交付只到规划、可运行公共审计/统计工具及其合成测试。研究推进的下一项科学实验必须在宿主环境按上述门完成，不能由本包的测试PASS冒充。