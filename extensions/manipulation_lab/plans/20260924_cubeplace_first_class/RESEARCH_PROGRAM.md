# CubePlace 独立研究路线：与 PushT 并列的 L1 任务

日期：2026-09-24。状态：**C1 新双臂 500 步对照和 C2 离线比较已完成；采样综合误差改善，但水平拟合门未过，学生能力仍未成立**。本文件是 CubePlace 的长期任务路线，不是后续训练、采集、评估或正式发车授权。现有 N9 运行、代码和控制状态不属于本计划的写入范围。

## 1. 决定与完成口径

PushT 与 CubePlace 在 L1 长期研究中是**并列的一等任务方向**。CubePlace 有独立的问题、数据队列、预算、成功判据、运行身份、阴性结果、确认实验和报告；它不再只是 PushT 方法完成后的可选展示。两方向共用可信的实验方法，GPU 和渲染仍按资源门串行使用。“同等重要”不等于给两种任务分配相同更新数、相同 reset 数或强制得到相同结论。

**项目尚未完成。** 已实现 SO100/MuJoCo 的 CubeLift/CubePlace 环境、仿真专家、RGB 数据、ACT 训练与恢复、闭环评估、采样器、预算保护及一键工程微预演入口。现有 CubePlace bundle 有 64 条已收录 episode，train/validation/test 为 40/12/12，来源于一个采集 run。既有 ACT 训练做过 3,000 更新，验证 L1 下降，但原闭环比较仍是 0/20；[诊断交付](../../reports/learning_repair_20260923/diag_002/DELIVERY.md)未发现足以解释失败的接口错误。

已运行的单示范采样对照中，uniform 完成 500 更新，motion-balanced 只完成 249/500 且超过单臂 300 秒上限；[原实验交付](../../reports/sampling_execution_20260923/experiment_sampling_20260924_002/DELIVERY.md)没有有效双臂效果指标。预算 v2 修复通过代码、CPU 测试和本次[工程微预演](../../reports/training_budget_audit_20260924/timing_001/MICROPROFILE_ANALYSIS.md)：两个新 arm 各完成 20/20，合计活跃 10.593 秒、整段墙钟 58.578 秒，证据验收通过。旧 balanced 长时变慢的原因仍未知；微预演没有采样效果指标，也没有新的学生闭环成功率。

“开发代码完成”“小集 500 更新完成”“学生会完成 CubePlace”“空间泛化改善”“跨任务方法有效”是五个不同状态，逐项由原始证据升级。PushT 的 S1 实证论文已完成，不因 CubePlace 尚未完成而重开；CubePlace 后续研究成果应另立报告或英文论文。

## 2. PushT 已完成工作的迁移方式

这里复用的是**验证层级和实验控制**，不是重新执行 PushT 的历史 run。PushT N9 尚不列为已完成工作的模板；本计划不读取或改变其运行状态。

| PushT 已完成的工作类型 | CubePlace 当前事实 | CubePlace 的对应工作 |
|---|---|---|
| 环境、专家、来源、切分和恢复审计 | 环境和 64 条单来源 bundle 已有；抓取/放稳判据与二维 PushT 不同 | 保留接触、抬升、释放、稳定性负例；扩数据前先审计独立来源和空间覆盖，不重跑已通过的接口检查 |
| N3：教师帧拟合与闭环落差 | ACT 3,000 更新后原闭环 0/20；水平动作诊断仍弱 | 先建立可信 home 任务能力，按失败阶段区分视觉定位、水平移动、抓取、搬运、释放和控制执行 |
| N4：示范队列 × 优化种子 | 现有 64 条来自一个 run，不能形成独立队列重复 | 新采集队列与学生优化种子正交；保留全部采集尝试和失败，先小试点再决定正式规模 |
| N5：嵌套示范剂量 | CubePlace 尚无有解释力的剂量曲线 | 在质量门通过的完整 episode 上做预定嵌套数量与固定训练曝光对照；现有 40 条 train 可做开发检查，较大候选剂量需新数据 |
| N6：覆盖范围和同数据模型对照 | 只有有限 home/单示范采样诊断；CubePlace Diffusion 学生未实现 | home 具备闭环信号后，再做目标/物体/共同位移覆盖；第二策略家族只在同输入、数据与预算合同可比时加入 |
| N7：固定模型的匹配 reset、严格证据包 | 已有少量闭环与基本配对工具，没有完整 CubePlace 空间矩阵 | 冻结模型、条件与 reset，核验任务实际初始状态，保留无效/失败轨迹与分母；先模型内配对，再跨独立队列归纳 |
| N8：训练配方敏感性 | CubePlace 500 步只是小集开发探针；不能代表足量任务学习 | 若 home 地板仍在，用单因素、同数据的更新数/调度校准；报告绝对成功率与成本，不做无界扫参 |
| S1：实证综合与英文论文 | CubePlace 尚无可独立确认的学生能力结果 | 按本任务自己的证据形成可复现报告；跨任务综合须等两任务各自完成确认，不把 CubePlace 草案写成 S1 新结果 |

因此，**应规划对应的研究门，不能机械重跑 PushT 的每一个 cell、37 条空间条件、旧 seed、旧二维动作头或旧论文构建**。CubePlace 的四维动作、接触和长时序阶段要求新的位置网格、可达性/可见性检查与失败分类。ACT 和 Diffusion 的原始方法分别见 [ACT](https://arxiv.org/abs/2304.13705) 与 [Diffusion Policy](https://arxiv.org/abs/2303.04137)；增加合成示范也须保留生成谱系，参考 [MimicGen](https://arxiv.org/abs/2310.17596)。这些文献提供候选方法背景，不是本项目模型成功的证据。

## 3. 最近一步：先把采样对照变成可解释结果

### C0 — 工程微预演与预算闭合

**C0 已完成。** 用户要求启动后，支线资源门通过；[微预演原始结果](../../reports/training_budget_audit_20260924/timing_001/MICROPROFILE.json)为两个 20/20 arm、COMPLETE、无预算超额，checkpoint/trace/初始模型均已核验。此前被 GPU 进程门拦截的尝试仍由 `RESOURCE_PREFLIGHT.json` 保留。原 249 步 balanced 未续跑。[Start_Budget_Microprofile.bat](../../Start_Budget_Microprofile.bat)绑定的这个 run 身份已经用过，再点击应拒绝覆盖。

### C1 — 新的同预算采样对照提案

**C1 已完成。** [原提案](../../reports/training_budget_audit_20260924/timing_001/REPEAT_EXPERIMENT_PROPOSAL.md)给出了两种预算选择；用户随后明确要求新的双方 500 更新实验，选择了各 500 更新/600 活跃秒方案。新 [EXPERIMENT_SPEC.json](../../reports/sampling_execution_20260923/experiment_sampling_20260924_003/EXPERIMENT_SPEC.json)在运行前冻结新种子、输入/代码/模型身份、评价门和 1200 秒总上限。未沿用旧 uniform500，也未调低原拟合/增益门。两臂串行完成各 500/500 更新，分别使用 24.750 和 24.922 活跃秒，预算合规；本次长时段没有复现上次 balanced 的异常变慢，但其历史原因仍未知。

这轮单示范 500 步是**开发性机制检验**：在天然 88 帧起点上比较固定 raw 动作拟合指标、两道既定门、采样频率和绝对成本。它已经完成并给出离线结果，但不是正式任务学习确认，更不是泛化结论。后续独立实验仍需具体授权和冻结预算。

### C2 — 对照运行后的第一张决策表

**C2 已完成。** [交付和原始比较](../../reports/sampling_execution_20260923/experiment_sampling_20260924_003/DELIVERY.md)显示水平 H 为 uniform 0.99311、motion-balanced 0.62893；预定单因素增益门通过。然而 balanced dx 运动误差 0.98353 且预测幅度 0.01365，未过 dx ≤0.5 与幅度 >0.05 的拟合门；dy 误差 0.27433。两道门未同时通过，故按原计划跳过开发闭环（0 reset），不把离线改善称作学生学会。当前进入下表“两臂均未达到预定水平动作拟合门”分支：先做 C3 的 home 能力与水平动作竞争假设诊断。

**C3 离线判别与 home 开发试点均已执行（2026-09-24 19:44 完成，用户手动 BAT 发车）。** [两臂全 train/validation 诊断](../../reports/c3_offline_20260924/diagnostic_001/DELIVERY.md)确认 balanced 的 dy 运动幅度恢复，dx 在两个分区仍仅约目标的 1.7%。随后按[冻结试点](../../reports/c3_home_pilot_20260924/experiment_001/HOME_PILOT_PLAN.md)运行独立 x 位移专家队列，六阶段串行完成：采集 20/20 成功（渲染，0 技术失败，`c3_x_offset_v1`）；训练前 dx 覆盖门 **PASS**（train 12 条/1070 帧，`|dx|>0.2` 帧 82 即 7.66%，正 54/负 28）；单优化 seed 875201 完成 1000/1000 更新，活跃 53.3 秒（上限 600，overrun 0），初始验证 L1 0.7011 → 最终 0.5829；四个新 home reset 875300–875303 两臂均 0 成功——训练后策略 4 次全部超时且**没有任何双爪接触或抬升里程碑**，训练前策略 4 次 policy failure。[阶段报告](../../reports/c3_home_pilot_20260924/experiment_001/HOME_STAGE_REPORT.json)与[新队列教师帧诊断](../../reports/c3_home_pilot_20260924/experiment_001/teacher_diagnostic/TEACHER_DIAGNOSTICS.json)：validation dx 运动帧 29、运动 MAE 0.9170、预测幅度仅为目标 0.0020（远低于 ≥0.25 的开发信号门），dy 同为 0.0016；test 分区未用于推理或指标。两个预注册开发信号 **dx_signal=false、home_signal=false**。

**解释边界：**这否定了“在该剂量下，仅给足正负 x 位移示范就能恢复水平动作”这一简单假设——标签确实存在且通过质量门，输出幅度却仍是目标的约 0.2%。但单个优化 seed 不能区分“假设错误”与“seed/更新数/剂量不足”，也不能排除观测侧竞争解释：新队列的专家 command target 与实测末端重建偏差在 validation 平均 x 2.07 mm、y 1.23 mm、z 3.73 mm（z 向 30% 帧 >4 mm）。按预设计规则：不据此设计同一干预的重复种子，不把验证 loss 下降或教师帧数值称作学生学会，也不在旧 bundle 插入真值。下一步候选是观测/动作合同层的可证伪假设（command target 可观测性），须另起任务/数据合同并单独授权。

**P1/P2 原语与 R1/R2 合同对照已把三个假设全部检验（2026-09-24 晚）。** 见[原语结论](../../reports/command_target_20260924/primitives_001/DELIVERY.md)、[R1 运行记录（干预空转，已作废）](../../reports/r1_contract_20260924/experiment_001/DELIVERY.md)、[R2 结果](../../reports/r2_contract_20260925/experiment_001/DELIVERY.md)。假设记账：**H1（标签稀疏）被 C3 home 试点否定；H3（chunk 平均吃掉 dx）被 P2 否定；H2（输入合同缺少水平参照）被 R2 否定**——R2 把干净的目标位置拼进 `observation.state`（digest `6ccfe90e…` ≠ 试点，通道活性已验证，L1 0.583→0.517），validation dx 幅度比仍只有 0.00253（门 0.25）、dx 归一化误差 1.0011（门 0.75）、home 0/4，两个预注册信号仍为 false；仅 dy 幅度比提升 8.8×（0.0016→0.0138）。**当前解释收敛到物体侧**：dy 要求近乎常量（偏置即可拟合），dx 是有符号差、必须定位立方体，而立方体只存在于像素中且小而易被手臂遮挡（估计器门证据：红色掩膜被手臂污染）。下一项候选是 **R3**：同队列、同配方、同 seed，把物体平面位置也显式加宽进状态向量；若 dx 仍不过门，则转 C4 剂量线（注意 `development_only` 更新数上限 1000，超过需 research 目的与单独授权）。不调阈值、不换 seed 挑最好、不重跑已耗身份、不把 dy 提升或 L1 下降说成学生学会。

**C4 阶梯执行史与当前状态（2026-09-25 晨更新）。** 首次发车（`_001`，用户点击 BAT）暴露 runner 两处工程缺陷：dose-4 完整训练后 `compare()` 参数不匹配崩溃；且"训练前基线"误建于训练后 checkpoint、与剂量入身份后的跨臂配对合同冲突（修复与重跑协议见 [experiment_003/METHODS.md](../../reports/c4_dose_20260925/experiment_003/METHODS.md) 附录 A/B）。修复重跑 `_002` 于 01:00 被外部会话中断（非实验缺陷，现场已归档）；`_003` 已打包并通过冻结校验，含每臂 `step_000000` 训练前基线、参数化身份后缀与发车前空闲 GPU 门。对其完整训练的 `_001` dose-4 checkpoint 的 CPU 教师帧补测显示 validation dx 两项门条件均决定性失败（幅度比 0.0054 / 门 0.25；误差 0.918 / 门 0.75）——4 条剂量在该配方下无水平动作；dose-8/12 是否过门仍待 `_003` 运行。R3（`goal_object_position_v1`，状态 6→10 维）已实现并测试，预注册见 [R3_OBJECT_REFERENCE_PLAN.md](../20260924_command_target_contract/R3_OBJECT_REFERENCE_PLAN.md)。

**C4 `_003`/R3 `_002`/C6 容量臂已全部执行完毕（2026-09-25，自动化守望按预授权链执行）。** 结果（完整记录见 [experiment_003/WATCH_NOTE.md](../../reports/c4_dose_20260925/experiment_003/WATCH_NOTE.md)）：**C4 阶梯判定"剂量不是约束"**——三臂 home 全 0/4，dx 幅度比 0.0054/0.0027/0.0025，示范 3× 未使 dx 上升（实际单调略降）。**R3 判定 dx_signal=false、home_signal=false**（物体平面位置显式入状态后 dx 幅度比仍 0.0056）——第 4 个阴性假设；但训练后策略首次出现双爪接触+抬升里程碑（2/4，baseline 全 0，全支线首次训练产生的抓取行为，记录性观察非门）。**C6 容量臂（dim_model 256）dx_signal=false、home 门 false**，但出现最强指标改善（dx 幅度比 0.0182、dy 0.8222 基本恢复、dx 符号准确率 0.90、0 次越界）且行为学里程碑仍全 0——指标改善与行为改善分离。评估侧的通道宽度缺陷（仅拼 goal 的硬编码）已在 R3 `_001` 退役后修复并经 `_002` 验证。C5 矩阵与 C7 确认按预注册规则正确保持关闭（home 仍 0/4 稳定成功，无 endpoint）。

**R3×C6 组合臂已执行完毕（2026-09-25 下午）。** 配置：**task_reference=goal_object_position_v1（10维，R3通道）+ dim_model=256（C6容量）**，假设两个单因素改进会协同增强。结果（完整记录见 [r3_c6_combined_20260925/experiment_001/RESULT.md](../../reports/r3_c6_combined_20260925/experiment_001/RESULT.md)）：**2/3 预注册门未通过**——validation dx 幅度比 0.0065（门 ≥0.25）、home 0/4（门 ≥1/4），仅 dx MAE 0.0820 过门（≤0.75）。**关键发现：组合效应不是简单叠加**——R3×C6 dx 幅度比 0.65% 介于 R3 (0.56%) 和 C6 (1.82%) 之间但远未达 C6 水平；dx 符号准确率 0.72 退化至 R3 水平（C6 为 0.90）；home 里程碑 0/4，R3 的抓取行为（2/4 接触+抬升）未复现。**单因素验证矛盾：** 相对 R3（只改容量 128→256）预期保留抓取+提升精度，实际抓取消失、精度略升；相对 C6（只改通道 2维→10维）预期保留精度+产生抓取，实际精度大降、无抓取。**候选解释：** ①大容量需要更多更新数利用显式通道（1000可能不足）；②10维输入在256容量下特征竞争或过拟合；③12集示范不足支撑10维×256参数空间。**下一步（按预注册"部分过门"路径）：** R3 多 seed 复验（3-5 独立种子）确认抓取信号可重复性 → 阶段分解分析定位失效子阶段 → 修正通道-容量交互假设。

**R3 多 seed 复验已完成（2026-09-25，3 个新种子 875211/875221/875231）。** 结论（见 [r3_multiseed_20260925/MULTISEED_REPLICATION.md](../../reports/r3_multiseed_20260925/MULTISEED_REPLICATION.md)）：R3 (_002) 的抓取信号**不可重复**——闭环行为 2/4 种子、抓取里程碑 ≤1/4、成功 0/16。R3×C6 组合实验的基准假设失效："R3 产生抓取行为"本身是单 seed 偶然。同时阶段分解分析（[phase_analysis_20260925](../../reports/phase_analysis_20260925/PHASE_DECOMPOSITION_ANALYSIS.md)，含启发式→专家真值校准修正）定位 dx 信号帧（|dx| 运动帧 ≈4 帧/集，由 x 位移 d 决定）为最稀疏的运动信号。

**M1 -x 位移放大实验已完成（2026-09-25 晚，3 seeds，用户授权采集）。** 单因素干预：新 reset profile `m1_transport_v1` 仅放大 -x 位移（0.030→U(0.050,0.060)；+x 经 `_001`/`_002` 采集工程验证受径向持物可达边界 √(gx²+gy²)≈0.2865 限制而保持 0.030，三次采集运行史见设计文档）。新队列 20/20 成功，数据门 PASS（dx 信号帧 4.0→5.5 帧/集）。**结果（[m1_transport_20260925/experiment_001/RESULT.md](../../reports/m1_transport_20260925/experiment_001/RESULT.md)）：同配方同通道（goal_position_v1/dim128）dx 幅度比 1.44%/2.20%/5.69%，为 R2 基线 0.253% 的 5.7–22×（勘误：初版误以无通道的 c3 试点为参照；正确同配方基线是 R2），3/3 方向复现，闭环 12/12 无越界，但 25% 门与 home 门未过（0/12）**。判定：dx 信号帧覆盖是 dx 学习的主要约束之一（H5 部分支持，首个方向性为正且可复现的数据侧干预），单独不足。C7 维持"无 endpoint"（home 0/12）。

**两个预注册后续臂的代码与配置已就绪（2026-09-25 深夜，用户明确"只做代码准备、不发车"）：**
- **加权臂（experiment_002，development 预算内）**：`Start_M1_Motion_Balanced.bat`——M1 数据 + motion_balanced 采样（既有已测试机制，冻结 manifest `configs/m1_motion_subset_20260925_001.json`，sha256 a9e8a75a…8456），单因素 vs M1-V1，预注册见 [experiment_002/PREREGISTRATION.md](../../reports/m1_transport_20260925/experiment_002/PREREGISTRATION.md)。
- **曝光阶梯（experiment_003，research 树）**：`Start_M1_Exposure_Ladder.bat`——独立研究队列（seeds 877000–877019，m1_transport_v1）→ research 数据集 → E0/E3/E5（1000/3000/5000 updates，同种子前缀阶梯），预注册见 [experiment_003/PREREGISTRATION.md](../../reports/m1_transport_20260925/experiment_003/PREREGISTRATION.md)。为此开启三处守卫（均有测试，见 `tests/test_research_exposure_paths.py`）：research 训练允许已验证的 task_reference 通道、research 采集允许 m1_transport_v1（仅此 profile）、collect 配置接受 reset_profile 键；rehearse 纯校验守卫前移至根路径检查之前。保持不变的门：research 训练仍要求 research 数据集（开发数据不入正式训练）、research 仍禁 manipulation_lab scope、未知通道仍拒绝。
- **归因勘误**：M1 结果的正确同配方同通道基线是 R2（0.253%）而非无通道的 c3 试点（0.20%）；M1 = R2 的 5.7–22×（已在 RESULT.md/WATCH_NOTE 修正）。

**加权臂已执行完毕（2026-09-25 深夜，用户手动 BAT 发车）：阴性结果。** motion_balanced 采样（冻结 manifest，p=0.5）下 dx 幅度比 **0.31%，比 M1-V1 同种子 2.20% 恶化 7×**（dy 同步恶化 43%→14%），home 0/4。按预注册规则 **H6（曝光分配是剩余约束）否定**——uniform 采样的全谱覆盖本身重要，约束排序更新为数据覆盖（✅）> 曝光分配（❌）。执行事故：BAT 的 compare 阶段因 run.ps1 的 PowerShell `--out` 绑定歧义失败（分析由助手补完；BAT 已修复并转 CRLF，`collect`/`prepare-data`/`compare` 已加入 venv-train 路由）。详见 [experiment_002/RESULT.md](../../reports/m1_transport_20260925/experiment_002/RESULT.md)。**剩余预注册路径：曝光阶梯**（`Start_M1_Exposure_Ladder.bat`，独立研究队列 seeds 877000–877019 → E0/E3/E5 前缀阶梯，预注册与代码就绪待发）。

**曝光阶梯已执行完毕（2026-09-25，用户 BAT 发车）：H7 方向性强支持——曝光是 dx 学习的主要剩余约束。** 独立研究队列（19/20 采集成功，1 次 +x 边际边界失败；数据门实质指标全过）上，同 seed 877101 前缀阶梯：**dx 幅度比 0.12%（1000u）→ 1.79%（3000u）→ 7.71%（5000u），单调上升 64×**；dx MAE 0.079–0.080 全过；home 0/12；25% 门未过。行为学同步：E0 无运动（0 越界）→ E3/E5 出现越界（策略开始真实水平运动但过冲）；E5 dy 幅度 97.7%（垂直轴基本恢复）。1000u 处 dx 处于高方差近零区（E0 远低于开发队列 M1-V1 的 1.44–5.69%），队列对比在该曝光下不可识别。按预注册规则：**下一步 10000 updates 臂需新预注册 + 用户发车授权**；过门 → 多 seed → C7 路径。详见 [experiment_003/RESULT.md](../../reports/m1_transport_20260925/experiment_003/RESULT.md)。

**曝光延伸臂 E10 已执行完毕（2026-09-25，用户 BAT 发车）：dx 门全支线历史首次通过。** 同 seed 前缀阶梯定格：dx 幅度比 **0.12%→1.79%→7.71%→62.08%**（1000→10000u，单调 517×），符号准确率 1.00、MAE 0.054；**0.25 门 ✅**；home ❌（0/4，0 越界）。闭环行为学首次接近完整链：**2/4 lifted 且搬运到目标带**（y 0.081/0.079），剩余短板 = 抓取可靠性（2/4 未抓起）+ 放置-释放-稳定末段。H7 完全确立：曝光是 dx 主约束，全部变化由更新数驱动。按预注册：**下一步 E10 多 seed 复验（需新预注册+发车）→ 确认后 C7 独立确认设计**。详见 [experiment_004/RESULT.md](../../reports/m1_transport_20260925/experiment_004/RESULT.md)。

**E10 多 seed 复验完成（2026-09-25 深夜，用户授权两条并行）：预注册判定复制成功（2/3），双峰性如实入档。** 三 seed：877101 dx 62.08%/lifted 2/4 ✅、877111 dx 37.85%/lifted 1/4 ✅（`_001` 被 Windows 文件锁崩溃退役后 `_002` 重跑）、877121 dx 0.06%/lifted 0/4 ❌。dx 门 2/3 + lifted 2/3 = **复制成功**，方法冻结（m1 研究队列 + goal_position_v1 + 10000 updates）。**双峰性**：约 2/3 概率学会 dx（38–62%），1/3 完全不学——与 validation L1 分离吻合，是配方的概率性质；home 仍 0/16。闭环阶段分解（CPU）定位两类失败：S1 从未抓取（2/4）+ S3' 提前释放系统性偏移 ~30mm（2/4）。**C7 状态升级：首次存在可设计主终点**（新队列上 dx 门通过率 + lifted 率；home 为未解决次要终点），执行需用户新发车授权（~1.5h GPU）。详见 [experiment_005/RESULT.md](../../reports/m1_transport_20260925/experiment_005/RESULT.md) 与 [闭环阶段分解](../../reports/m1_transport_20260925/analysis/CLOSED_LOOP_STAGE_DECOMPOSITION.md)。

**C7 独立确认已执行完毕（2026-09-25，用户授权）：确认阴性（1/3），按计划降级结论。** 全新队列（20/20 采集）+ 全新种子 879xxx × 10000u + test 分区首次读取 + 全新 home resets：test dx 门仅 **1/3** 通过（879111 25.55% + lifted 2/4 单人完整复现效应；879101/879121 近零失败）→ 低于 ≥2/3 判据。**重大伴随发现：6/6 seeds 完美分离——validation L1 < 0.2 ⇔ 学习（25–62%），L1 > 0.4 ⇔ 不学习（<0.6%）**；合并种子通过率 3/6 = 50%（Wilson [11.8%, 88.2%]），发现/确认两阶段差异属抽样。双峰性是优化收敛现象。home 0/16 维持。已确认事实链：曝光效应真实 + 种子级 50% 双峰 + L1 模态分离 + 闭环 S1/S3' 失败模式。后续候选（攻击优化双峰 / L1 机制研究 / 英文阴性确认报告与方法论文轨道）均需新预注册 + 授权。详见 [experiment_006/RESULT.md](../../reports/m1_transport_20260925/experiment_006/RESULT.md)。

**H8 重启策略臂已执行完毕（2026-09-26，用户授权自动执行），并按预注册原口径裁定为未达成。** 六候选池 879201–879251 的完整账目 = 1 基础设施退出（879201，910 更新 BUDGET_OVERRUN，未达筛选点，窗口均值 unknown 不凑值）+ 3 规则 P 筛除（1k 的 751–1000 窗口均值 0.519/0.408/0.474 > 0.40）+ 2 交付（879221/879251）。预注册主门是**恰好交付 3 个模型且三者全过 validation dx 门**，且明文规定"候选池学习种子少于 3"属失败分支、禁止追加；实际交付 2<3 → `primary_endpoint_met = false`、`scientific_status = preregistered_target_not_met`、`pool_exhausted = true`。两个交付模型的正面指标如实保留（validation dx 幅度比 0.3062/0.8875、test 0.2870/0.8252 均过 0.25/0.75，符号准确率 1.00，MAE 0.069/0.030，val L1 0.1519/0.0829 落学习带，lifted 各 2/4），但这是**分母为被选择 2 个的条件通过率**，不是六候选的交付产出，也不等于策略可靠率；分母不得事后由 3 改为 2。

**home 仍 0/8，且 dx 预测指标与闭环任务成功已解耦。** 按 `specs.SuccessTracker` 原任务规格重建八条既有轨迹（两个模型 × 同一四 reset 880300–880303，非 8 个独立训练重复）：**4/8 `released_off_target`**（抓取→抬升→搬运链完整，却在距目标 **23.4–35.4 mm** 处提前开爪，容差 18 mm；两模型各 2 例落在同一误差带 → 系统性提前释放而非随机滑落）、**3/8 `never_grasped`**（接近段对准失败，接触帧为 0）、1/8 接触但抬升门未过；**8/8 稳定尾 0 步**。该分类与 9/25 E10 独立推导的 S1/S3'（dx −23~−28 mm、dy +12~16 mm）跨日期复现。两类失效**类别不一致**，按规则提交异质性结论，不包装为单一根因。

**撤回与更正（历史文件原样保留，新引用以更正包为准）。** 本节早前写的"L1-C 达成""规则 P 样本外判别 5/5 无一误判""重启策略把盆地抽签变成可靠交付"三句**已撤回**：被筛除的三个种子只训到 1000 更新，其 10000 步终点是 `unobserved_counterfactual`，规则 P 的敏感性/特异性因此**不可识别**；预注册主评价分区是 validation，本队列 test 已被 C7/本轮多次读取，**不是 fresh test，也不构成新的独立确认**（C7 阴性 1/3 维持原判）；"false negative" 用法错误（正类 = 续跑且最终达门 → 应为 false positive）。可支持的表述仅为：规则 P 在 5 个可判种子上的判定与 1k 处 validation 轨迹一致（3 弃 2 续），2 个续跑者均达门（0 假阴性，n=2）；879201 显式记为基础设施退出，不静默移出也不反事实充当第三交付。驱动诊断调用缺陷（`run_cli` 把脚本绝对路径当 `-m manipulation_lab` 的模块名传入）导致 DECISION_LOG 末次 verdict 写 `diag_ok=false`，诊断当时系事后手工补跑；该链已由 ledger 重建（step_001000/step_010000 收据 hash 全匹配）。详见 [CLAIM_CORRECTIONS.md](../../reports/h8_adjudication_20260926/adj_001/CLAIM_CORRECTIONS.md)、[ADJUDICATION.json](../../reports/h8_adjudication_20260926/adj_001/ADJUDICATION.json)、[CANDIDATE_LEDGER.json](../../reports/h8_adjudication_20260926/adj_001/CANDIDATE_LEDGER.json)、[失效定位](../../reports/h8_adjudication_20260926/adj_001/FAILURE_LOCALIZATION.md)；历史原文见 [experiment_007/RESULT.md](../../reports/m1_transport_20260925/experiment_007/RESULT.md)（不改写）。

**下一动作（截至 2026-09-27 未发车、未授权）。** 依失效定位选定的单因素提案是 **A1「放置末段收敛」臂**：对 lower+release 相位帧做定向过采样（新冻结清单 = 新数据-采样合同因素，非纯代码修复），基线为 H8 两模型同配方 uniform，主门 = 交付 3 学习种子中 home `recorded_success ≥ 1` 的种子 ≥2/3 且 `released_off_target` 占比自 4/8 显著下降，预算上限 6 候选、`step_010000` 固定，旧 test/home 窗口只作开发回归（确认必须换全新队列）。执行前置：帧级相位清单的构造/校验代码与新测试尚未实现；新 launcher 必须以 `runpy`/直接脚本调用方式跑诊断并断言 verdict 与诊断 JSON 一致。两项主门皆失败则 `released_off_target` 假设否定，转 `never_grasped`（接近对准）为下一单因素。详见 [NEXT_EXPERIMENT_PROPOSAL.md](../../reports/h8_adjudication_20260926/adj_001/NEXT_EXPERIMENT_PROPOSAL.md)。

下一步开放问题：指标-行为分离与通道-容量非线性交互之下，通向稳定成功的路径（多种子复验 R3 通道的行为学信号、更深层配方消融、曝光对照或交互假设修正）需新的预注册与授权。

| 实际结果 | 紧接着做什么 | 禁止的解释或动作 |
|---|---|---|
| 一臂未完成、超额或身份/轨迹不一致 | 保留现场；定位技术问题，另拟同预算新协议 | 不用不同更新数比较 loss，不换名补跑失败臂 |
| 两臂均未达到预定水平动作拟合门 | 回到任务学习、观测和动作阶段诊断；优先验证 home 能力 | 不把采样假设判为全局无效，也不直接跑空间大矩阵 |
| 两臂拟合，但 balanced 无预定增益 | 采用较简单的 uniform 路径作为后续基线，记录采样负结果 | 不修改 M、概率或阈值后在同一评价集反复试 |
| balanced 离线过门，闭环仍无成功 | 最多执行原计划另行授权的有限开发 reset；按抓取/搬运/释放阶段查控制和观测 | 不把教师帧改善称为学生学会 |
| balanced 离线过门，开发闭环也出现信号 | 进入 C3 的新数据队列、优化种子与 home 能力复验 | 不用一条示范或一次优化种子宣称跨位置泛化 |
| C3 home 开发试点两个预注册信号均为 false | 回到观测/动作合同层的可证伪假设（command target 可观测性），另起任务/数据合同与授权 | 不把单 seed 负结果当成 x 位移示范无效的证明，不补采到显著，不在旧 bundle 插真值 |

两臂完整时先做离线比较；原[采样执行计划](../20260923_sampling_execution/NEXT_EXECUTION_PLAN.md)允许的至多四次开发闭环仍受其独立门和授权约束。若门未过，明确 `skipped`。无结果时不生成有利百分比。

## 4. 与 PushT 并列的 CubePlace 阶段门

| 阶段 | 研究问题与工作 | 出口证据 | 何时停止或降级 |
|---|---|---|---|
| C3 基础任务能力 | 在预先指定的新开发 home reset 上，重复训练种子并分解抓取→抬升→放置→释放→稳定阶段；必要时用 CubeLift 学生作局部诊断 | 原始闭环轨迹、成功/有效分母、阶段错误、完整成本；在看确认集前冻结实用 home 门槛 | home 仍接近地板时，先做一个有证据的配方/观测/动作假设，不开始大空间矩阵 |
| C4 数据队列与剂量 | 独立仿真专家采集队列 × 优化种子；嵌套示范数量，区分固定更新数与等曝光；保留来源与失败 | 独立队列清单、质量门、split、防泄漏审计和全部学生结果 | 数据不合格或剂量效应不稳定则保留负结果，不补采到显著 |
| C5 空间响应与分配干预 | task-specific home、物体、目标和共同位移；先校验视野、接触和可达性，再比较同预算 random/uniform/balanced 或覆盖规则 | 冻结条件、真实 reset 状态、固定模型配对成功率、home 保留、阶段失败与成本 | 基础能力或物理可行性不足则停止该矩阵；不事后删困难方向 |
| C6 配方、策略家族与机制 | 只有明确残留问题时做同数据 ACT 配方敏感性、Diffusion 等对照及关键消融 | 每次只改一个解释因素，报告模型/训练/推理成本和所有失败 | 不能把训练日程、网络和数据同时改变后称纯架构优势 |
| C7 独立确认与跨任务综合 | 冻结 CubePlace 方法和主终点，使用新队列/未用 reset；之后才与 PushT 对照任务依赖性 | 队列为重复单位的效果与不确定性、匹配基线、英文独立报告/方法论文条件评估 | 确认不支持则降级结论；不重读同一确认集调参 |

原[扩展设计](../../../../plans/20260922_manipulation_extension/PLAN.md)提出过 1 队列×2 分配×2 种子的开发试点和 3 队列×2 分配×3 种子的确认候选。它们仍是**待吞吐、精度和资源估算后审核的规模草案**，不是现在的运行预算。CubePlace 不因被列为并列主线就自动继承 PushT 的评测 reset 数或获得 GPU 发车权限。

## 5. 跨任务主张、资源与交接

PushT 与 CubePlace 各自先给出同任务内、同条件、同 reset 的绝对成功率和干预差异。两任务成功判据、动作维数、接触事件和几何尺度不同，不合并原始成功次数，不把相同 seed 整数当成跨环境相同物理状态。跨任务问题是“预先定义的干预效应方向和边界是否一致”，而不是两任务平均成功率谁高。任务特异的阴性结果同样是独立成果。

两方向共享项目方法标准，但保持代码、数据、run、STOP、锁和计划身份分离。GPU/渲染串行，实际窗口按每任务实测吞吐安排；暂停另一方向不授权检查或修改其状态。模型 checkpoint 可留在本地 `.runtime`，Git 报告必须给出来源、SHA、可重入路径和哪些大文件未上传。旧 0/20、旧两臂不完整结果及 S1 论文不被覆盖。

**下一执行交接：**先读取本计划、[C3 home 试点结果](../../reports/c3_home_pilot_20260924/experiment_001/HOME_STAGE_REPORT.json)、[C3 离线交付](../../reports/c3_offline_20260924/diagnostic_001/DELIVERY.md)、[观测/动作合同假设草案](../20260924_command_target_contract/OBSERVATION_CONTRACT_HYPOTHESIS.md)、[R1 运行记录（干预空转，已作废）](../../reports/r1_contract_20260924/experiment_001/DELIVERY.md)、[R2 结果（两信号 false，H2 否）](../../reports/r2_contract_20260925/experiment_001/DELIVERY.md)、[C4 修复与重跑打包交付](../../reports/c4_dose_20260925/experiment_003/DELIVERY.md)和[C5–C7 开发状态](../20260925_c5_c7_development/C5_C7_DEVELOPMENT.md)。C1/C2、C3 离线判别、C3 home 开发试点、P1/P2 原语、R1（空转）、R2（H2 否）均已执行；C4 的 `_001`/`_002` 身份已消耗（崩溃修复 + 外部中断，均归档），`_003` 阶梯与 R3 已打包待空闲 GPU 窗口。**当前待办按序二选一，发车由你手动触发**：(a) `Start_C4_Dose_Matrix.bat`（`_003` 三臂 4/8/12，先过空闲 GPU 门）；(b) R3（`Start_C3_R3_Contract.bat`；预注册见 [R3_OBJECT_REFERENCE_PLAN.md](../20260924_command_target_contract/R3_OBJECT_REFERENCE_PLAN.md)）——顺序上先 C4 后 R3，两者预注册门都与试点一致。C5 空间矩阵、C6 配方/第二策略族、C7 确认均需在相应结论之后单独授权；C5 可行性预检与 C7 确认统计模块已就绪并有测试。GPU 只允许独立 NVIDIA 卡且必须空闲窗口：`preflight(scope="manipulation_lab", render=True)` 对非零利用率或任何其他 compute 进程一律拒绝（发车前仲裁，与 N9 正式 campaign 串行），`runtime.require_dedicated_gpu()` 对 CUDA 不可用、非 NVIDIA 设备或与 `nvidia-smi` 不符一律拒绝，并把设备事实写进 run 身份。C4–C7 无自动预算。
