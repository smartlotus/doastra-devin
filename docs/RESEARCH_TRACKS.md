# 研究成果分线：短程已完成，新长线按阶段门推进

> **当前权威状态（2026-10-19）**：L1 能力包络/部署资源[完整英文论文](../papers/20261019_capability_envelope_resource_study_v1/main.pdf)已交付，11 页、7 表、3 图，anonymous/unsubmitted local draft；[最终验收](../reports/20261019_l1_envelope_paper_closeout_v1/FINAL_ACCEPTANCE.json)及[交付包凭据](../reports/20261019_l1_envelope_paper_closeout_v1/PACKAGE_RECEIPT.json)为依据。它是描述性实证成果，不是新泛化方法成功。旧 P2 为 INCOMPLETE_799_OF_800 / Source A FAIL；旧 P3 CLOSED。D1a 已完成 20/20 有效，home 3/4、shifted 3/16、TEACHER_OR_TASK_NOT_QUALIFIED；D2 NOT_RUN，relative-action utility UNTESTED。旧 route handoff 中 D1a NOT_RUN 是历史快照，最新结果以[最终 D1a 报告](../reports/20261019_d1a_teacher_screen/FINAL_SCREEN_REPORT.md)为准。

> **L2 当前索引**：[下一阶段执行书](../webhelp/L2_下一阶段研究执行书_AI版_20261019.md)保持 PROPOSAL_ONLY / execution_authorized=false。用户要求接续允许的 M0 索引收束与 M1 CPU-only 观测/阶段/接口审计；M1 前后均不据此自动训练、调用教师或启动新物理实验。实际门判据和后继 NONE/PENDING 见[本轮证据](../reports/20261019_l2_observation_phase_recovery_v1/)与 `.ops/PROJECT.md`。长期新方法、独立验证目标仍未完成；独立 SmolVLA owner 不变。

## Historical routing snapshots (superseded for current scheduling)

以下日期段落保留原当时语境；其中“当前”“正在训练”“NOT_RUN”等不得解释为今日运行状态，也不授予后继发车权限。


> **当前调度（2026-10-18，用户选定新计划并要求持续目标）**：用户已明确要求实施[状态输入消融／状态鲁棒视觉控制计划](../plans/20261018_state_robust_visual_control/L1_LONG_TERM_DIRECTION_AI_EXECUTION_20261018.md)，并建立持续自动推进目标。原暂停对这条新路线解除；旧方案一、四已关闭版本保持关闭。当前从 P0 身份／合同和 P1 历史 RGB、state producer、预处理审计开始，不跳过门槛进入训练。随后仅按 P2→P3→P4→P5 的晋级门顺序推进；BLOCKED、STOP、ROUTE_CLOSED 仍有效。原文已逐字复制到项目并记录来源 SHA；当前[报告目录](../reports/state_robust_visual_control_20261018/)和 `.ops/PROJECT.md` 是接手入口，单独 SmolVLA owner 不变。下面暂停与其他日期段落保持历史语境。

> **P2 当前更新（2026-10-18 19:25+08）**：双来源资格保持；原存储草案已按既有 ACT 协议修订。旧训练实现的匹配采样与 serving 缺陷通过安全 STOP 关闭，保留在 4,830 步的 checkpoint 及所有失败成本。经完整 CUDA 恢复和实际输入资格测试，独立[恢复合同](../plans/20261018_state_robust_visual_control/recovery_v3/CONTRACT.json)已启动；Source A／FULL／7101 固定 5,000 更新端点完成，正在训练匹配的 MASK。科学规模仍为 8 模型／800 开发评测，尚无正式闭环结果。[当前证据](../reports/state_robust_visual_control_20261018/P2_RECOVERY_CURRENT_PROGRESS.json)及 `.ops/PROJECT.md` 是入口，不再使用已知有缺陷的旧 evaluator。

> **当前调度（2026-10-18，用户要求收尾后暂停）**：当前 PushT 长线方案一未建立所需的归因与独立确认结论，方案四已测版本也未获得稳定合格增益，达到用户指定的停止投入条件。完成结果归档、交接与备份后暂停，等待用户确定新方案；不自动开展新实验、诊断、网页审议、后继方案设计或论文扩写。旧持续实验授权不能覆盖本次暂停。长期目标仍未完成；这不是对全部相关方法家族的否证。最新正式运行已经自然完成，保持关闭，当前无活动长线实验或待发网页任务。详见[暂停收尾记录](../reports/first_outcome_campaign_20261018/USER_PAUSE_CLOSEOUT_20261018.md)及 `.ops/PROJECT.md`。短线 V2 成品保持原样，独立 SmolVLA owner 的任务不由本次收尾改动。下方各日期段落是历史快照，不构成继续执行指令。

> **当前调度（2026-10-18，首次在线任务学习完成）**：短线[ACT V2论文](../papers/20261017_fte_paper_v2_act/V2_manuscript.pdf)已交付。按用户取舍停止追加方案一，长线仍以方案四的有效轻量方法、独立验证和完整英文论文为目标，但尚未达成。五个既定几何/辅助/记忆/数据/投影版本均已关闭；随后首次正式在线任务结果学习已完成256训练尝试及60有效评测：[完整结果](../reports/first_outcome_campaign_20261018/RESULT_REPORT.md)为BASE11/20、FRESH5/20、HELD5/20，分别救1损7/救2损8，未过收益/保持门。每组同一个初始成功训练ID2710181029保留不替换，128尝试中127有效；最终评测全有效。独立[完整存档审计](../reports/first_outcome_campaign_20261018/FINAL_ARCHIVE_AUDIT.json)通过279源码/输入、230753转移、38577查询及全部1692存档RGB哈希核验，缺失像素不冒充重构。Astra裁定STOP_EXACT_OUTCOME_RECIPE，不调参数/加seed/挑早期模型补救，当前无active实验或pending网页。已整理独立[英文结果工作稿](../papers/20261018_outcome_feedback_development/RESULTS_SECTION_DRAFT.md)，不改短线历史论文、不称长线方法成功。新研究必须有区别于已关闭证据的预测和明确贡献问题。实时交接以.ops/PROJECT.md为准。

> **当前目标与调度（2026-10-17）**：长线具体锁定为[方案一受控归因 → 条件性方案四轻量关系／终局头](../plans/20260922_long_term_generalization/LONG_TERM_GOAL_20261017_v2.md)。160单元新ID复核已封存，注册比较因4个初始成功无效单元为 `INCOMPLETE_FOR_REGISTERED_COMPARISON`，不称独立确认。按用户要求长线暂停，先完成[短线任务01的公平ACT对照与V2论文](../plans/20261017_fte_first_paper_act_baseline/EXECUTION_PLAN.md)；恢复长线须等用户明确指令。实时停点以 `.ops/PROJECT.md` 和明确run为准，下面旧“最新”段落保留为历史。

> **最新 PushT 周期（2026-10-12，N33 恢复示范学习）：** [完整结果](../reports/recovery_learning_20261012/N33_RESULT_REPORT.md)及[原始核验](../reports/recovery_learning_20261012/N33_RAW_AUDIT.json)已完成，Peru冻结CLI真实IPC发车/审计，4×200更新、12配对续跑、0新教师查询/初态，实际AdamW3600→3800；读法 `recovery_local_gain_not_established`，关闭此替换配方。A/6101新增227动作局部恢复，但丢失旧收尾；B两个种子均停滞。恢复1/4对0/4与保留1/2对2/2互相抵消，不以总均分0pp掩盖局部行为。五采样器与原始动作/银行/掩码核验PASS，独立确认及独立模型审查未执行，长期目标未达。已补CPU首块诊断，下一[未发车机制设计](../plans/20261012_recovery_learning/N34_MECHANISM_PLAN.md)区分初始纠正与后续覆盖；S1边界保持。

> **N32 后续状态更正（2026-10-14）：** 上述 N32 记录保留其当时的历史语境；N33 随后已经实际执行并完成，详见 [N33 结果](../reports/recovery_learning_20261012/N33_RESULT_REPORT.md) 与 [状态更正](../reports/recovery_learning_20261012/STATUS_CORRECTION_20261014.md)。N33 为4×200更新、12个已知状态续跑、0新教师查询/初态，读数 `recovery_local_gain_not_established`；精确替换配方已关闭，不得将下述历史“N33尚未执行”句子当作当前状态。当前候选是独立、未发车的 N34 机制诊断；L1 有效性、确认和新颖性仍未成立。

> **最新 PushT 周期（2026-10-12 14:28）：** [N31 完整闭环迁移](../reports/coupled_transfer_20261012/N31_RESULT_REPORT.md)完成 80/80 有效回合，全量原始复算 PASS。固定 N30 控制/候选端点，在 20 个未执行过的 home 初态上，6101 为 10/20→11/20（+5pp，95% 配对区间 −10～20），6102 为 11/20→10/20（−5pp，−25～15），注册 `transfer_not_established`。两控制合格；不能把小样本未过门写成等效或所有纠偏方法无效。预定独立确认池未打开，不追加同版训练、种子或回合。保留 [N30 局部学习](../reports/coupled_learning_20261012/N30_RESULT_REPORT.md)：两个候选能恢复同一已监督耦合收尾状态，但局部能力不等于完整任务净增益。下一项已完成 [真实失败状态选择及有界诊断方案](../plans/20261012_coupled_transfer/NEXT_RESEARCH_PLAN.md)，两个固定 candidate-only 损失态，尚未执行新教师查询或仿真。L1 方法有效、独立泛化确认、新颖性仍未成立；S1 保持既有完成边界。以下旧“最新”段落是历史入口。

> **最新主线结果（2026-10-11 16:46）：** [N11结果](../reports/matched_execution_loss_20261011/N11_RESULT_REPORT.md)80/80完成，全量原始证据复核PASS，健康相机下控制两种子均8/20、候选11/20及6/20；配对差+15pp[-5,35]、-10pp[-25,0]，注册 `no_matched_loss_signal`，关闭精确匹配目标，不放宽门/加seed/调系数。初始化依据冻结的固定seed代码重建，不冒称有旧control初始权重存档。下一步已准备 [N12教师可达性诊断](../plans/20261011_teacher_reachability/RESEARCH_PLAN.md)：选取接近/旋转/收尾组各首两个不重复开发reset（选择时未看teacher结果），六回合，无训练，原DDPM100教师，相机与动作来源检查，45分钟/1202 attempted-call上限。它是行为/监督预算诊断，不是新方法或独立确认。

> **并行记录（2026-10-11 10:19–11:07，F4 之后的四步）**：[步4 disjoint 池确认](../reports/pool_confirmation_20261011/STEP4_CONFIRMATION_REPORT.md) 判 **`not_confirmed`**（合同 c9701b3a，240/240 完成，两模型各 864.4s/796.6s，0 新训练 0 教师查询）。池 disjointness 由盘上 **25 个既往池**算出（含只记种子区间的 G 系列池，以及 F2 那份嵌在合同里的池），窗口 20289001..20289901 整段为空。**复现到的**：唯一有信息量的模型上 h1 只执行头一条比 h6 差 **−37.50pp**（18/3，p=0.0015），聚合把它救回 **+30.00pp**（14/2，p=0.0042）。**没复现的**：F3 那个 te−h6＝+0.00pp 的"平价"——这里点估计 **−7.50pp**（7/4，p=0.549，与 0 不可区分），所以"聚合可完全替代跟随队列"在自有池之外不成立，只能说救回了大头。**新且不舒服的**：6102 那个头在新池上三臂全 0/40（chunk 调用钉在 1000，回合全部超时），而它在 F3 池上是 21/40，两池记录的初态几何统计等价 ⇒ 存在未被 dxy/yaw 捕获的 **种子×池交互**；这也说明 F3 的"两模型一致"可能只是两个头共享同一个走运的池。仪表这次是正向证明：三臂 240 单位 0 无效、每模型 40/40 初态哈希一致、h6/h1 lane accounting 80/80 误差 0.0、**te 80/80 用存档 chunk 逐位重建执行动作（最差 0.0e+00）**。[步3 三倍预算](../reports/recipe_stability_20261011/STEP3_RECIPE_STABILITY_REPORT.md)判 `control_still_at_floor`（9000 updates：uniform 8/20 与 0/20，candidate 0/20 与 0/20；训练各 162–186s），按自身规则**不再往上加预算**；它排除的是"F4 只测了个欠训配方"（唯一有信息量的种子上对照 9→8、候选 1→0）。步1 参照探针判 `path_equivalent`（F3 可解的 18 态复现 17/18，首150步动作幅度中位差 0.000205，92s），故原计划步2（换路径复跑 F4 对照）**被证据取消**。方法有效性、独立确认、新颖性三个旗标**仍全为 false**。本节与上方 N11 是并行对话各自独立算出的相邻负结果，未互相充当确认，也未合并成一条主张。

> **最新主线运行（2026-10-11 16:37）：** [N11匹配初始化学习](../plans/20261011_matched_execution_loss/RESEARCH_PLAN.md)已实现、12项受影响CPU工程测试通过并自动发车。复用N8普通监督固定控制，只新增两个3000更新候选；λ=0工程夹具可逐位复现原训练，λ=1是目标差异。视觉按N10修复并逐窗口验证；原F4二十态四模型H6共80回合。独立worker确认存活，第一候选端点完成，第二候选正在训练。初始化证据是冻结代码的确定性重建及fixture匹配，不冒称找回了旧控制没有存档的step-zero权重。新运行 `runs/matched_execution_loss_20261011`，不是方法已支持；结果尚待全量门与原始证据核查。

> **最新主线结果（2026-10-11 16:12）：** [N10复核结果](../reports/visual_calibration_20261011/N10_RESULT_REPORT.md)完成120/120，源/端点/配对初态/动作来源/预算与每次相机校验回执复核通过；两种子普通监督头在F4/F3/P7为7/4/5及4/5/5，旧头为4/5/6及6/5/3，各单元10回合，注册 `baseline_calibrated`。所有四模型的30个首次chunk均不再恒定。N9的实测渲染释放故障是对旧多模型地板分的具体技术解释；N10是在固定权重下修正感知/测量，不是学习增益。N10保存每次相机SHA/统计回执但没有全部原RGB像素，独立核查该部分是回执与冻结guard代码证据，不能宣称逐像素重建全部窗口。下一步是 [N11匹配初始化的执行对齐学习草案](../plans/20261011_matched_execution_loss/RESEARCH_PLAN.md)，正在准备未发车；复用已校准普通监督控制，两个新候选头，健康视觉的80回合配对试验。方法有效、独立确认与新颖性仍未成立。

> **最新主线资格更新（2026-10-11 16:00）：** N8完成120回合，原注册输出 `baseline_not_calibrated` 保留；第一个模型seeded6101在F4/F3/P7为7/10、4/10、6/10，后三个模型均为0/10，且各自的30个初态只产生一种首次chunk。N9随后在两个隔离进程、三固定状态、三个生命周期阶段共18条观测中复现：原生关闭辅助renderer后双相机3/3全黑；先绑定自身GL并释放MjrContext后3/3图像正常，物理指纹不变，原始图像/收据全验。见 [N9结果](../reports/perception_lifecycle_20261011/RESULT_REPORT.md) 和 [N8解释限定](../reports/baseline_stability_20261011/PERCEPTION_QUALIFICATION.md)。因此不能把N8后续模型地板分当作纯种子能力证据。N10已另立合同并自动发车：复用原四权重/原30初态，120回合，仅修复上下文释放并逐次验相机，不训练；入口 [N10计划](../plans/20261011_visual_calibration/RESEARCH_PLAN.md)。旧结果不覆盖，修复不冒称方法增益。当前对话仅推进PushT主线。

> **最新主线索引（2026-10-11，后续诊断已完成，N8准备未发车）：** 路径复核 `runs/ref_path_probe_20261011` 判 `path_equivalent`，在F3成功态上复现17/18，削弱了“F4评测接线导致旧头0分”的解释；池内旧头退化仍不能推广为所有池。`runs/recipe_stability_20261011/RESULT.json` 在9000更新下普通/执行对齐6101为8/20与0/20，6102均0/20，判 `control_still_at_floor`，不再追加训练步数。`runs/pool_confirmation_20261011/RESULT.json` 完成240回合：6101 H6/H1/TE=20/40、5/40、17/40，6102三臂均0/40，注册判 `not_confirmed`，不得继续把F3读法说成独立确认。下一项已准备代码是 [N8可复现基线校准与跨池稳定性](../plans/20261011_baseline_stability/OPERATOR_GUIDE.md)，先做离线拟合/初始化核查，再两次显式固定随机状态的普通监督头训练及三个已用池120回合H6校准；这是开发校准，不是新方法。没有发车。下方旧快照与原始产物保留。当前对话本轮交接后只负责PushT主线，范围见 [.ops约定](../.ops/MAINLINE_CHAT_SCOPE_20261011.md)。

> **最新 L1 事实（2026-10-11，F4 执行对齐学习判负）：** [F4 结果报告](../reports/f4_learning_20261010/F4_RESULT_REPORT.md) 评测 200/200 COMPLETE。主判据（事前冻结于 RESEARCH_PLAN.md，合同 JSON 内无 decision 表）candidate−uniform = **6101 −40.0pp**（9/20 vs 1/20，不一致对 9/1，p=0.0215）、**6102 0.0pp**（0/20 vs 0/20）→ 命中停止规则"候选没打赢对照 → 关闭 F4、保留负结果"。四次训练各 67–71 秒；缓存 27 文件哈希全验，列出 24 条训练回合仅 23 条可用（那条 `steps: 10` 凑不出合法六上下文组，属设计）。10 个模型×模式跑同一组 20 个物理初态（20/20 初态哈希一致）故全为配对比较。两条必须分开的诚实项：① 心跳 `loss` 是 total 且两臂定义不同，故数值不构成拟合优劣证据；6102 对照臂在地板上，所以否证的只是"**这份配方**加执行对齐损失有用"。② **TE 在新权重没复现 F3 平价**（每个 TE 组合 0/20），因 `evaluate.py` 未接 chunk 仪表而**无法**逐位自证，只报"未复现且不可自证"（TE 确在动：mean|a| 0.149–0.214，零动作步 0.000）。**副判据不可用且不粉饰**：`old_fte_*` 这里 0/20 而 F3 里 18/40、21/40；已验端点逐字节同一份文件、F3 的 `ObservedServer.chunk` 原样返回、两池统计等价（dxy 0.0384 vs 0.0405、yaw 29.3 vs 29.7）、差距非步数构成（只看满 1000 步：中段 mean|a| 0.1154 vs 0.1955，而首动作一致 0.0757 vs 0.0732）——机制未定，故**不**主张新头打赢旧部署。准备件五缺陷（entry 缺含环境致双击发车立刻 `Missing HF_HOME`、监视器绑 `current_run` 看不到回合进度、评测缺仪表、`cache_hours` 名义值无 `Budget`、`RESEARCH_PLAN.md:39` 陈旧地说 BAT 是 hold）均在 F4 哈希闭包内且其 `validate()` **无追加式准入链** ⇒ 运行中一律未改，跑完后由下一份合同自带修复。我第一次绕开 entry 的发射即刻失败且零科学产物，整份保留于 `runs/superseded_f4_learning_20261010_envfail_032c347f`。方法有效性、独立确认、新颖性仍**未成立**；主线最便宜的剩余信息仍是 disjoint 池复跑 F3 三臂（实测约 22 分钟）。

> **最新 L1 事实（2026-10-10，F3 时间集成能否收回计划尾巴）：** [F3 结果报告](../reports/ensemble_split_20261010/F3_RESULT_REPORT.md)已完成 240/240 回合（两固定模型 × 40 个**全新采集**的 home 初态，种子区间 20285001… 与 G2 池及已消耗的 F1/F2 池都不相交 × 3 个既有执行模式），0 无效格、0 新训练、0 教师动作查询，两模型预算 1279s 与 1310s（上限各 5400s）。按**事前冻结**的读法判为 **`ensembling_recovers`**：`baseline_te − baseline_h6` 在两模型都＝ **+0.00pp**（不一致对 4/4 与 6/6，精确 McNemar p＝1.000），而 `baseline_te − baseline_h1` 在两模型都＝ **+37.50pp**（1/16，p＝0.000275；2/17，p＝0.000729）；F1 那条对照在全新池上复现为两模型各 −37.50pp。40 个配对初态成功数：6101 h6 18 / h1 3 / te 18，6102 h6 21 / h1 6 / te 21。结论：F1 测到的损失来自**只执行未聚合的头一条动作**，不是观察变新——与 F2 的 truncation_dominant 一致；按合同该分支的原话，集成只是"可在学习阶段检验的部署侧补救"，**不构成方法主张**，也不便宜：每回平均查询次数 100/928/618（6101）与 89/865/563（6102），即用约 **6 倍查询代价**换来与跟随计划相同的成功数。仪器同样前进：这是本栈**第一次**把生成的预测 chunk 入库，80/80 个 `te` 单位能用存档 chunk 逐位重建实际执行动作（最大绝对误差 `0.0e+00`），而同一个重建在 `h1` 上 0/80 拒绝匹配，因此该吻合不是"永远说相同"的量具。离线重读还显示 6 条 lane 窗口上的"新近"权重几乎平直（1.000→0.951，归一化 0.1709→0.1625，每步平均有 5.9/6 条预测参与），即 `h1_te` 是在**平均计划**而非偏好新帧；`h1` 每次丢弃的计划幅度 0.0065/0.0064 而重新条件化只把头条移动 0.0024/0.0023。本轮另记两处**我自己聚合里的缺陷**（不掩盖）：`worker.finish` 把 `paired_effect(te, h1)` 存进名为 `te_minus_h1` 的键（该函数返回 candidate−reference，故存档值与键名反号，按冻结阈值会把读法降级成 `unresolved`）；`config.prepare` 里一个多余逗号把 `ensemble` 归档成单元素 list，使父进程 `cfg['ensemble']['decision']` 在 240 回合全部提交后抛 `TypeError`。两处都由**会红的测试**覆盖（把改动退回去 3 failed，恢复后 9 passed），并经可验证追加式修订 `contract_runtime_revisions/001.json`（[修复证据](../reports/ensemble_split_20261010/AGGREGATION_REPAIR_VERIFICATION.json)）准入，只动允许的三份文件，`budget_changed=false`、`scientific_inputs_changed=false`，合同 digest、阈值与预算未变。因两模型的 `RESULT.json` 被父进程按 SHA 钉住，**未改写**，故管线自带的 `runs/ensemble_split_20261010/RESULT.json` 仍写 `unresolved`；科学聚合见 [F3_AGGREGATE_RECOMPUTED.json](../reports/ensemble_split_20261010/F3_AGGREGATE_RECOMPUTED.json)（用未改动的规则去套从原始收据重算的对照）。限制：这是 development 池不是独立确认集；te 对 h6 的 bootstrap 区间较宽（6101 为 −12.6～+15.0pp），±5pp 说的是冻结点估计判据而非紧等价；`research/lane_provenance.py` 不在 F3 哈希闭包内（91 条目，无顶层 `research/*.py`），只能以盘上 SHA-256 `26a880f4…` 等于 `HEAD` blob、提交于 18:00:50（早于 19:15:56 发车 75 分钟）来证明字节未动。下一笔预算按该分支原话指向"为学习检验集成"＝训练阶段决定，本轮未获授权也未发车。

> **最新 L1 事实（2026-10-10，F2 队列截断与观察时效的单因子拆分）：** [F2 结果报告](../reports/execution_split_20261010/RESULT_REPORT.md)已完成 40/40 回合（两固定模型 × 20 个**复用自 F1** 的 home 初态 × 1 个新条件），0 无效格、0 新训练、0 教师查询、**锚点回合重跑 0**，预算 821.7s/581.2s（上限各 1800s）。新条件 `baseline_lane0_frozen` 每步查询（与 H1 相同查询数）但把条件窗口冻结在 6 步块首帧，于是 `frozen−h6` 只动"计划是否推进"、`h1−frozen` 只动"帧有多新"。按事前冻结的读法判为 **`truncation_dominant`**：frozen−h6 ＝ **−60.0pp**（p=0.00049，[−80,−40]，不一致对 0/12）与 **−35.0pp**（p=0.0156，[−55,−15]，0/7），而 h1−frozen ＝ 两模型各 **+5.0pp**（p=1.0，[0,+15]）。结论：**F1 那个 −55/−30pp 不是"反馈更多"造成的，而是从不执行策略自己预测的后续 5 条动作**；下一份方法合同要修执行步长/计划推进，不得再靠提高查询率。限制：初态池 20278001–20278025 为配对而故意复用，故**不含任何新鲜初态或独立确认主张**，将来确认阶段必须与两次旧池都不相交；且块内窗口不变会让模型返回同一 chunk，使该臂把"不推进计划"与"块内动作恒定"捆在一起，不是纯步长消融。冻结与非空转、以及控制未注入噪声，均已从逐步相机哈希与 `applied_chunks` 独立重算。本轮另修两处编排缺陷（`prepare()` 未落盘合同；聚合读取不存在字段致 40 回合已提交却报 FAILED），均由可红测试覆盖并经已验证追加修订准入，合同 digest、阈值与预算未变。S1 轨道不受影响。

> **最新 L1 事实（2026-10-10，F1 新初态复验与真实反馈对照）：** [F1 结果报告](../reports/feedback_cycle_20261010/F1_RESULT_REPORT.md)已完成 240/240 回合（两固定模型 × 20 个新 home 初态 20278001–20278025，与旧池不相交），0 技术缺失、0 新训练、0 教师动作查询。两个结论：四个预先固定抽样/符号扰动的均值在新初态上**不再与 H6 分离**（−3.75pp [−18.75,10.0] 与 +1.25pp [−13.75,16.25]，而旧池为 +18.75/+13.75pp 且区间排除零），"单次幸运抽样"解释被进一步削弱但**天花板压缩与真无效尚不能区分**（H6 由 0.35–0.45 升到 0.55–0.65）；"每步只执行一个动作再取新观察"在两种子上均更差（−55.0pp，精确 McNemar p=0.00098，[−75,−35]；−30.0pp，p=0.03125，[−50,−10]），且反馈臂**没有一次救回**基线失败的回合。H1 同时截断六动作队列尾部，故"信息"与"截断"本轮不能分离；学生未学会新行为，H6 断点仍在旋转完成与收尾。该反馈频率路线不再作为下一份方法合同的依据；下一步是 `observe_only` 单因子臂（刷新观察但不重规划）在新的不相交初态池上约 40 回合，需新合同与用户明确发车指令。本轮曾于 13:35 被记为 FAILED，属**量具缺陷而非实验失败**（校验器按合同预备清单查格，回合实际按发车时具化的新初态提交，两者 seed 交集为 0），修复与身份准入见 [验证票](../reports/feedback_cycle_20261010/IDENTITY_REPAIR_VERIFICATION.json)；合同 digest、阈值与预算未变。S1 短程论文轨道不受本轮影响。

> **最新 L1 事实（2026-10-08，新短恢复验证）：** [40个新初态的三臂比较](../reports/recovery_validation_20261008/RESULT_REPORT.md)已完成。FTE、同触发学生重规划对照、短教师接管均20/40；主要配对差0pp。该固定接管版本未达到事前确认准入条件，另40个保留初态未执行。原 FTE 的有限 home 能力保留，教师查询成本与负结果保留；尚无独立恢复增益或新方法有效性结论。

> **最新 L1 事实（2026-10-08，当前计划逐项收尾）：** [完成审计](../reports/fte_plan_completion_20261008/COMPLETION_AUDIT.md)覆盖 A/B/C、第二种子、D、E2 及必要指标/媒体交付。E2 固定四训练初态中，原 FTE1/4、加速教师1/4、有限短接管2/4；尚无独立恢复增益确认。原 FTE 的开发能力保留，D 负结果保留。当前计划执行完成不等于长期新方法目标已实现。

> **最新 L1 事实（2026-10-08，D 分支）：** [学生状态纠偏已执行并完成](../reports/fte_plan_d_20261008/RESULT_REPORT.md)。52 次有效教师标签、两组各 1000 次同预算继续训练；纠偏与教师轨迹继续训练均 10/20，同轮原 FTE 12/20。离线拟合改善未产生开发成功率增益，停止该纠偏版本投入，保留原桥接、负结果和重复运行波动记录。尚无独立泛化确认或新颖性结论。

> **最新 L1 事实（2026-10-08）：** [FTE-6 教师表征桥接周期完成](../reports/fte_launch_audit_20261008/CYCLE_REPORT_20261008.md)：两训练种子在同一 20 初态开发集上均 11/20；同轮旧 BC 为 4/20 与 6/20，教师 17/20。代码、暂停恢复及本轮选定的第二种子分支已执行；旋转/收尾失败与旧 BC 重复运行波动仍需研究。这是开发能力信号，不是独立泛化确认或新颖性结论。S1 历史稿件不受此轮结果影响。

> **现行事实（2026-10-06）：** [G05R 服务修复轮已完成并关闭](../reports/skill_recovery_20261006/CURRENT_FACTS_20261006.md)——fresh 625/625、P2 等价 PASS、P3 质量门 MISS；教师 89/125，最佳 BC 20/125，旧 KD 学生 4/125（历史错位 KD 权重，**不是 G05R2 成绩**）。项目进入[技能恢复周期](../plans/20261006_science_first/PROJECT_SCIENTIFIC_RECOVERY_PLAN_20261006.md)：机制诊断 → 单一 R-BC 配方 → 配对开发闭环；G05R 不重跑，评测基 20261201 不参与训练。下方 2026-10-03 快照为历史记录。

> Latest L1 snapshot, 2026-10-03 rev_005: [G04 few-step control complete — both DDIM-10 and DDIM-25 miss the registered 5pp gate vs the DDPM-100 teacher; the distillation branch opens and needs a new authorization](../reports/deployment_direction_20261002/rev_005/G04_COMPLETION.md). Teacher baseline: home 84% / shifted macro 62%; DDIM-25 keeps home (0.0pp) with 3.89x speedup (NFE 25) but loses 6.0pp shifted macro; DDIM-10 loses -12pp home / -6pp macro (9.54x). Older snapshots below are historical. S1 remains a completed scientific draft, not a publication claim.

记录日期：2026-09-22。来源：用户明确要求将前面的论文归为已完成短程成果，后续研究以提出有效新泛化方法为长期目标。

| 轨道 | 状态 | 成果与入口 | 不应混淆的边界 |
|---|---|---|---|
| **S1 短程成果** | **已完成** | [Nature结构英文实证论文](../papers/20260922_nature_structure/README.md)及其已完成实验、图表、数据核对 | 科学初稿完成；不表示论文已投稿、录用或发表，也不表示提出了有效新泛化方法 |
| **L1 长期成果** | **能力/资源实证论文完成；有效新方法目标未完成** | [20261019 论文](../papers/20261019_capability_envelope_resource_study_v1/README.md)；[L2 CPU 审计提案](../webhelp/L2_下一阶段研究执行书_AI版_20261019.md) | P2 INCOMPLETE799/800，D1a teacher/task 未合格，旧 P3 CLOSED；L2 PROPOSAL_ONLY，不自动开启训练 |

机器可读索引：[RESEARCH_TRACKS.json](../plans/RESEARCH_TRACKS.json)。它是任务分线索引，不是另一套运行状态机；实际实验状态仍查明确run的原始记录和gate。

## S1 已完成的范围

现有局部确认、九学生覆盖/执行模式实验、N8配方敏感性证据，已整理为完整英文实证稿。
论文科学内容、四图一表、原始记录对账和可复算构建已交付。此前英文与中文版本均保留。

作者与单位、基金和利益声明、公开数据链接、编辑性修稿、选刊、投稿及评审意见处理是S1的后续事务。
这些事务尚待办理不改变“短程成果已完成”的分类。不得为了等N9结果而无限延长或重启这篇短程论文。

## L1 正在推进的范围

目标是从现象研究走向可复现、可解释、预算受控且经独立验证的泛化方法。内容包括：

- N9：2026-09-27正式完成78/78单元、7800回合；下一步见[结果分析](../plans/20260927_post_n9/RESEARCH_FINDINGS.md)与[科研计划](../plans/20260927_post_n9/NEXT_RESEARCH_PLAN.md)。空间基线完成不等于新泛化方法有效。
- N10：独立示范队列与优化种子交叉的因果对照准备。
- 候选方法：配对空间失败驱动的数据采集、必要时的关系表示/一致性干预、消融和新颖性核查。
- CubePlace 抓取放置与 PushT 为并列任务方向。CubePlace 已有独立工程链路且 20-update 双臂工程微预演通过，学生原闭环仍为 0/20，500-update 采样双臂尚无完整效果结果；它自己的学习校准、空间响应、干预与独立确认按[任务计划](../extensions/manipulation_lab/plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md)推进。
- 跨任务综合要等两任务各自有完整证据后进行；CubePlace 的任务成功定义和四维动作不能套用 PushT 的二维阈值或旧 run。

不得把长期计划、合成测试、未运行训练或代码实现写进S1作为已完成科研结果。
若将来长期方法得到足够证据，应形成单独的方法论文或明确的新版本研究产物，而非悄悄改写短程历史结论。

## Agent 路由约定

1. 用户说“继续研究/开发”，默认沿L1推进；用户说“修稿/投稿”，默认进入S1后续事务。
2. 进度报告分别列S1、L1；不要用一个“论文尚未完成/项目已完成”概括两个轨道。
3. L1分别记录计划、已实现代码、工程验收、真实实验、独立确认和新颖性结论，不跨级宣布成功。
4. 两轨都继承原项目权限：开发与离线验证可继续，正式采集/训练/发车需相应明确指令。
5. 用户指明 CubePlace/夹取方块时，进入独立任务计划和 `extensions/manipulation_lab` 的当前证据；不以 PushT/N9 的阶段状态代替它，也不因并列优先级而自动启动任一正式实验。

## L1 阶段执行结果（2026-10-02T02:58Z，机器可读版在 `plans/RESEARCH_TRACKS.json`）

用户授权跑计划书 03 的 §12/§13/§14（本文合称阶段 S1/S2/S3，与下方短程成果轨 "S1" 无关）。三段均已抵达各自终态：

- §12 复验：`POSITIVE_DEV_REPLICATION`，dG +6.25 pp、dH +1.00 pp，40/40 格，台账 7.104 h / 15 h。
  含义限于"该表示在两个新采集队列上于本版本复现"，不是方法结果。
- §13 名义能力：`BASELINE_NOT_QUALIFIED_CLOSE_VERSION`，`NEGATIVE_VALID`；候选与对照均 0.0 pp，门槛要求
  每种子 ≥10/50 且 +10.0 pp；200/200 次闭环评测合格，新池 48/48 家族不相交，GPU 3618.9 s / 2.0 h。
  单因子已被证实生效（预训练臂初始 conv1 = torchvision 参考值），因此这是一个**有效负结果**。
  遗留待查：两臂 0/200 成功，而历史八次同类 home 评测也只有 0 或 1 次成功——该任务在此配方下是否可达尚未验证。
- §14 方法试点：`METHOD_NOT_ADMITTED`。书面差异审查判 `NOT_DISTINCT_CLASSIFY_AS_BASELINE`，链在支付配对采集
  预算之前即终止；方法与试点代码全部交付并按门控等待证据。

§15（M02 功效设计、M03 独立确认）与 §16（M04 交付）未做；M03 在 M01 没有开发信号的前提下不应发车。

## G00 终局对账勘误（2026-10-02 goal reset 工作包）

`plans/20261002_goal_reset/` 计划包已入库，第一工作包只领取 G00–G02；G03 起一律需新身份＋用户明确发车指令。G00 已完成：终局链 `CHAIN_FINAL.json`（2026-10-02T02:58Z）为人可读事实源。勘误：冻结门 `require_each_seed_dG_positive=true` 从未被运行链 S1 分析器消费；按事前唯一注册的种子级量 `primary_estimand.dG_per_cohort_seed` 绑定语义，四个值为 [10.5, 8.0, −3.5, 10.0] → **该项未通过**（queue_b/seed 4421 = −3.5pp）。跨队列种子平均（3.5/9.0）无事前注册，仅作探针记录。因此：平均效应仍正向（dG +6.25pp），原始 `POSITIVE_DEV_REPLICATION` 标签按字节保留为历史输出，但**完整注册门未通过**（重构判定 `CLOSE_REPLICATION_AT_THIS_VERSION`）。未重跑、未加种子、未改阈值；证据在 `reports/deployment_direction_20261002/rev_001/`。运行链 S1 与论文轨道 S1 仍是两个东西。

