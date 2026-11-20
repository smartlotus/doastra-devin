# manipulation_lab

> **当前（2026-10-11）：P2头训练已完成，闭环评估待恢复。** 精确恢复目标为 `20261011_122421_residual_79f88a7a`；头1000/1000已提交。修复了已提交头单元恢复时的 progress 晋级，112项受影响测试通过；使用 `Resume_P2.bat` 恢复，不要重复发车或重训。

> **下一项（2026-10-11）：P2 可学习收尾残差＝代码已就绪，合同与入口尚未冻结，当前不可发车。** 计划书 §P2 条件提案的实现：把 P04 定位到的「学生自己的 z 下降越界」能力装进一个挂在冻结 ACT 学生之上的小头，**评测时解析修正器必须缺席**（unassisted trained student）。权限由代码强制：特征与监督标签只读 served joints/FK/已知 reset goal/命令流/公开地面，`audit_features` 拒绝 object、contact、success、tracker、teacher、phase、ee_pose、truth、test；地面从 `CubeEnv.step` 源码读回；头只改 xyz 且输出层零初始化。实测（全 CPU，未跑任何仿真回合）：3-update 头训练提交带校验和回执、resume 不重训、25s 预算帽下 `BUDGET_EXHAUSTED` 且零提交（identity freeze 18.6s 已计入预算）；监督器把 P04 两条真实越界从 −0.0835/−0.655 mm 变成 +0.083/+0.500 mm 接受态且不动 gripper。新增 34 项测试（含 19 项合同加宽必拒），受影响套件 81 passed / EXIT 0，提交 `4ea4832d8` 远端 SHA 已核。合同与入口已于 10:04 前冻结并铸票；`Launch_P2.bat` 已发车，头单元完整提交（1000/1000，98.4s/600s），闭环臂因主线在 10:15:11 取得 `.runtime/campaign.lock` 而按设计被拒，未删锁未绕门，恢复入口 `Resume_P2.bat`。详见 plans/LATEST.md 的 PARTIAL RUN 条。注册的混杂也写明：头在专家状态上离线监督（空结果无法区分「不可学」与「分布覆盖不足」），xy 目标沿用 helper 算式（正结果只说明能力进权重，非新策略；Residual RL 属既有技术）。

> **最新结果（2026-10-11）：P04执行完成，注册判定 STUDENT_PRODUCED。** [结果、失败解释与下一笔预算](../../reports/cubeplace_provenance_20261010/RESULT_REPORT.md)。身份 `20261011_075536_provenance_53868873`：2/2单元、20新回合全部完整、143.188s/720s、不训练、`automatic_additional_budget=false`；上一轮的 `Trace schema mismatch` 未复现（第一格第1回合即完整提交），失败尝试归档在 `.runtime/abandoned/p04_schema_defect_20261010_2312/`。两个被拒步（918003 第160步、918004 第72步）的 raw、post-clip pre-feedback、候选三者**完全相同**且 `raw_exceeds_unit_box=false`，只有 z 越界（−0.0835 mm / −0.655 mm，xy 尚余 52–77 mm）：**修正器当步没碰过那条命令，越界是学生自己的下降指令**。机制：只有保留学生 z 的 xy_only 会死（align/height_only 把 z 归零 → 零越界；baseline 6/10 直接超时，根本没走到下降，其 accepted 最小余量 2.81–3.99 mm，而 xy_only 918003 一路贴到 16.5 µm）。逐字节独立复算 `scripts/verify_placement_provenance_run.py` → PASS：20/20 trace SHA、裁剪计数 20/20 与回执一致（共849步）、被拒前目标由 accepted 前缀重建误差 2.2e-16 m、边界从 `CubeEnv.step` 源码读回，另有 8 项篡改即红对照。诚实边界：成功数与 P03 齐（4/4、8/8），但**跨身份不逐步相同**（初态真值逐位同、首动作差 1e-6、cam_side 第0帧哈希 2/10 与 6/10 相同）⇒ 本机渲染与前向不可位复现，故只声明结局类不变，不声明仪表严格中性；判定只针对被拒那一条命令，不是整条轨迹归因。下一格候选：`xy_only + z 地面钳`（需新身份，因 action_transform 写明 no workspace projection）、计划书 P2 可学习收尾监督（新训练，未实现）、新鲜初态确认集。**均未发车。**

> **历史（发车前）— P04 准备记录。** [取证结论、仪表集成与操作入口](../../reports/cubeplace_provenance_20261010/PREPARATION_REPORT.md)。依据 `handoff/RESEARCH_EXECUTOR_PLAN_20261010.md`：P0 只读审计确认 918003/918004 的被拒候选与越界时刻在旧 trace 里**不可知**（同臂成功回合的剪裁计数同样高达 30–58，故不具区分力）；P04 用 opt-in 采集只补这一项可观测量，20 新回合/720s、不训练、不改终止语义与 18mm 判据，判决表事前注册。Preview/Launch/Pause/Resume/Monitor/Status_P04 为独立入口。

> **上一项结果（2026-10-10）：P03单因子消融完成，归因判定 XY_DOMINANT。** [结果、失败解释与下一笔预算](../../reports/cubeplace_ablation_20261010/RESULT_REPORT.md)：4/4单元、40新回合、0技术缺失、494.999s/1200s；仅平面纠偏在B_886102上拿到 **8/10**（xy_only−hold +20.0pp [0,40]），仅保持高度 **4/10**（height_only−hold 0.0pp，且像hold一样用满12步额度）。align的+15pp中可分离成分就是平面纠偏；不是单调改善（918003反而由成功变政策失败），仍只属第二优化种子（886101干预数0）。残余断点已从超容差转向动作越界提前终止。辅助成绩不冒称学生学会，未做独立确认，不自动追加预算。

> **上一轮结果（2026-10-10）：P02已正常完成，注册开发信号为真，本版本不自动追加预算。** [结果、失败解释与下一笔预算](../../reports/cubeplace_placement_20261010/RESULT_REPORT.md)：13/13单元、130/130回合、22分03秒/60分钟上限，专家10/10；B align−baseline +15.0pp [−10,35]、align−hold +15.0pp、hold−baseline 0.0pp。增益全部来自第二优化种子（886101接触/抬升全0、修正器从未触发），align同时改xy与保持高度故不可分离；逐trace显示残余断点已转向原策略收尾撤离。下一笔是最小单因子消融，需新计划与新的明确发车指令。辅助成绩不是学生学会，旧CP4/H01/CP5记录与身份保留。

> 以下为P02发车前的准备记录（历史）。[机制依据、冻结对照及操作](../../reports/cubeplace_placement_20261010/PREPARATION_REPORT.md)。H4保留抓取，比较原策略/仅延迟释放/延迟＋有限对准；四原模型、10新配对初态、最多130回合/60活动分钟，不训练。Preview/Launch/Pause/Resume/Monitor/Status_P02为独立入口；代码验收与主线GPU锁准入分开，辅助成绩不冒称学生学会。

> **当前结果（2026-10-10）：H01已正常完成并停止追加预算。** [结果与下一项诊断](../../reports/cubeplace_horizon_20261009/RESULT_REPORT.md)：180/180回合、约23分37秒，专家20/20；H1四模型全0/20，H4第二种子A 3/20、B 6/20，B主差−15pp。下一项为已有轨迹/训练验证示范的放置对准与释放监督离线诊断；旧CP4未进入。下方准备记录保留为历史。

> **下一项任务：H01 执行反馈诊断，等待新发车指令。** [选择依据、冻结设计及操作](../../reports/cubeplace_horizon_20261009/PREPARATION_REPORT.md)。原四个模型比较 H1/H4，不训练；最多180回合/90活动分钟，预计15–30分钟（H1实际速度待测）。[Preview_H01.bat](Preview_H01.bat)查看九阶段准备界面；人工控制用 Launch/Pause/Resume_H01，观察用 Monitor/Status_H01。旧CP4保持未进入。

> **当前支线状态（2026-10-09）：CP5收口完成，本版本追加预算关闭。** [当前证据与验收](../../reports/cubeplace_support_20261009/RESULT_REPORT.md)。四模型10000步、80学生/20专家评估已完成，控制记忆等权差+7.5pp，注册筛查未过；CP4未进入。S2/RC1历史记录、原checkpoint与运行身份保留，未追加训练或回合。下方旧阶段说明仅作历史入口。

PushT 主项目内的独立 SO100/MuJoCo 操作实验模块。当前交付：**CubeLift / CubePlace → 仿真专家 → 数据审计与切分 → ACT 训练/恢复 → 视觉闭环与空间评估 → 原始证据报告**。正式（`purpose=research`）采集/训练/评估自 2026-09-24 起已按用户逐次授权发车多轮（C3–C7、R1–R3、M1 系列、H8）；StackTwo 和 Diffusion 扩展尚未实现。

**当前状态与执行入口（2026-09-27）**：[plans/LATEST.md](plans/LATEST.md)。CubePlace 已完成的最新裁定是 [H8 判定对账 adj_001](reports/h8_adjudication_20260926/adj_001/DELIVERY.md)：六候选仅交付 2 个模型、未达预注册的 3 交付主门（`preregistered_target_not_met`），两交付模型 dx 离线门首次同过（validation 0.306/0.888）但**闭环任务成功仍 0/8**，主要失效是跨模型一致的 `released_off_target`（4/8，释放点距目标 23.4–35.4mm vs 容差 18mm）。**离线 dx 指标与闭环任务成功已解耦；代码链路已运行、指标过门，都不代表学生学会搬运或方法有效。** 本模块属 L1 长期研发，不改写 S1 已完成论文。

以下为按日期归档的历史交付记录（其"最新"表述与结论以上一段和 `plans/LATEST.md` 为准）：

最新：[训练与评估开发验收](reports/training_development_20260922/DELIVERY.md)。300 次实际 ACT 更新已完成，验证 L1 从 0.879 降到 0.469；四个新 reset 的闭环成功率仍为 0/4。**代码链路已运行，不代表学生学会或泛化方法有效。** 本模块属于 L1 长期研发，不改写 S1 已完成论文。

采样支线的预算修复与历史计时对账见[交付记录](reports/training_budget_audit_20260924/timing_001/DELIVERY.md)。随后[工程微预演](reports/training_budget_audit_20260924/timing_001/MICROPROFILE_ANALYSIS.md)已完成两臂各 20 更新；新的[两臂 500 步离线对照](reports/sampling_execution_20260923/experiment_sampling_20260924_003/DELIVERY.md)也已完成，motion-balanced 的水平综合增益门通过而完整拟合门失败，开发闭环跳过。旧微预演 BAT 和实验 run 身份均不重复使用。[C3 全 train/validation 离线判别](reports/c3_offline_20260924/diagnostic_001/DELIVERY.md)已完成；[C3 home 开发试点](reports/c3_home_pilot_20260924/experiment_001/HOME_PILOT_PLAN.md)已于 2026-09-24 19:44 由用户手动入口 [Start_C3_Home_Pilot.bat](Start_C3_Home_Pilot.bat)跑完六阶段，结果见[阶段报告](reports/c3_home_pilot_20260924/experiment_001/HOME_STAGE_REPORT.json)：dx 覆盖门 PASS，但两个预注册开发信号均为 false（预测幅度仅约目标 0.2%，home 0/4），属单 seed 负结果。其后 R1 合同对照**干预空转**（通道被 ACT 静默忽略，模型与试点逐参数相同，见[R1 运行记录](reports/r1_contract_20260924/experiment_001/DELIVERY.md)）；修正后的 R2 已跑完，[结果](reports/r2_contract_20260925/experiment_001/DELIVERY.md)：显式目标位置确实进入模型（digest 不同、L1 0.583→0.517）但两个预注册信号仍为 false（dx 幅度比 0.0025/门 0.25、home 0/4），H2 被否定；三个假设（标签稀疏/chunk 平均/输入合同）现已全部有负结果，解释收敛到物体侧。

**C4 剂量阶梯执行史（2026-09-25）**：首次发车（`_001`）在 dose-4 完整训练后被 runner 的 `compare()` 参数缺陷崩掉，复盘另发现"训练前基线"误建于训练后 checkpoint；修复后 `_002` 于 01:00 被外部会话中断（非实验缺陷，现场归档）；**`_003` 已按修复协议完整跑完三臂，预注册阶梯判定"剂量不是约束"**（三臂 home 全 0/4，dx 幅度比 0.0054/0.0027/0.0025，示范 3× 不升反降）。**R3 物体侧参照**（`goal_object_position_v1`，状态 6→10 维）已实现并跑完（`_001` 因评估侧通道宽度缺陷退役、修复后 `_002` 完整跑完）：**dx_signal=false、home_signal=false**（第 4 个阴性假设），但训练后策略首次出现双爪接触+抬升里程碑（2/4，baseline 全 0，全支线首次训练产生的抓取行为，记录性观察非门）。**C6 容量臂（dim_model 256，预注册见 [C6_ARM_PREREGISTRATION.md](reports/c6_recipe_20260925/experiment_001/C6_ARM_PREREGISTRATION.md)）dx/home 门均 false**，但指标改善最强（dx 幅度比 0.0182、dy 0.8222 基本恢复、符号准确率 0.90、0 次越界）且里程碑全 0——指标与行为改善分离。C5 空间矩阵与 C7 确认按预注册规则正确保持关闭（home 仍无稳定成功）。完整记录见 [WATCH_NOTE.md](reports/c4_dose_20260925/experiment_003/WATCH_NOTE.md)、[C4 修复与重跑打包交付](reports/c4_dose_20260925/experiment_003/DELIVERY.md)与 [R3_OBJECT_REFERENCE_PLAN.md](plans/20260924_command_target_contract/R3_OBJECT_REFERENCE_PLAN.md)。C5 可行性预检、C6 剂量/配方单因素分离、C7 确认统计等开发件已就绪并有测试，状态见[C5–C7 开发状态](plans/20260925_c5_c7_development/C5_C7_DEVELOPMENT.md)。


[CubePlace 独立研究路线](plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md)现与 PushT 并列属于 L1。当前完整的是工程链路，学生闭环能力、采样收益与跨任务泛化仍按各自证据门推进。

操作入口：[Open_Monitor.bat](Open_Monitor.bat) 只读实时监控；[Manual_Launch.bat](Manual_Launch.bat) 手动发车/自动衔接/暂停恢复；[Estimate_Times.bat](Estimate_Times.bat) 阶段估时。打开窗口不发车。详见 [操作手册](docs/OPERATOR_GUIDE.md)和[操作台交付证据](reports/operator_delivery_20260922/DELIVERY.md)。

所有实现、虚拟环境、资源、缓存和结果均在本目录。没有 import `spatial`，没有修改根项目运行入口。原研究继续使用其原有协议；本模块不会自动启动训练、下载模型或控制实机。

## 已验证能力

- 六关节 SO100，使用原模型关节执行器，末端位置/指向 IK；移除原模型的 mocap weld。方块没有焊接、吸附、外力或逐步位姿写入。
- 四维归一化动作 `[dx,dy,dz,gripper]`；正夹爪值闭合，负值张开；平移每轴上限 8 mm/控制步，控制 10 Hz。
- CubeLift 要求双侧接触、离桌至少 30 mm 并稳定保持；CubePlace 还要求目标内、松爪、桌面支撑、末端撤离至少 45 mm、稳定 0.5 s。开发放置平面容差为 18 mm。
- 双 RGB 相机 + 六关节状态；物体、目标、接触真值只提供给专家及审计。无渲染模式明确只记录本体状态，不能冒充视觉训练数据。
- 完整 T 动作/T+1 状态记录、来源标记、代码/资产/包版本身份、源码归档、原始成功复核。
- 单 episode 第 30 步暂停及同路径恢复；已完成 episode 不重新加载环境，不重写轨迹。预算累计、独立 STOP 和单写者锁。

环境阶段证据见 [首批开发验收](reports/development_20260922/DELIVERY.md)。十个窄范围开发 reset 的成功不是广泛专家资格，也不是学生学会或泛化改善。

## 本机使用

从主项目根目录执行，入口不会改变调用方的工作目录：

```powershell
.\extensions\manipulation_lab\scripts\run.ps1 status
.\extensions\manipulation_lab\scripts\run.ps1 test
.\extensions\manipulation_lab\scripts\run.ps1 preflight --render
```

小规模开发预演（新 run 路径，最多 20 个 seed、最多 600 活跃秒；不是正式采集命令）：

```powershell
.\extensions\manipulation_lab\scripts\run.ps1 rehearse --task cube_place --run .runtime/rehearsals/my_probe --count 2 --seed 720000 --max-seconds 120
```

仅在可确认 GPU/渲染空闲时增加 `--render`。无渲染预演是单进程、低优先级 CPU 动力学检查。发现主项目 STOP/活动 campaign 锁时在控制步边界暂停；本模块从不清除它们。渲染预检检查 Python 身份与 GPU，不能识别身份时拒绝，不能用一次 0% 利用率覆盖未知状态。

```powershell
.\extensions\manipulation_lab\scripts\run.ps1 pause --run .runtime/rehearsals/my_probe
.\extensions\manipulation_lab\scripts\run.ps1 resume --run .runtime/rehearsals/my_probe
.\extensions\manipulation_lab\scripts\run.ps1 report --run .runtime/rehearsals/my_probe
```

`resume`只清除明确目标 run 的 STOP，核验原始代码/资产/依赖、seed 和预算；修改代码后请新建开发运行，不能改旧 manifest/hash。运行间代码身份包括模块入口，已完成运行的离线 report 仍可重建原始计数。正常未成功为 timeout，技术失败单独记录；两者均保留。

导出已记录 RGB 的 GIF 与接触表，不使用 GPU：

```powershell
.\extensions\manipulation_lab\scripts\run.ps1 preview --run .runtime/rehearsals/rgb_place_final --out reports/my_preview
```

本轮视觉示例：[实际仿真 GIF](reports/development_20260922/preview/episode.gif)。它由脚本专家驱动，不是已训练学生。

## 环境与来源

本机 `.venv` 已建立，独立 site-packages；基于项目指定的只读 Python 3.10 解释器，标准库来自该基础解释器，不修改它。完整基础依赖版本在 `requirements.lock`。训练使用本目录 `.venv-train`，以 `--system-site-packages --without-pip` 只读引用同一指定环境中的 PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、LeRobot 0.4.4；**训练依赖有只读共享，不是完全复制的一套安装**。每个训练 run 冻结版本与 ACT 实现源文件哈希。没有向基础环境安装或修改包。

原始 SO100 XML、18 个 mesh、README 和许可原样保存在 `assets/so100`，来源、大小与 SHA256 在 `PROVENANCE.json`；许可为 Apache-2.0。新场景在 `env.py` 内构造，增加目标、立方体、灯光、相机、抓取 site 和关节阻尼，移除 mocap/equality；原资产不覆写。

默认物体初始位置为 `(0.24,0)` m 周围 ±8 mm，目标为 `(0.24,0.065)` m 周围 ±8 mm；24 mm 方块、20 g、固定初始朝向。上方视角在抓取阶段会被机械臂遮挡，侧视角可看到抓取/释放；两个视角应同时保留。工作空间、相机和阈值仅完成这套开发场景的验证。

## 数据、训练与闭环评估

以下命令从主项目根目录执行。已有输出拒绝覆盖，示例的新运行名需要自行明确；执行模板不会自动获得正式发车授权。

```powershell
.\extensions\manipulation_lab\scripts\run.ps1 prepare-data --runs .runtime/rehearsals/learning_rgb16 --out datasets/new_bundle
.\extensions\manipulation_lab\scripts\run.ps1 audit-data --dataset datasets/learning_dev16_v1
.\extensions\manipulation_lab\scripts\run.ps1 train --run .runtime/training/new_dev --dataset datasets/learning_dev16_v1 --config configs/act_development.json
.\extensions\manipulation_lab\scripts\run.ps1 train-resume --run .runtime/training/new_dev
.\extensions\manipulation_lab\scripts\run.ps1 evaluate --run .runtime/evaluation/new_eval --checkpoint .runtime/training/act_dev300/checkpoints/step_000300 --seeds 740010 740011
.\extensions\manipulation_lab\scripts\run.ps1 evaluation-report --run .runtime/evaluation/act_trained_dev4
.\extensions\manipulation_lab\scripts\run.ps1 test-learning
```

数据按源轨迹/reset 分组，拒绝重复来源；训练/验证/测试完全按 episode 分开。统计量只从训练 episode 的有动作帧计算，审计重新计算统计量并把缓存特征逐项对照原始轨迹。保留测试分区不用于训练、验证或 checkpoint 选择。数据准备只接受完整、带 RGB、原始轨迹通过审计的专家运行；未成功尝试保留在来源记录，未当成成功 BC 标签。

ACT 使用官方 LeRobot 实现，四维动作头、六维本体状态、两路 RGB、ResNet18。当前开发配方使用随机视觉骨干和随机策略初始化，Transformer 缩小为 128 维/两层编码器，未加载旧 PushT checkpoint 或下载权重；不能与原 PushT 配方作架构因果比较。

训练 checkpoint 包含模型、优化器、采样器、Python/NumPy/Torch/CUDA RNG、任务规格和归一化参数。默认固定最终更新数，不按测试或 rollout 成功率挑选 checkpoint。正常暂停通过本 run 的 STOP，恢复绑定同一代码、数据、运行时及预算。完整 checkpoint 重入不再加载模型；已耗尽预算不重置。

`evaluate --spatial` 实现 home 和 ±10 mm 的 joint x/y 平移，共五条件；物体与目标同移、机器人和相机固定。当前只完成真实 reset 几何合同测试，未在 home 学习失败后扩跑空间大矩阵。目标单独位移、多半径及大范围可达性不在首版评估中。

学生评估只有 RGB/本体状态输入，没有专家或真值动作回退。输出反归一化后按预定 [-1,1] 范围裁剪，记录裁剪次数；离开控制工作空间作为策略失败，不能隐藏成技术缺失。评估支持 episode 边界暂停/恢复；预算在 episode 内耗尽时保留 partial 轨迹并报告缺失，不把它算成失败。它与专家预演的步级恢复能力不同。

`compare --before <run> --after <run> --out <json>` 校验同训练身份、任务、种子和动作处理后输出配对 gain/loss、百分点差与完整计数。研究结论还需要足够的独立队列/优化种子与预注册统计分析；本开发命令不认证泛化。

## 正式入口与当前边界

正式采集入口已实现：`collect --config <module-relative-json> --execute`。配置严格包含 `run`（位于 `runs/expert/`）、`task`、完整 `seeds` 列表和 `max_seconds`。它固定尝试次数，记录失败，不“采到成功为止”。恢复用明确 run 的 `resume`。

正式训练使用 `purpose=research`、`runs/training/` 和 `--execute`；配置示例为 `configs/act_research_template.json`，它是待审查预算模板，并未执行。正式评估使用 `--purpose research --execute`、`runs/evaluation/`，并拒绝开发 checkpoint。开发数据也会被正式训练入口拒绝。`--execute` 只是防误触参数，不能代替用户正式采集/训练/发车指令。

本次实际执行的只有小规模开发示范、训练、测试和评估。后续若要证明学生学会，需要另行冻结合适的数据/训练预算并进行正式学习校准；不能因本次 0/4 擅自延长同一 run 或换最好种子。StackTwo、Diffusion、多队列方法确认及与主线合并仍保留为后续扩展，不影响已有两任务链路的使用。

正常 STOP 的专家步级恢复和训练恢复已验证；操作台还完成了本次开发 worker 的真实强制终止与恢复对照。`R` 先核实 coordinator 与实际 worker 均已退出，只归档属于该 run 的死锁和未提交临时产物，再从最高完整 checkpoint 续跑；活进程、输入漂移、已提交 checkpoint 损坏和预算耗尽仍拒绝。保证对象是已提交存档，未保存更新需要重算；物理断电和 CUDA 逐位等价仍未认证。
