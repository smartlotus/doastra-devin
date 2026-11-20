# 执行顺序与交付说明（代码准备完成，实验未运行）

> **2026-10-08 发车前复核更新：** 用户已明确授权“没有的话开始发车”。此前的就绪声明存在实际启动与恢复缺陷，现已修复，相关 CPU 测试 102 项通过，并通过真实教师特征、三分支部署诊断、暂停恢复和六步仿真预演。正式状态、修复清单与未覆盖范围以 [LAUNCH_AUDIT.md](../../reports/fte_launch_audit_20261008/LAUNCH_AUDIT.md) 和该目录的 `RUN_HANDOFF.json` 为准；下方“未授权、未执行”及旧指针/心跳说明是历史记录。

**日期：2026-10-07｜状态：`CODE_READY_NOT_RUN`——所有 GPU 阶段均已准备就绪但未授权、未执行。**

本文件回答三件事：计划书要求的代码现在在哪里、怎么发车、哪些部分已验证/未验证。科学结论必须等运行收据，本文不预支任何结果。

## 1. 计划书 → 代码映射（NEXT_DEVELOPMENT_PLAN_20261007.md §11 逐行）

| 计划书要求 | 实现位置 | 成功判据的落实 |
|---|---|---|
| `probe.py`：修复模式覆盖；统一误差指标 | `research/skill_recovery/probe.py`：`_set_bn_only`（只切 BN、dropout 不动）＋ `_BNModeHooks`（前向 hook 记录每个 BatchNorm2d 的实际模式）＋ 三个分支统一走 `common.action_error_metrics`；测量函数内不再调用 `model.eval()`（F01 根因） | eval 分支必须只观察到 eval 前向、batch 分支必须只观察到 batch 前向，否则直接 RuntimeError 拒绝发布；hook 计数写入 `bn_mode_hooks` 字段 |
| R-BC 同窗口/同权重部署测量（§5.A 第一项具体工作） | 新 `research/skill_recovery/deployment_fit.py`：旧 BC＋R-BC step5000（经 `train.selected_checkpoint`）在**同一组**固定窗口上测三分支 | 每分支从同一权重快照（整个 `state_dict` 的 CPU 拷贝）开始；hook 不符即中止；指标 MAE_coord/L1_action/L2_action＋p50/p95＋分 episode＋分进度段 |
| dataset 路径 vs server 路径同观察对照（比较整个物理动作） | `deployment_fit.consistency_check`：同一窗口分别走 dataset batch 前向与 `RBCServer.chunk`/`OldBCServer.chunk` 服务路径 | 输出 mean/max |Δ| mm（执行 6 lane），逐窗口行记录 |
| `common.py`+`teacher_rollouts.py`：扩展 schema 可读；真实 action_frames；终态不生成伪标签（§6.1/6.2） | `common.load_bundle` 显式 schema 分派（`g05-data-bundle-v1` 与 `rbc-extended-data-bundle-v1`）＋catalog 字段校验；`build_extended_bundle` 以收据 `steps` 为准写 `action_frames=T`、`frames=T+1`，并核对 material 数组形状；未来采集的 `episode_meta.json` 同步写真实 T | 窗口池由 `action_frames` 切目标，末尾复制动作永不进入训练窗口（测试 `TerminalPseudoLabelTest`） |
| `train.py`+`spatial_student.py`：image_mode 真实路由；state 输入键明确；旧模型保持旧语义（§6.4） | `build_config` 经 `StudentNormalization.from_train_statistics` 路由（imagenet 配置现在真的存 ImageNet 常量），训练像素统计另存 `train_pixel_stats_reference`；训练块新增 `state_input: 'states_raw …'`；`build_batch_normalized` 把误导性 `states` 键改名 `states_normalized`（诊断用，模型只读 `states_raw`） | 旧 `config_used.json` 逐字节保留、其 checkpoint 继续按其记录的统计消费；测试 `ImageModeRoutingTest` |
| 新 `teacher_feature_bridge.py`：复用任务编码、缓存条件特征、训练 FTE-6（§4/§5.B） | `TeacherConditioningServer.conditioning()`（与 `TeacherChunkServer.chunk` 的排队逻辑逐行同构，只去掉采样）；每 episode 可恢复的特征缓存＋manifest＋单独计量的提取耗时；两层 256-hidden LN+GELU 头；训练池/全池/4 验证 episode 三组指标＋常数动作头基线＋工作阈值读数 | `FTE_SPLIT.json`（24/4 确定性、跨条件）、`FEATURES_MANIFEST.json`、`RESULT_FTE_PILOT.json`、`RESULT_FTE_FULL.json` |
| `rollout.py`：condition/reset 配对键；记录连续轨迹（F15/F16） | `paired_dev_eval` 泛化为模型组（rbc/old_bc/fte6 任意组合、按 kind 定 chunk 长度），配对键 `(condition, reset_seed)`；`wall_s` 改为真实 episode 墙钟（原网络时间之和保留为 `generation_time_s`）；`materialize_dev_resets` 接触计数改走 geom→body 映射；`trajectory` 新增 `on_replan` 回调 | 测试 `PairedSummaryTest`（乱序/早停/无效行均不错位） |
| `relabel.py`：原位查询、episode/阶段配额、`[1:7]` 对齐（§5.D，F12/F13） | 全量重写：学生在环运行、重规划时刻把**当步真实两帧窗口**交给冻结教师（无状态恢复）；12 episode×8 次、总 96 次、每 phase 每 episode/全局配额在采集时执行；教师 raw `[1:7]` → `[6,2]` 标签；`label_valid`（finite）与 `recovery_effect`（必须另测，此处恒为 null 并附说明）分离 | `RELABEL_RECEIPT.json`（v2）含 per_phase/per_episode/quota_final_state；`TEACHER_CORRECTION_LABELS.npz` 保存 `[N,6,2]` 标签与学生同期预测 |
| 当前周期新报告：更正 BN 排除、13.2/39.7 混用、执行对照口径 | 本目录 `CORRECTIONS_REPORT_20261007.md` | 引用证据编号（S01–S17/F01–F17），不改写历史文件 |

## 2. 运行能力（TUI / 暂停恢复 / 自动衔接）

- **只读 TUI**：`scripts/rbc_monitor.py` 已扩展——新阶段族 `deployment_fit_*`、`fte_bridge_*`、`fte_chain_*` 各有专属展示（诊断分支指标、特征缓存进度、pilot/full 拟合屏、重放/闭环计数、链状态与各阶段收据），relabel v2 收据按查询/有效标签/阶段分布展示。入口 `Monitor_FTE.bat`（与 `Monitor_RBC.bat` 同一脚本）。Q 仅关监控；方向键/功能键整体消费不触发控制；关窗不停任务。
- **暂停与无损恢复**：所有新 GPU 循环沿用项目约定——run 目录内 STOP 文件＝暂停请求（`Stop_FTE.bat` 一次写入全部新阶段目录），当前单元做完、写 `PAUSE_REQUEST.json` 后退出；重入按单元收据/指针续跑（deployment_fit 按 `units/<model>.<split>.<branch>.json`，特征缓存按 episode 文件＋sha256，FTE 头按 `HEAD_POINTER.json`＋原子检查点，训练复用 G05 全量状态检查点）。`assert_not_running` 心跳保护防双开。
- **自动衔接**：新 `research/skill_recovery/fte_chain.py`——一次授权按计划书 §5 顺序派发 A→划分→特征缓存→pilot→**G1 拟合屏**→full→重放→**G2 可执行性**→训练初态闭环→**G3 训练态能力**→20-reset dev 评测；门只读阶段收据并执行计划书既定规则（G1 不过=`STOPPED_E1_UNDERFIT`、重放全败=`STOPPED_MATERIAL_EXECUTABILITY`、训练态 0 成功=`STOPPED_NO_TRAIN_STATE_ABILITY`）；已完成阶段跳过、暂停阶段恢复；每阶段独立 run 目录/预算/STOP。入口 `Launch_FTE_Chain.bat`，各阶段亦可单独 BAT 发车。

## 3. 发车顺序（等待用户指令，本包不启动任何 GPU 工作）

1. `Launch_FTE_A_DeploymentFit.bat`（1 GPU h 上限）——或直接 `Launch_FTE_Chain.bat` 让门自动衔接。
2. A 无明确可恢复缺口 → `Launch_FTE_B1_FeatureCache.bat` → `B2 pilot`（看拟合屏）→ `B3 full`。
3. `Launch_FTE_C1_Replay.bat`（重放失败=材料/环境问题，先查材料）→ `C2 训练初态闭环` → `C3 20-reset dev 评测`。
4. 仅当 C 显示"会做但易偏离"：`Launch_FTE_D_Relabel.bat`。
5. 全程 `Monitor_FTE.bat` 观察；暂停用 `Stop_FTE.bat`。

预算上限（计划书 §10）：A 1 h、B 3 h、C 2 h、条件分支 4 h、预留 2 h，总 12 h，不自动续费。

## 4. 已验证与未验证

**已验证（CPU，pytest 59+41=100 项通过，0 失败 3 跳过）**：schema 分派与伪标签排除、统一指标（含计划书反例 [[1,3],[2,6]]→MAE 3/L1 6）、image_mode 路由、重规划边界、BN hook 与快照隔离（玩具模型）、24/4 确定性划分、配额与阶段分类、按键配对、链规划与三道门、诊断窗口选择的确定性与覆盖度。
**已验证（运行冒烟）**：FTE 划分在真实 28 条收据上 24/4 且跨条件；TUI 快照渲染正常。
**未验证（需要 GPU/授权）**：真实权重上的三分支部署诊断、教师条件特征提取、FTE 头训练与闭环、原位纠偏采集。**本轮未运行任何实验；"准备好发车"不是"实验已完成"。**

## 5. 兼容性边界

- 已完成的历史 run（R-BC 5101/5000、教师采集、四组 dev 评测）逐字节保留；其 `config_used.json`/identity/收据未被改写。
- 修改 `common.py`/`spatial_student.py`/`train.py` 使新构建配置的 source fingerprint/digest 与旧 run 不同——旧 run 保持"完成"状态可读可评，但**不再可续训**（identity drift 保护按设计拒绝）；如需对旧 run 做运行修订，走既有的授权追加修订流程。
- 既有测试中 `test_config_digest_binds_everything_including_stats` 在 HEAD 上即失败（测试用未剥离时间戳的 digest 比较，而 `_strip_volatile` 剥离 `created_utc` 是注册行为）；按其本意改为经 `config_digest_of` 比较，语义断言（改 head_lr 改变 digest、统计来自 40 train ids 等）全部保留。

## 6. 2026-10-08 补充：暂停→恢复闭环、5.C/4.3/E1 三块代码（三笔本地提交）

接手后按计划书逐条核对，发现上一节"已验证"里**没有任何一项覆盖暂停后的恢复**，而实机门禁会把恢复当场打死：

- **真实缺陷（已修）**：`execution.check_authorization` 末条门禁是"run 目录里有 STOP 就 `PermissionError` 拒绝发车"，而 `research/skill_recovery/` 全部阶段只**检查** STOP、从不**消费**它（全仓只有 `n9/l1_*/p1_operations.py` 会 unlink）。所以旧 `Stop_FTE.bat` 结尾"再点一次 Launch BAT 即可恢复"是错的——重跑会立刻报错，用户只能手删 STOP（规范明确禁止）。首个新测试就是端到端复现这条：暂停→拒绝发车→恢复→允许发车。
- **新增 `research/skill_recovery/cycle_control.py`**：状态分 `NOT_STARTED / PAUSE_REQUESTED（已请求，未到安全边界）/ PAUSED（已存档退出）/ RUNNING / BUDGET_EXHAUSTED`；`resume` 拒绝不存在的 run、拒绝从未暂停的 run（防"恢复"冒充发车）、拒绝心跳新鲜的活主人，并把 STOP 与 `PAUSE_REQUEST.json` **归档**到 `pause_history/` 而非删除，同时写 `PAUSE_EVENTS.json` 台账；**budget ledger 一字不改**（真实字段是 `spent_seconds`+`entries`，cap 在 `authorization.json`），所以恢复不会偷偷多买时间。`resume_chain` 会连带清掉链当前压着的那个 stage 的标记，否则链重新发车又立刻暂停。
- **BAT 面（同一生成器出）**：`Stop_FTE.bat` 改为**按 stage 具名作用域**（整周期停是显式选项，不再一次给五个目录盖 STOP）；新增 `Status_FTE.bat` 与 9 个 `Resume_FTE_*.bat`（第一步消费标记、失败就不发车并留在窗口里可读）；新增 `Launch_FTE_C4_Perturb.bat`、`Launch_FTE_C5_BridgeCost.bat`、`Launch_FTE_E1_TruthState.bat`。生成器的 ASCII 门禁当场拦下我写进注释的 `§`。
- **计划书 5.C**：`teacher_feature_bridge.perturb`——4 个训练初态 × {0,2,5,10} mm 固定种子扰动（上限 16 格，逐格可续），按 (格=episode|level) 的 sha256 前缀做种（`default_rng` 不吃字符串、`hash()` 跨进程加盐），并**实测记录注入的 mean/max 偏移**而不只写标签；输出明确"注入噪声≠学生系统性误差，任何比率都不是能力声明"。
- **计划书 4.3**：`teacher_feature_bridge.cost`——按模块名**数**驻留参数（encoder/denoiser/head 分列）+ chunk 延迟 p50/p95/max；若去噪器仍驻留则 `lightweight_claim=not_supported_yet`。顺带纠正了 `FTE6Server` 文档字符串里"这里不加载去噪器"这句从未验证的断言——桥接加载的是整个 teacher policy。
- **计划书 E1**：新模块 `truth_state_diagnostic.py`（collect/fit）——用仿真真值（dxy、yaw、关节）喂同一个六步动作头，回答"这些目标到底可不可学"，用来把损失定位到感知/表征还是目标与优化。特征列由首帧冻结（后续缺列直接报错，不静默移位）；归一化走 `ActionStats` 的 (window×step, 2) 视图（min/max 是**每坐标**的，先 flatten 成 12 列会广播错）。它**故意不进 fte_chain**：E1 是人的决策；且 `metrics_scope` 写死"拟合筛查"，因为 collect 只重放训练 episode，硬造 held-out 划分就是造假。
- **TUI**：桥接面板现在会打扰动逐档成功率与实注入量、驻留参数分解与 p50/p95 延迟和 lightweight 结论、E1 学习头 vs 常数基线、以及最近两条暂停/恢复台账（含恢复时刻的累计预算）。用合成产物对 9 条期望行做了渲染断言。

**本轮验证到什么程度**：`pytest tests/skill_recovery tests/test_bat_launchers.py` = **97 通过 / 3 跳过 / 1 失败**；那 1 个失败是 `else/` 目录里**别人先前留下的非 ASCII** `Pause_RC1_Pilot.bat`（未跟踪目录，本轮未触碰，也不替它还原）。新增测试里 E1 的合成上限用例要求学习头 L2 p95 比常数基线好 3 倍以上——这是能红的断言，不是"跑过就算"。

**仍未验证（必须有授权的发车）**：`perturb` 与 truth-state `collect` 的 `RealBackend` 重放回路、真实权重上的三分支部署诊断、教师条件特征提取、FTE 头训练与闭环、原位纠偏采集。**"代码已备好并等发车"不等于"实验已完成"。**

**远端备份未做**：本分支另有上一轮未推送的提交（`b36beceac` 及更早），`git push` 会把别人的提交一起推上去，因此只做了三笔本地提交（`42487b201`/`345a1eaf6`/`96b4026e6`），推送等用户点头；推后按惯例用 `ls-remote` 核 SHA。

**发车入口（现状）**：整周期自动衔接 = `Launch_FTE_Chain.bat`（A→B1→B2→[G1]→B3→C1→[G2]→C2→[G3]→C3）；逐段手动 = 9 个 `Launch_FTE_*`；暂停 = `Stop_FTE.bat`（选 stage）；恢复 = 对应 `Resume_FTE_*.bat`；观察 = `Monitor_FTE.bat`（只读，Q 只关窗口）；状态一览 = `Status_FTE.bat`。条件分支 `Launch_FTE_D_Relabel.bat`（D）/`C4`（扰动）/`C5`（成本）/`E1`（真值上界）按门停后人工启用。

## 7. 2026-10-08 第二段：BAT 面契约、5.A 分相机统计来源、备份现状

**契约测试揪出我自己写的 bug**：新增 `test_every_launch_bat_has_a_paired_resume_bat_with_the_same_cap`，直接扫盘上真实的 `Launch_FTE_*.bat`，要求同名 `Resume_FTE_*.bat` 存在、第一步消费暂停标记、标记步骤失败就不发车、`--stage` 必须在 `cycle_control.STAGE_RUNS` 里、**`--cap-hours` 集合必须与 Launch 相同**、且派发的 (module, subcommand) 集合与 Launch 完全一致。它当场抓到两处我自己的错：

1. `Resume_FTE_D_Relabel.bat` 我写成 `--cap-hours 1`，而 `Launch_FTE_D_Relabel.bat` 授权 4 小时——恢复会把授权预算**悄悄重铸成四分之一**（规范：加预算要明文授权，改预算同样不能偷偷来）。已改为 4。
2. 我新加的 perturb/cost/E1 三个阶段只有 Launch 没有 Resume，正是本轮要修的那个"能停不能续"的形状；已补 `Resume_FTE_C4_Perturb/_C5_BridgeCost/_E1_TruthState`（E1 两半都续），并给 `Resume_FTE_B1` 补上 `split`，否则在划分写盘前停下的 run 无法从恢复入口继续。

**计划书 §5.A 的分相机统计来源（此前未落实的一条）**：`deployment_fit.py` 现在用 BN forward pre-hook **测**每次前向真正吃到的 batch 维（`BNModeHooks` 记录 `(module, training, input_batch)`），校准回路自己挂一组 hook 观测 `calibration_batches` 步里各 BN 模块的最大输入批；`camera_statistic_source()` 拿它与"窗口数 × 相机数"比较，输出 `mixed_camera_statistics` / `camera_isolated_statistics` / `single_camera_stream` / `mixed_and_isolated_modules_present` / `not_observed`，并逐条列出哪些模块是混合流、哪些是单流，写进该分支 section 的 `bn_statistic_source`。要点是计划书禁止"默认混两相机统计有效"这一**假设**：现在盘上给的是观测结果与解释文字（`mixed` 意味着一套 running 统计同时罩两路相机，因此该分支的读数不能当分相机结论用），没观测到就写 `not_observed`，不拿缺测冒充通过。

**测试**：`tests/skill_recovery tests/test_bat_launchers.py` = **100 通过 / 3 跳过 / 1 失败**。那唯一失败是根目录 `Pause_RC1_Pilot.bat` 含非 ASCII 字节；`ls -la` 实测其 mtime 为 **2026-09-30 21:22**（比本轮早八天），不是本轮产物，按规矩只报告不替它还原。新增的分相机断言不是空转：它把真实 `torch.nn.BatchNorm2d` 喂进 16=8 窗×2 相机的张量并断言测得 `mixed`，再喂 8 断言测得 `camera_isolated`。

**远端备份（已成立，附证据）**：`git rev-list origin/codex/research-skill-plugin-20261003..fte-6-ready-20261008` 实测需上传 **646.9 MiB / 196 个 blob**，最大件是**上一轮提交进 `reports/skill_recovery_20261006/probe_run/**` 的 `optimizer_*.safetensors`**（单个 24 MB，含 `_failed_attempt_checkpoints_142007` 失败尝试的副本）；本轮 6 笔提交自身约 160 KB。前三次传输都中途断链（HTTPS `schannel` 握手直接失败；SSH 22 与 SSH 443 首次均 `send-pack: unexpected disconnect` / `pack-objects died of signal 15`——其中一次还是我给的 180 s 超时把它杀了，不是服务端拒绝）。第 4 次把预算放宽到 590 s 走 **SSH over 443** 成功建分支，之后每笔增量推送都即时完成。
**核对方式**：不看管道退出码，只看 `git ls-remote git@github.com:smartlotus/doastraforgpt.git refs/heads/fte-6-ready-20261008` 与 `git rev-parse` 相等——当前两端都是 `02e1046bca44997f1d654fe9196b2bac354ff6e6`。推送的是**新分支** `fte-6-ready-20261008`，原分支 `codex/research-skill-plugin-20261003` 未被推送、主线未合并、可见性未改。离线兜底仍在：`.runtime/backup_20261008_patches/` 的 `git format-patch` 产物。

**如果要把 646 MB 降下来**：那是历史重写（`filter-repo` 级别）+ 需要明文授权的动作，会影响上一轮的提交身份，因此本轮**没有做**，只把事实与位置写清楚。

## 8. 收尾三处（同一轮内的补漏）

1. **5.C 的"少量图像"此前没落实**：`closed_loop_training_initial_states` 调 rollout 时写死 `record_images=False`，于是轨迹、重规划边界、接触信息三项有、图像一项没有。现在默认记录（cam_top、按步长抽帧、rollout 内置上限），payload 里 `image_artifact` 明写"这是 NPZ 帧包，不是导出的视频"（计划书 §9 专门警告过这个混称），`--no-images` 可关。用桩后端在 CPU 上证成：开→`cam_top_subsampled` 在场，关→不在场，且畸形 chunk 会被拒。桩是诚实的：`terminated` 由 rollout 同一个判定式推出来，所以 `rollout.py:292` 那条"真值谓词与环境不一致就报错"的守卫仍然有效，没有被绕过。
2. **5.A 的分相机统计来源**（见上一节末段）：从 hook 实测 BN 输入批大小，和"窗口数×相机数"比对后给结论，不假设混两相机有效。
3. **6.3 的措辞违规**：`teacher_rollouts` 的模块 docstring 和采集收据都把失败记录写成"transition records for diagnostics/RL"，而那文件实测只有 `final_dxy` 与 `final_yaw_error_deg` 两个末态标量，正是计划书点名不能当 RL 材料的东西。已改为"末态统计，`failed_record_rl_usable=false`，不能训 Q 函数"；**文件名 `FAILED_TRANSITIONS.npz` 保留**（盘上已采集的 run 带着它，改名会把产物和收据拆开），修的是说法不是历史字节。

**当前验证边界（要说清）**：`tests/skill_recovery` + `tests/test_bat_launchers.py` = **102 通过 / 3 跳过 / 1 失败**，唯一失败仍是根目录 `Pause_RC1_Pilot.bat` 的非 ASCII（mtime 2026-09-30 21:22，前八天的东西，不是本轮产物，未替它还原）。**没跑过的**：真实 `RealBackend` 上的 `perturb` 与 truth-state `collect` 重放回环、特征提取、三分支部署诊断实机、FTE 头训练与闭环、原位纠偏采集——这些都要等用户明发车。代码备好 ≠ 实验做完。
