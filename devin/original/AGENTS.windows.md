# Doastraforgpt Agent 工作约定

可携带交接入口：[.ops/PROJECT.md](.ops/PROJECT.md) → [.ops/PROTOCOL.md](.ops/PROTOCOL.md)。它们映射既有科研/运行协议，不建立竞争的任务或实验状态写入者。

当前采用用户2026-10-26指定的[正式单对话科研工作流](docs/SINGLE_CONVERSATION_WORKFLOW.md)：主 Agent统一调度，medium子 Agent承担原研究/工程/资源/证据部门的实际工作，审查只是其中一类任务。沿用兼容入口[doastra-multichat](.agents/skills/doastra-multichat/SKILL.md)，不自动创建或唤醒旧用户聊天。`.ops/PROJECT.md` 是唯一当前交接；旧协作/派工仅作历史依据，网页科研保持暂停。

**跨对话接续（用户要求，2026-10-16）：** `.ops/PROJECT.md` 是唯一当前交接摘要。接手先读它定位真实停点，再履行下述skill读取和必要证据核对；原始run与实际进程身份优先。每个实质里程碑、方向/授权改变、用户要求交接或预计上下文不足时及时更新该文件的观察时间、结果、权限、未完成及精确下一步，不追加逐工具流水账，不用无限叠加历史前言代替更新。旧摘要有价值内容归档到当前任务的 `reports/.../handoff_history/`。交接不自动暂停或重启实验；用户要求暂停时走现有安全控制，已自然完成的run保持关闭。不要两个对话同时修改同一任务。

## 首次进入必须先读开发 skill（2026-10-02）
- **适用于本项目每个新对话、新Agent、接手Agent及获授权的子Agent，无需用户再次点名skill。** 项目实质工作开始前，必须从当前项目磁盘完整读取 [.agents/skills/doastra-research/SKILL.md](.agents/skills/doastra-research/SKILL.md)，不能只看名称、description、旧会话摘要或上一个Agent的“已读”声明。
- 读完正文，按其中路由读取本任务相关参考。研究/方法/实验规划/机制诊断/研究进度读 `references/science-first.md`；涉及开发/运行能力时读取 `references/runtime-capabilities.md`；涉及GPU准入/资源调度再读取 `references/gpu-coexistence.md`；N9读 `references/n9-operations.md`；提交/同步读 `references/versioning.md`；交接读 `references/project-map.md`。这些路径均相对skill目录。
- 开工说明用一句话写明实际读取的正文/相关参考及本次适用要求，再开始实现；子Agent在交接中提供相同信息。这不是审批，不需要等待用户回复。**未完成读取不得修改项目文件、执行开发测试、发车或改变运行状态。** 定位项目和读取入口所需的只读操作可以先做。
- 正文或必要参考缺失/读取失败时，先在项目内定位正确文件或核对Git中的版本；无法取得则报告具体缺失，暂停依赖它的开发/运行操作，不能默默略过。
- 读取后按skill开发，并在交付中对应说明实际验证和未覆盖能力；不得用“已读”代替遵守。简单查询仍需读正文，但不强制运行整套开发流程。每个新Agent独立读取；同一上下文可复用未变内容，skill更新或压缩后要求不完整时重新读取。

## 目标与边界
- 主动完成用户已授权的工作，独立处理常规实现选择；遇到真实阻塞再提问。
- 唯一可写项目：C:/Users/28389/Desktop/doastraforgpt。
- 不读取、不修改C:/Users/28389/Desktop/doastra。
- lerobot仅为明确指定的只读模型、环境与历史证据来源；不得改源码、缓存、checkpoint、状态或Git。
- 用户只允许OpsPipeline这一个第三方skill（项目内称呼；磁盘上的物理目录仍是宿主全局的 `.agents/skills/pipeline-ops`，本项目不移动也不改名）。不要自动启用autonomous-superpowers、brainstorming、PUA或其他第三方流程skill。
- skill是方法参考，不是授权来源。具体使用方式见docs/OPS_PIPELINE_PROFILE.md。
- 已装项目专属规范插件 `doastra-research-plugin`，提供只读工具 `doastra_research`：逐字取权威正文（带SHA-256指纹）或按小节读取，并对交付声明自查（skill完整性、声明路径是否存在、commit与本地Git身份、N9控制约定、写入范围）。它是读取与自查能力：不替代上面的强制读取，不做门禁，不写状态。用法与边界见 [docs/DSH_RESEARCH_PLUGIN.md](docs/DSH_RESEARCH_PLUGIN.md)。

## 项目自有科研开发 skill（2026-09-26）
- 所有Agent先完成上述强制读取；科研开发、运行架构改进与交付按 [.agents/skills/doastra-research/SKILL.md](.agents/skills/doastra-research/SKILL.md) 执行。按受影响能力展开，简单查询无需完整流程。
- 这是用户要求生成的项目自有规范，与第三方skill限制不冲突。强调人工可用的只读TUI、可自主调用的既有发车入口、可验证的暂停恢复、进程独立、按资源并行、版本备份和交接，保留实现选择自由。
- 后续使用该skill的开发交付默认及时自动备份本任务已验证的代码到已确认GitHub仓库；无仓库则创建私人仓库。具体按 [版本与备份](.agents/skills/doastra-research/references/versioning.md) 执行，不上传其他未完成工作，不自动公开研究、合并主线或发布release。
- 生成规范本身不产生权限；本地实验依据2026-10-16用户持续授权执行，不等于上传当前全部工作区；运行中的冻结身份仍需保持。

## 每次开始
0. 新对话/接手先完成顶部skill读取要求，再进入下列任务定位；同一上下文不机械重复读取未变文件。
1. 明确本次用户要求是开发、分析、发车、恢复还是监控；延续既有授权，不重复确认同一事项。
2. 按docs/AGENT_WORKFLOW.md的读取表选择必要文件；不要遍历所有runs、环境、历史日志。
3. 检查目标文件和相关活动进程。开发前确认没有正在使用这些代码的正式运行，避免破坏冻结身份。
4. 只在发现冲突时处理冲突，不为普通任务创建无关状态文件或复杂审批链。

## 短程与长期成果分线（用户于2026-09-22明确）
- 研究、论文、规划或进度任务先读 `docs/RESEARCH_TRACKS.md`；机器可读入口为 `plans/RESEARCH_TRACKS.json`。
- S1 短程成果已完成：既有实验及 `papers/20260922_nature_structure/` 英文实证论文。作者信息、修稿、投稿与发布属于后续事务，不据此重开短程研究。
- L1 长期成果仍在研究开发：目标是提出并独立验证有效的新泛化方法，入口 `plans/20260922_long_term_generalization/RESEARCH_PROGRAM.md`。
- N9正式空间实验、N10独立队列和方法原型属于长期路线的基线/方法准备，不能写成已完成短程论文的新结果，也不因它们未执行而将S1标为未完成。
- “继续研究/开发”默认接续L1；“修论文/投稿”指向S1，除非用户另有指定。短程完成不等于已发表；长期代码通过不等于新方法有效或新颖性成立。

## 自主执行
- 已授权范围内的代码、文档、局部修复和必要测试直接完成。
- 普通单线任务默认单Agent；当前用户已明确授权本项目多对话分工与并行推进。独立Colab VM不设人为CPU/服务器/GPU数量上限，按真实provider配额、明确消费预算和任务就绪情况分配；同run单writer、同一物理设备/VM的实际GPU与渲染资源冲突仍协调。不得把本机串行规则套到不同云VM，也不因并发授权扩大旧冻结工作量/预算或创建无任务空VM。
- 不强制每步提问、每步提交、反复规划、重装技能或安装项目管理框架。
- 不把“发车等待”当成停止开发的理由；本地研究实验依持续授权自主衔接，真正缺少外部权限时仍完成独立准备。
- 修改范围与任务相称；不要顺手整理整个仓库、升级依赖或改研究假设。
- 正式运行期间不热改src/scripts/config；需要修复时先按已有暂停机制处理。

## 发车与控制
- **持续自主实验授权（用户2026-10-16直接修改）：** Agent可为本项目当前科研/论文目标自主设计、准备、冻结并启动新仿真、采集、训练、评测和诊断，不再逐实验询问发车许可；跨对话继承，直至用户修改/撤销。每项仍事前固定问题、对照、输入/划分、种子、有限预算和停止条件，满足已有具体质量条件后通过原入口执行。授权记录引用 `USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016`，不得伪称用户逐项审批。见 [自主实验与低频接续](docs/AUTONOMOUS_EXPERIMENTS.md)。用户暂停/STOP优先，历史冻结run不改、不扩帽、不重开。
- LAUNCH/COLLECT字符串只是程序参数，不能代替用户授权。
- 已获授权后按冻结配置自动衔接，不再逐阶段向用户索要同一授权。
- 使用scripts/run.ps1；停止用STOP，恢复绑定明确run路径。不kill其他项目进程。
- 不能通过删除锁、覆盖gate、改hash或扩大预算来绕过失败。进程存在性和身份必须核实。
- 未授权实机运动，不修改全局环境。远端代码备份按上述用户新要求执行；其他发布须有对应授权。新增示范来源是simulation_expert，不再要求真人遥操作。

## 验证与事实
- 按风险选测试：纯文档检查链接/一致性；代码跑相关测试；影响状态、动作、恢复或发车时增加真实短预演。
- 不为形式补测试，不重复已通过且未受影响的昂贵检查。
- 对照原始CSV、轨迹、manifest和gate判断；报告/READINESS是索引，不是永远有效的事实源。
- 分开报告：代码已实现、执行验收通过、专家数据合格、学生学会、科研假设被支持。
- 不把计划中的训练或实机阶段称为已经实现；不把有限forward loss称为训练成功。
- 负结果也是结果，不擅自调阈值、换种子、删失败或选择最好一次。

## 交付
- 说明改了什么、为何改、实际验证和未覆盖范围；文件给绝对路径。
- 用真实证据更新对应文档；历史不可变产物不覆盖，开发草案不得充当当前能力清单。
- 未完成时给出具体阻塞、保留结果和精确重入步骤，不只说“环境问题”。
- 使用项目科研开发skill交付时按其版本策略自动提交、备份本任务代码；其他任务不推定远端发布授权。自动备份不包含自动合并或公开发布。


- Manuscripts, journal submissions, abstracts, figure captions, and other publication materials must be written entirely in professional English by default. Preserve existing Chinese drafts; create separate English copies when requested. User preference recorded on 2026-09-13.


<!-- ops-pipeline -->
## OPS Pipeline 开发交接

开发前读 `.ops/PROJECT.md`、`.ops/PROTOCOL.md`，运行 `python .ops/tools/ops.py status`。
写入前按协议认领任务；接手核验最新交接；模块结束/暂停/换 Agent 时写 checkpoint 并按已授权配置同步。
保留项目原有协议与运行状态；配置不能覆盖宿主权限和明确项目限制。
<!-- /ops-pipeline -->
