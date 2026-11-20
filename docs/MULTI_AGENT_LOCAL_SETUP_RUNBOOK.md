# doastraforgpt 本地多 Agent 协作配置与验收手册

状态：**待执行的配置手册，不代表系统已经安装或自动闭环已经通过验收**  
编写与复核日期：2026-09-28（Asia/Shanghai）  
适用范围：本仓库的开发任务协作。正式科研发车、数据采集、GPU 训练、实机操作仍按各自授权和运行合同执行。

**用户确认的执行端（2026-09-28）：GLM 主要在 ZCode 桌面 App 中使用；Qwen3.8 Flash 主要在 Qoder 桌面 App 中使用。** 本方案的目标是把这两个现有桌面工作流接进闭环。只调用同名模型的 API、OpenCode、Qwen Code、Qoder CLI/SDK 或 ZCode CLI，不能未经验证就称为“已接入 ZCode/Qoder 桌面 App”。

## 1. 目标和最终验收

用户只提交一个有边界的阶段任务。一个持续运行的本地调度器负责拆任务、调用廉价编码 Agent、收集独立测试结果、交给强模型验收、将明确的返工意见送回原执行者，并在阶段完成或需要决策时报告。用户可随时查看状态，无需复制各客户端之间的消息。

**首个可交付目标是一个 CPU-only 的开发闭环**。以下 1–7 项构成内部闭环验收；第 8 项是你在 ChatGPT 中交办和查看任务的最终入口验收：

1. 一个项目规划会话能从当前仓库和任务合同生成有边界的任务。
2. ZCode 桌面端的 GLM 或 Qoder 桌面端的 Qwen3.8 Flash 执行会话在隔离工作副本中完成修改；能核对桌面任务、所用模型、账号/额度、会话身份与结果，原工作树和现有运行不受影响。
3. 测试程序记录实际命令、退出码、日志、产物路径和源码快照。
4. 独立 Astra 验收会话读取实际 diff 和测试证据，给出接受、具体返工或阻塞结论。
5. 故意制造一次测试失败和一次验收拒绝后，反馈自动回到**同一个执行任务**，无需用户传话。
6. 调度器重启后能定位原任务和会话，不重复发车、不把未完成任务标为通过。
7. 用户能从界面看到当前任务、责任人、已知用量/费用与未知项、证据和唯一待决问题；订阅额度无法按任务计价时如实写“未知”，仍由次数和墙钟上限止损。
8. 在 ChatGPT 中提交一张有范围、预算和停止条件的任务卡，得到任务 ID；之后能在 ChatGPT 查询同一任务的真实状态与证据链接。提交一次即可，过程中无需把执行和验收消息手工转来转去。该能力需要新建受约束的任务接口，当前只读连接不具备。

首轮不要求两个廉价 Agent 并行，也不要求自动实验。先验证 1–7，再交付第 8 项；科研执行接口和第二个并行执行者之后分别验收。

**最终还须分别验证 ZCode 和 Qoder 两条执行路径。** 第一个 CPU 试点可以只选一条；另一条随后用相同的小任务合同完成派发、续接、结果回收和权限验收。两条都未接通时，不能把“多 Agent 架构已按用户现有客户端配置完成”写入报告。

## 2. 本次核实的项目基线

以下是取证快照，**执行当天必须重查**。先通过 `doforastra.workspace_info` 确认连接工作区为 `doastraforgpt`；本轮复核的分支为 `codex/manipulation-sampling-execution`，HEAD 为 `8bf52f48a`，工作树有未提交内容。前轮 `with.workspace_info` 对同一必要操作独立调用 3 次均返回 `Mcp error: -32603: Internal error`；因此没有把 `Codex with ChatGPT · traforgpt` 视为可用连接，也不能断言错误原因是账户授权。`doforastra` 连接成功后用于下述文件读取。连接恢复前，不能让执行者依赖 `with` 的读取结论。

| 已核实事实 | 当前依据 | 配置含义 |
|---|---|---|
| S1 论文工作与 L1 方法研发分线；L1 尚在开发 | [RESEARCH_TRACKS.md](RESEARCH_TRACKS.md)、[AGENT_WORKFLOW.md](AGENT_WORKFLOW.md) | 协作系统不得把工程 PASS 写成方法有效 |
| 项目已有运行、暂停/恢复与状态读取入口 | [OPS_PIPELINE_PROFILE.md](OPS_PIPELINE_PROFILE.md)、[`control.py`](../src/spatial/control.py)、[`run.ps1`](../scripts/run.ps1) | 调度器只协调开发；真实实验复用项目入口 |
| V3 授权绑定、总预算和 gate 完成性检查已实现 | [`execution_control.py`](../research/generalization/execution_control.py) | 复用现有约束，但验收仍须看原始文件 |
| V3 已新增精确字节源码归档；隔离提取核对 32/32 项通过，原 digest 保持 | [`SOURCE_SNAPSHOT_VERIFICATION.json`](../reports/l1_visual_shift_v3_source_snapshot_20260928T152001Z/SOURCE_SNAPSHOT_VERIFICATION.json)、[`IDENTITY_PORTABILITY.json`](../reports/l1_visual_shift_v3_readiness_20260928T142507Z/IDENTITY_PORTABILITY.json) | worktree/HEAD 仍不等于冻结运行的真实字节；归档 PASS 不授权 timing prefix |
| D1 r2 有 CPU 回执，真实路径尚未由该回执证明 | [`CPU_TEST_RESULTS.json`](../extensions/manipulation_lab/reports/d1_r2_protocol_closure_20260928/CPU_TEST_RESULTS.json)、[`R2_READINESS.md`](../extensions/manipulation_lab/reports/d1_r2_protocol_closure_20260928/R2_READINESS.md) | 不能把 `77 passed` 写成 GPU 训练验收 |
| D1 r2 已有采用的协议补充文件，当前代码又出现资源所有权相关改动 | [`D1_R2_PROTOCOL_ADDENDUM_20260928.md`](../extensions/manipulation_lab/plans/20260928_d1_deepline/D1_R2_PROTOCOL_ADDENDUM_20260928.md)、`doforastra.git_diff(mode=head)` | 任何任务接管前重读实际 diff 与最新测试，不把旧回执用于新代码 |
| 当前存在 V1 评估、D1 r1 驱动及其训练子进程 | 2026-09-28 本机进程只读检查；运行代码与上述回执交叉核对 | 回执中的“零训练”是旧快照；接管前重新核查 run/进程，不清锁、不热改 |
| 本机命令可见：Codex CLI `0.149.1`、OpenCode `1.18.23`；`zcode`、`qoder`、`qodercli` 未在 PATH/开始菜单进程探针中识别，`ao` 未在 PATH | 本机只读 `Get-Command`、`Get-StartApps`、`Get-Process` 与已核实版本 | 不能把 OpenCode 代替 ZCode，也不能以未发现命令推断桌面 App 不存在；须在用户实际使用的桌面端检查 |

当前 tracked diff 除 `.gitignore`、计划入口和 V3 交接报告外，还涉及 **D1 r2 驱动、资源控制、测试及运行决策记录**；另有未跟踪计划、报告、脚本及大量 run 目录。这是持续变化的工作树快照，执行者必须重新读取相关 Git diff 并按任务精确选择文件，不能把整个工作树交给调度器自动清理、提交或合并。未跟踪文件不在 `git diff(mode=head)` 内。

本次**尚未核实**：ZCode/Qoder 桌面端在本机的版本、登录账号、实际模型、额度、外部派发与同一会话续接能力；AO 或 Paperclip 的实际运行和适配能力；Codex/Astra 账户额度；活动 D1 r1 训练此刻是否已产生有效科学结果；`with` 连接的故障根因。这些都是现场检查项，不由旧计划或两份参考回答补齐。第二份参考回答的项目连接失败，不能作为当前仓库事实来源。

**原回答需要校正的两点：**它读取时的 HEAD `f31754c38` 已过时；它说 `gate_is_complete` 未逐个重算 episode 指纹，这一点与当前 [`execution_control.py`](../research/generalization/execution_control.py) 的函数体一致：函数核查 gate 字段、episode 文件数量和 `elapsed.json`，但自身没有对每个 episode 重算内容哈希。完整原始证据认证仍需调用产生 gate 的底层验证逻辑。

## 3. 推荐架构和权限

| 角色 | 首轮配置 | 可做的事 | 不可越过的边界 |
|---|---|---|---|
| 唯一项目调度器 | AO、Paperclip 或满足合同的最小本地控制器；先按桌面适配能力选型 | 保存任务、会话、反馈、预算与看板；把验收问题送回原执行者 | 不独立决定科研发车或科学阈值 |
| 规划者 | Codex 中实际可选的 Astra，独立会话 | 阅读当前合同和证据，给出有限任务及验收条件 | 不直接改冻结运行源码 |
| GLM 实现者 | **ZCode 桌面 App** 中用户当前账号实际可选的 GLM-5.3 Flash；核实精确模型名 | 在分配给 ZCode 的隔离工作副本实施任务并续接返工 | 不用 OpenCode/API 代替此桌面执行路径 |
| Qwen 实现者 | **Qoder 桌面 App** 中用户当前账号实际可选的 Qwen3.8 Flash | 在分配给 Qoder 的隔离工作副本实施另一任务或串行轮换 | 不用 Qwen Code/其他服务商代替此桌面执行路径 |
| 确定性验证 | 项目既有测试/检查脚本 | 记录命令、退出码、产物、快照 | 不能仅以模型文字“测试通过”代替执行记录 |
| 验收者 | 另一 Codex/Astra 会话 | 独立读任务合同、diff、测试与必要原始证据；接受或返工 | 不用“审查 PASS”授权 GPU、合并或发布 |
| 科研执行控制 | 以后接项目现有 Controller、授权与资源检查 | 仅在用户明确授权的 run、动作、预算内执行 | 不能由编码 Agent 直接运行任意科研 shell |

**先证明 ZCode/Qoder 的桌面任务能被可靠派发和续接，再选总控。** AO 是 Windows 本地调度候选，官方说明支持独立工作树、项目级 orchestrator、Codex/OpenCode/Qwen 等执行器；其中的 **Qwen 适配器不等于 Qoder 桌面 App**，OpenCode 适配器也不等于 ZCode。尚未看到 AO 对这两个桌面产品的原生适配验收证据。见[AO 官方 README](https://github.com/Untrivial-ai/agent-orchestrator)和[实现状态](https://github.com/Untrivial-ai/agent-orchestrator/blob/main/docs/STATUS.md)。不要为了安装 AO 而先改变用户的执行客户端。

第二份参考回答提出的 **Paperclip 是另一候选**，其事件唤醒、任务签收、持久会话和预算有价值。官方内置 `codex_local` 与 `opencode_local`，也有扩展适配器接口；目前不能把 `opencode_local` 记作 ZCode，也不能把同一模型的另一个服务商入口记作 Qoder。[Paperclip 适配器概览](https://github.com/paperclipai/paperclip/blob/master/docs/adapters/overview.md)。

**选型顺序改为：桌面接入探针 → 能承载这两种接入方式的调度器 → CPU 闭环。** AO 有明确的 Windows 桌面发布；Paperclip 安装指南要求 Node.js 24.11+、pnpm 和本地持久数据库，本机 Node `v24.13.0` 已满足版本。[Paperclip 安装指南](https://docs.paperclip.ing/guides/getting-started/installation/)。只有在 ZCode/Qoder 适配路径明确后，才值得投入安装或扩展某个总控；两者不能同时写本项目的任务状态。

通用调度器的任务状态只回答“开发任务由谁处理到哪一步”；科研 run 的 manifest、原始结果、gate 和现有项目控制代码仍是**实验事实来源**。[`LATEST.md`](../plans/LATEST.md)等文档是交接索引，不再复制一套可独立宣布 PASS 的状态机。每次模型验收都绑定任务 ID、实际源码快照、测试与原始证据版本；提交新 diff 后旧验收失效。

ChatGPT 的当前只读连接用于用户咨询和观察，**不是任务执行回调**。持续等待、重试与再次派发由 AO 或本地调度程序承担。Astra 在 Codex/AO 中的实际可用模型、推理档位、账户额度须现场验证；不要假设与当前 ChatGPT 普通对话的 Pro 体验完全等价，也不要默认切到按量付费 API。[OpenAI 模型资料](https://developers.openai.com/api/docs/models/gpt-6-astra)仅说明 API 模型本身，不证明本账户在 AO 里的配置已成功。

规划会话和验收会话都要记录**实际模型 ID、推理设置、认证来源与计费来源**。验收者不可用或额度用尽时，任务停在 `WAITING_FOR_QUOTA`；不能默默降档、切到 API Key、换账户或让实现者自验收。首轮每张任务卡仍由 Astra 独立验收；只有在后续真实任务证明某类机器检查足够稳定后，才可另行修改该策略。

### 两个桌面执行端的接入事实与验收合同

| 产品 | 官方可确认的能力 | 仍需本机证明的关键项 |
|---|---|---|
| ZCode 桌面 | ZCode Agent、目标模式和桌面任务继续执行；官方开源仓库另有 Agent CLI 与 `app-server` 源码；Bot Channel 可从微信/飞书继续桌面任务 | 外部程序能否**直接**给当前桌面工作区/会话提交任务、获取结构化完成事件、续接返工、暂停/取消；CLI 或协议入口是否沿用桌面账号/套餐且让任务在桌面可见。开源 CLI 存在不等于这一项通过。见[ZCode Agent](https://zcode.z.ai/cn/docs/agents)、[目标模式](https://zcode.z.ai/cn/docs/goal)、[官方源码](https://github.com/zai-org/ZCode)。 |
| Qoder 桌面 IDE | Agent Mode 可改代码；官方 deeplink 可打开新 Chat/Quest，但要求确认，Chat 链接只预填文字且不自动发送；Qoder 另有 CLI/Agent SDK、会话控制 | 外部程序能否**直接**控制当前桌面任务并回收完成事件；若用 CLI/SDK，是否同一账号、同一 Qwen3.8 Flash 模型、同一套餐/额度、同一可续接桌面任务。deeplink 不能当无人值守派单接口。见[桌面 Agent Mode](https://docs.qoder.com/user-guide/chat/agent)、[deeplink 规则](https://docs.qoder.com/user-guide/deeplink)、[Agent SDK](https://docs.qoder.com/cli/sdk/overview)。 |

每条路径都要完成一张**桌面原生接入验收票**：桌面 App 版本、工作区绝对路径、任务与会话 ID、显示的模型、登录账号标识、额度来源、外部提交方式、完成事件/日志、原会话返工方式、取消后子进程状态。用一条只读短任务验证身份，再在隔离工作副本做可逆写入任务。任何一项不能现场证实，填 `UNVERIFIED`，不凭宣传页或模型名称推断。

ZCode 目标模式或 Qoder 的桌面自动化可以减少**单个客户端内部**的盯梢，但没有跨客户端的回调证据时，不能声称已实现“GPT 规划 → 桌面执行 → Astra 验收 → 自动返工”。若桌面没有可支持的外部控制接口，先记录技术阻塞和可行的用户决策：保留桌面端、允许一次人工发车；或用户以后明确接受同账号官方 CLI/SDK 作为独立执行环境。不能自行改用 OpenCode、Qwen Code、API Key、屏幕点击脚本或其他模型来冒充已满足本要求。

## 4. 部署目录与执行前的保全检查

**调度器不必安装或存放在 `doastraforgpt` 仓库里。** 它只需要把该仓库注册为项目，并以明确的 Git 提交/工作副本读取代码。为了让科研仓库保持纯净，推荐以下逻辑布局；路径只是执行方案，当前并未创建：

```text
C:\Users\28389\Desktop\doastraforgpt\                  科研源码、合同和原始运行证据
C:\Users\28389\Desktop\doastraforgpt-agent-control\    调度器配置、任务数据库、适配代码和日志
C:\Users\28389\Desktop\doastraforgpt-agent-worktrees\ 每张开发任务的隔离 Git worktree
```

AO/Paperclip 的程序安装目录、账户配置与缓存可能由产品放在用户级目录；安装时记录实际路径，不能假定所有状态都可重定向。执行者应检查调度器能否指定任务数据库和 worktree 根目录。如果产品固定使用别处，应准确列出路径和写入内容，再决定是否调整白名单或改用适配方式。**不要把工作目录改成 `C:\Users\28389\Desktop\doastra`，也不要复制整套 `runs`、数据集或 checkpoint 到 Agent 工作副本。**

当前根 `AGENTS.md` 的有效规则仍是“唯一可写项目：`C:/Users/28389/Desktop/doastraforgpt`”。本手册可以提出上述独立目录，但**不能凭一份方案就把它们变成已允许的写入位置**。采用外置布局时，执行前须由用户明确指定新增的两个精确根目录，并同步修改项目工作约定及执行环境的可写边界；只放开调度器实际需要的路径。当前仍可先做只读核查和本仓库内的文档工作。

代码中的根目录是从文件位置推导的：[`src/spatial/core.py`](../src/spatial/core.py) 使用 `Path(__file__).resolve().parents[2]`，[`scripts/run.ps1`](../scripts/run.ps1) 使用 `$PSScriptRoot` 的父目录。开发 worktree 中这些入口会指向**那个 worktree**，不是当前正式 run 的根。工作副本可用于隔离开发和 CPU 测试；正式科研运行必须绑定已冻结的实际源码字节、配置、run 路径和授权，不能在新 worktree 中直接把旧 run 当成可继续运行的同一身份。

### 保全检查

在仓库根目录运行只读命令，并将输出写入执行记录。不要为做这些检查而停止任何进程。

```powershell
Set-Location 'C:\Users\28389\Desktop\doastraforgpt'
git rev-parse --show-toplevel
git branch --show-current
git rev-parse HEAD
git status --short
git remote -v
Get-Command codex,zcode,qoder,qodercli,ao -ErrorAction SilentlyContinue | Select-Object Name,Source
Get-StartApps | Where-Object { $_.Name -match 'ZCode|Qoder' } | Select-Object Name,AppID
Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -match 'l1_visual_shift|d1_deepline|manipulation_lab' } |
  Select-Object ProcessId,Name,CommandLine
```

要求：根目录精确为本项目；现有 staged/unstaged/untracked 先登记；识别活动运行的 PID、命令、run、锁和 owner。上述进程表只是线索，不能凭进程名杀进程或清锁。明确运行是否仍使用当前源码后，才决定哪些开发任务可以在隔离工作副本进行。**禁止读取或修改 `C:\Users\28389\Desktop\doastra`；LeRobot 仅按项目约定作为明确指定的只读证据源。**

工作副本、临时输出及调度器对本项目的写入只能落在**执行时实际批准的路径白名单**内。外置目录在白名单更新前仍是项目外路径；不得绕过当前“唯一可写项目”约束。系统级软件安装/账户配置同样须记录目标路径并取得与该边界相符的授权，不能把项目开发授权误当作修改全局环境的许可。

**worktree 是防止 Agent 互相覆盖的版本隔离，不是文件系统沙箱。** 检查执行进程实际拥有的文件、网络和命令权限；用试点环境验证对项目外写入、科研发车入口和历史 run 的越界尝试会被阻止。不要以提示词或模型自述代替权限检查。项目只允许 OpsPipeline 这个第三方流程 skill；若候选调度器向项目 Agent 自动注入自己的 skill 或改写项目指令，应先确认可关闭或隔离，不能让外部 skill 覆盖根 `AGENTS.md`。

## 5. 逐步配置与验收

每步以右侧“通过条件”为出口。失败时保留日志和已成功结果，只处理当前失败项；不要反复安装、清理或切换已有运行工作树。

### 第 1 步：核实 Astra 与两个**现用桌面执行端**

1. 先对 `Codex with ChatGPT · traforgpt` 调用 `workspace_info`，确认目标为 `doastraforgpt`。连接偶发失败时同一必要操作最多独立重试 3 次；若明确为账户授权错误，立即停止重试并请用户修复连接。仍不通时保留错误及已经由 `doforastra` 核实的事实，不能借不通的连接声称读到了文件。该只读连接的修复独立于 AO 的运行闭环。
2. 在用户实际使用的 ZCode、Qoder **桌面窗口**读取版本、登录方式、当前工作区、任务列表、精确模型与额度页；只记账号标识和套餐类别，不复制凭据、cookie、令牌。命令不在 PATH 或开始菜单未列出，只表示该探针找不到，不能宣称 App 未安装。
3. 在 ZCode 用 GLM-5.3 Flash、在 Qoder 用 Qwen3.8 Flash 分别执行一次只读短任务，保存各自桌面任务/会话 ID、模型显示、响应与用量。若产品分国际/国内账户，记录实际系统；不得假设两个区域的账户、任务或优惠互通。
4. 在 Codex/AO 的模型列表里确认 Astra 可选并能完成一次只读项目验收。使用现有订阅/认证入口；若只能使用 API Key，先单列费用方案，不直接切换。
5. 按第 3 节的桌面原生接入票，分别检查 ZCode 与 Qoder 的外部创建、续接、状态、结构化结果、取消能力。ZCode 官方 CLI 源码及 Qoder 官方 CLI/SDK 只是**候选技术线索**；必须实测与现有桌面账号、套餐、模型及任务可见性的关系。Qoder deeplink 要求确认，不能用它通过无人值守验收。

**通过条件：**Astra 只读会话以及 ZCode/Qoder 两张桌面接入票都有明确结果。只有实际证明至少一条桌面执行端能被外部可靠调用，才进入调度器安装/适配试点；另一条列为最终交付的必验项。若两条都无法自动接入，先报告真实阻塞，不把模型迁到 OpenCode 或 Qwen Code 来“完成”本步骤。

### 第 2 步：按桌面适配结果选择并注册唯一调度器

1. 用第 1 步的接入票判定：AO 能否连接**实际 ZCode/Qoder 桌面任务**；Paperclip 的扩展适配器或受约束的 `process`/`http` 入口能否做到同样的事；若二者均无对应入口，最小本地控制器能否在官方支持边界内接入。只选真实能派发、回收、续接和取消桌面任务的方案，不按“支持 GLM/Qwen”字样选型。
2. 只安装选中的一个调度器，并记录版本、安装及状态目录。若选 AO，从[官方 Windows 发布入口](https://github.com/Untrivial-ai/agent-orchestrator/releases)获取；若选 Paperclip，按[官方安装要求](https://docs.paperclip.ing/guides/getting-started/installation/)进行 Windows 和持久数据库预检。系统级安装按第 4 节路径边界处理，不在科研仓库里堆安装依赖。
3. 注册**精确项目路径** `C:\Users\28389\Desktop\doastraforgpt`，先只读。检查 Git remote、基线分支、worktree 位置和两个桌面执行端的真实可用性。试点从执行当天明确记录的**已提交 SHA**创建；Git worktree 不会自动带入当前未提交文件，先确认任务不依赖它们。工作副本优先放在第 4 节已获准的独立目录，不复制活动 `runs` 或热改冻结源码。
4. 桌面端或调度器若需要登录、2FA 或授权页面，由用户完成该具体操作；执行者随后继续接口检查，不要求用户搬运任务消息。不要导入或导出用户的会话凭据来绕过认证。

**通过条件：**唯一调度器能读本项目，显示工作树位置，并能在一次只读试点中调用至少一个**实际桌面执行端**且从同一桌面任务收到可核对的结束结果；另一桌面路径的待验证项明确登记。仅识别 Codex/OpenCode/Qwen CLI 不通过。若无候选满足路径或桌面会话合同，保留适配原型和失败证据，按第 7 节处理，不擅自扩大可写范围。

### 第 3 步：建立项目规则与角色

1. 在选中的调度器项目配置中引用根 [`AGENTS.md`](../AGENTS.md)、[`AGENT_WORKFLOW.md`](AGENT_WORKFLOW.md) 与本文件。研究任务按需再读 [`RESEARCH_TRACKS.md`](RESEARCH_TRACKS.md)及对应计划、源码、原始证据；不把全部 `runs` 注入每轮上下文。
2. 配一个只做规划的 Astra 项目会话；配 ZCode 桌面 GLM 与 Qoder 桌面 Qwen 两个执行适配器（首轮只启用已通过探针的一个）；另配独立 Astra 验收会话。若产品不能让规划者和验收者保持独立，验收由独立 Codex 会话完成，以同一任务 ID 回写唯一调度器。
3. 给实现者限定允许文件范围和测试命令；给验收者只读职责；关闭任何自动 GPU/渲染、自动合并、自动发布或无边界 shell 执行设置。配置应以 AO 的实际权限能力验证，提示词不能代替文件系统和操作授权检查。
4. 每个任务记录：任务 ID、目标、允许改动路径、基线提交加实际字节快照、执行会话 ID、测试命令、预算、最多返工次数、验收标准、当前状态。建议初次试点最多 2 次返工；它是新任务参数，不是对既有科研任务的授权。
5. 将状态流写入调度器配置或任务合同：`READY → RUNNING → VERIFYING → REVIEWING → ACCEPTED`；审查失败到 `REWORK`，资源或权限问题到 `BLOCKED/NEEDS_HUMAN/WAITING_FOR_QUOTA`，用户暂停到 `PAUSED`。状态变化必须由任务、测试、审查和进程事实触发，不靠聊天总结。`ACCEPTED` 是本张任务终点；达到阶段目标后停止新派单。

**通过条件：**调度器能给出一个任务的上述字段、状态转移依据和两个独立会话；任务重启后这些字段仍在。科学阈值、预算及授权文件不能由执行者自行改写。

### 第 4 步：做一次 CPU-only 完整闭环

选择**与当前活动实验无共享源码**的轻量开发任务，例如新建一个只读的“任务状态摘要/证据索引”小工具或文档生成器。具体文件先由执行者检查，避免覆盖当前未提交工作。任务合同模板：

> 目标：在指定新路径生成只读状态摘要，并对一份固定测试夹具运行验证。只允许修改列出的新文件及必要测试，不访问 GPU、不改 `src/`、`scripts/`、`configs/`、`runs/`、旧证据或授权标记。实现者完成后提供 diff、命令、退出码和产物；独立验收者按合同接受或给出具体返工意见。预算与最多返工 2 次。仍失败则报告阻塞，不扩大范围。

让调度器把该任务保存为结构化合同。以下字段是试点模板，`base_sha`、路径和预算须在执行当天填入并由后端校验；模板文本本身不授予任何研究执行权限：

```json
{
  "task_id": "pilot-cpu-001",
  "project": "doastraforgpt",
  "executor_product": "zcode_desktop",
  "required_model": "<model-id-confirmed-in-zcode-desktop>",
  "base_sha": "<executed-day-commit-sha>",
  "allowed_paths": ["<new-task-local-path>"],
  "verification_commands": ["<one-reviewed-cpu-check-command>"],
  "max_reworks": 2,
  "max_wall_minutes": 30,
  "max_model_calls": 8,
  "research_execution_allowed": false,
  "on_accept": "stop_and_report"
}
```

Qoder 试点把 `executor_product` 改为 `qoder_desktop` 并填其桌面显示的 Qwen3.8 Flash 模型标识。验收结果至少写入 `task_id`、桌面任务/会话 ID、本次源码快照摘要、实际测试记录 ID、`ACCEPT/REWORK/BLOCKED`、发现项和审查会话 ID。新 diff 出现后旧 `ACCEPT` 不再适用于新快照。只在 `REWORK` 且未超预算时唤醒原桌面实现会话。

实际操作顺序：规划者生成任务合同 → 唯一调度器创建隔离 worker 并派给**已验收的 ZCode 或 Qoder 桌面任务** → 实现者改动 → 独立运行测试 → 验收者读真实 diff/日志/产物 → 验收结论写回**同一桌面任务**。再分别注入一个可恢复的测试失败和一个明确的审查返工，确认系统自动把证据送回原桌面会话。重复投递同一个完成事件还应只产生一次返工或验收；任务 `ACCEPTED` 后不能自行创建下一阶段。不要人为修改科研 gate 来演示失败。

**通过条件：**第 1 节的 1–5 项均有调度任务 ID、ZCode/Qoder 桌面任务 ID、文件路径、退出码、时间戳与验收记录；用户没有复制消息。调度器的“任务完成”标签本身不是通过证据。

### 第 5 步：恢复、隔离和费用演练

1. 在 CPU-only 任务的安全点重启调度器或桌面执行端，重新打开同一任务。核对桌面 session ID、工作副本、最新测试结果与未完成反馈；不得重复创建 worker 或重复运行有副作用的步骤。若桌面 App 退出会中断工作，必须准确报告这一运行限制。
2. 用测试适配器、测试账户或平台支持的合成费用记录模拟预算用尽，再模拟模型认证失效、产物缺失；不要靠真实消耗大量额度制造故障。系统应标记 `BLOCKED/NEEDS_HUMAN/WAITING_FOR_QUOTA`、保留已有证据并只报告待处理问题；不能自动换付费 provider、伪造结果或无限重试。若适配器只记录 token、不记录真实费用，美元预算不得视为已生效。
3. 对同一试点任务分别验证“暂停”和“取消”：暂停后不再派新工作；取消后核实当前执行器及其子进程实际退出，或明确记录未能中断的边界。用有界 CPU 测试进程演练，不能对活动科研 run 做试验。每任务还设置调用次数、墙钟时限和返工次数上限；阶段授权另有到期/完成停止条件。预算月初重置不得自动扩大阶段授权。
4. 记录一次状态查询是否可以直接读取任务事实而不再次调用 Astra。检查用户能随时看到阶段状态、责任人、最后真实活动和待决事项，并统计“每个通过任务的模型调用/已知费用”和“每个阶段的人工传话或干预次数”；订阅费用无法归集时标注未知，不伪造美元数。无工作时不持续调用强模型；若调度器有周期心跳，先关闭或拉长定时唤醒，优先用任务分配/验收完成事件触发，同时测试事件不会漏发或重复执行。

**通过条件：**第 1 节的 1–7 项通过，暂停/取消/重复投递/预算上限均有进程与任务记录，且原工作树的活动 run 与文件身份未被试点改变。失败项逐条修复后重测该项，不扩大到 GPU 任务。

### 第 6 步：接入 ChatGPT 的受约束交办与查询入口

先恢复本项目的只读工作区连接，并保留它作为源码和证据读取入口。另给**唯一被选中的调度器**建立一个窄接口，不把任意 shell 或实验发车能力接到 ChatGPT。最低接口合同：

| 操作 | 输入与后端强制检查 | 输出 |
|---|---|---|
| `submit_dev_task` | 项目 ID、阶段 ID、`zcode_desktop`/`qoder_desktop`、经桌面核实的模型、目标、允许路径、基线 SHA、预算、停止条件、幂等键；验证根目录、客户端身份、当前授权与不重复提交 | 唯一任务 ID，派发后绑定桌面任务 ID |
| `get_task_status` | 任务 ID；只读任务数据库和桌面执行器事实 | 状态、桌面任务/会话 ID、实际模型、当前 owner、预算、最近活动、阻塞原因 |
| `get_task_evidence` | 任务 ID 与证据版本；只读已保存记录 | diff、测试命令/退出码、日志与审查证据路径 |
| `pause_dev_task` / `cancel_dev_task` | 任务 ID、动作范围；后端核实执行器和子进程身份 | 已停止派发或取消的实际结果；未知进程不得误杀 |

写接口必须由服务端验证调用方和任务范围，拒绝项目外路径、未授权研究动作、重复幂等键但内容不同、超预算任务。ChatGPT 发出的任务只进入 `READY`，由调度器接手；ChatGPT 对话结束不影响任务继续运行。查询应直接读事实，不触发 Astra 重新分析整个仓库。用户仍可在 ChatGPT 讨论长期研究，但新的自动规划者只继承**显式写入的任务合同与证据**，不能假设共享整段聊天记忆。

**通过条件：**从 ChatGPT 一次交办得到任务 ID；执行与返工在本地自动完成；同一 ChatGPT 对话可读到真实状态与阶段报告；重复提交、越界路径和无科研授权的实验请求被拒绝。若插件的写能力无法安全接入，明确保留“本地闭环已通过、ChatGPT 交办入口未完成”的状态，不把第 8 项算作通过。

### 第 7 步：项目科研接口，仅在开发闭环稳定后实施

新增能力应是少数有界动作：查询任务状态、读取指定源码快照与验收证据、提交结构化审查、申请**已冻结且已有明确授权**的实验、查询/请求安全暂停指定 run。服务端核查授权、digest、run、预算、进程身份与 GPU 所有权，再调用现有项目入口。编码 Agent 不能仅凭写入一个 JSON 文件获得发车权限。

实施时先以拒绝用例和 CPU 预演验收：无授权、错误 digest、未知进程 owner、预算耗尽、第二个 GPU 请求、受损 gate、运行后源码变化。正式 launch/collect 与用户在 TUI/BAT 的对应明确操作仍是独立授权。GPU 和渲染串行；不自动选择种子、修改阈值、覆盖负结果或推进下一 pool。

**通过条件：**拒绝路径和恢复路径都在真实项目入口上通过对应测试；只有用户授权的准确动作才会执行。未到本阶段不得宣称“全项目科研自主运行”。

## 6. 运行记录和阶段报告格式

执行者在本项目内保存一份简短配置记录，至少含下表，不另建与已有科研状态竞争的写入者：

| 字段 | 应记录内容 |
|---|---|
| 项目身份 | 绝对根目录、分支、基线 SHA、未提交改动清单、执行时刻 |
| 工具身份 | 唯一调度器、ZCode/Qoder 桌面版本、Codex 版本、实际模型 ID、推理档位、认证/计费方式（无密钥） |
| 任务身份 | 调度任务 ID、ZCode/Qoder 桌面任务与会话 ID、worktree、允许路径、预算与返工上限 |
| 机器验证 | 原始命令、退出码、完整日志位置、产物路径和摘要 |
| 模型验收 | 审查会话 ID、读取证据、接受/返工/阻塞、具体原因 |
| 消耗与参与 | 每任务实际调用/用量/已计费成本、无法计价部分、每个通过任务的总消耗、每阶段用户传话和决策次数 |
| 停止与恢复 | 返工轮次、墙钟时限、暂停/取消后的进程事实、阶段授权截止、调度器重启后的会话恢复 |
| 资源状态 | 活动 run、PID/owner、GPU 所有权与下次检查时间 |
| 结论 | 已配置、已通过闭环、未验证事项、需要用户决定的唯一问题 |

报告必须分开写“代码已实现”“CPU 验收通过”“真实运行验收”“科研假设支持”。版本备份按[项目自有 versioning 规范](../.agents/skills/doastra-research/references/versioning.md)处理本任务**经过验证且可安全公开到目标仓库的代码**；精确暂存，不混入活动 run、密钥和其他人的未完成工作。远端推送不等于合并主线或发布结果。

## 7. 桌面接入失败时的诊断与候选调度器

失败先定位在哪一层：**桌面 App 没有可调用入口**、入口存在但不沿用现有账户/任务/模型、调度器不能适配、还是工作区权限/恢复/预算未通过。保存 App 与适配器版本、任务 ID、返回码和错误。不把另一个客户端跑通解释成原客户端已接通。

可以按下列顺序做有界探针：

1. **ZCode：**检查现有桌面版本是否暴露受支持的任务/会话控制接口。官方源码中的 Agent CLI、`app-server` 与桌面 Agent 有实现关系，但不直接证明外部进程可以控制现有桌面会话或继承其 Coding Plan。只在用户现用账号下做只读、短输出探针，核对桌面任务是否出现、能否继续与取消；不要读/改凭据文件或向内部数据库插入任务。[ZCode 官方源码](https://github.com/zai-org/ZCode)。
2. **Qoder：**优先查桌面 IDE 的官方集成入口。deeplink 只预填并要求用户确认，不算自动派发。Qoder CLI/Agent SDK 是官方可编程路径，但属另一个运行入口；只有现场证明其模型、账户/额度和**桌面任务可见/续接**满足第 3 节验收票，才可提出作为同产品适配候选，不能直接替换桌面 App。[Qoder deeplink](https://docs.qoder.com/user-guide/deeplink)、[Agent SDK](https://docs.qoder.com/cli/sdk/overview)。
3. **总控：**若两条桌面入口已证明可调用，先检查 AO 能否用受支持的自定义执行器适配它们；不能则检查 Paperclip 的[外部适配器或 `process`/`http` 入口](https://github.com/paperclipai/paperclip/blob/master/docs/adapters/overview.md)。只有包装真实桌面接口、保持桌面任务 ID 与取消语义的适配才合格。两个总控不同时管理同一任务。Paperclip 的 Codex 适配器可能注入自己的 skill，应符合本项目第三方 skill 边界。[Paperclip Codex 适配器](https://github.com/paperclipai/paperclip-docs/blob/main/docs/reference/adapters/codex.md)。
4. **状态与预算：**用同一 CPU 试点验证指派 → 桌面执行 → Astra 审查 → 同一桌面任务返工；事件不能漏发或重复执行。关闭无任务时的强模型定时唤醒；限制调用、墙钟、返工和阶段有效期。若选 Paperclip，它的月预算可暂停和取消 run，但月初重置后某些预算暂停任务会恢复，必须另有阶段停止条件；用量不能计价时美元上限不算硬闸。[Paperclip 预算行为](https://docs.paperclip.ing/how-to/set-monthly-budget/)。
5. **最后的桌面控制原型：**如果官方入口无法闭环，可另做一个有界的 Windows UI Automation/可访问性接口原型，仍直接操作 ZCode/Qoder 桌面任务。先证明能在窗口重启、焦点变化、弹窗、任务失败后识别同一任务并恢复；能读到实际模型、完成状态与退出证据；不会读取凭据或误点实验发车。坐标点击、OCR 猜状态、自动按掉所有确认框不能作为正式交付。原型无法稳定通过就停止，不把它包装成无人值守系统。

**选择条件：**只有用户现用的 ZCode 与 Qoder 执行路径及其成本、权限、恢复行为都通过，才宣称完整架构达成。若桌面端缺少可支持的外部提交或事件接口，可先利用 ZCode 目标模式和 Qoder 桌面 Agent 减少**各自内部**的人工续跑，同时让调度器只读汇总证据；这仍需人工派发，属于部分交付，必须如实报告。其他客户端、同名模型 API、未经验证的 GUI 脚本或新的付费路线都不是自动接受的替代。若以后希望改为“同账号官方 CLI/SDK 即可，不必显示在桌面原会话”，应作为用户明确修改后的新验收合同。

## 8. 给执行者的任务指令

> 用户现用执行端是 ZCode 桌面 App 中的 GLM 与 Qoder 桌面 App 中的 Qwen3.8 Flash。先在这两个 App 分别核实账号、模型、额度和**外部派发/同一桌面会话续接/结果回收**；不要用 OpenCode、Qwen Code、同名模型 API 或单独 CLI 任务冒充接入完成。只有桌面接口可用才选一个调度器（AO、Paperclip 或受约束的最小控制器），按第 4–5 节做 CPU-only 任务、失败返工、暂停/取消、预算和重启恢复演练。首轮可单执行者，最终两条桌面路径均须验收。之后交付 ChatGPT 受约束交办/查询入口；科研接口另行验收。保留工作树和活动进程；未经明确授权，不发车、不采集、不运行 GPU/渲染、不合并或发布。做不到的部分报告确切技术阻塞与证据，不宣称已配置完成。

## 参考来源

- 本项目：[工作流程](AGENT_WORKFLOW.md)、[研究分线](RESEARCH_TRACKS.md)、[OpsPipeline 适配](OPS_PIPELINE_PROFILE.md)、[最新计划入口](../plans/LATEST.md)。
- AO：[官方仓库和 Windows 下载说明](https://github.com/Untrivial-ai/agent-orchestrator)、[实现状态](https://github.com/Untrivial-ai/agent-orchestrator/blob/main/docs/STATUS.md)。
- Paperclip：[安装](https://docs.paperclip.ing/guides/getting-started/installation/)、[Codex 适配器](https://github.com/paperclipai/paperclip-docs/blob/main/docs/reference/adapters/codex.md)、[OpenCode 适配器](https://github.com/paperclipai/paperclip-docs/blob/main/docs/reference/adapters/opencode.md)、[运行与预算](https://docs.paperclip.ing/how-to/set-monthly-budget/)。
- 指定桌面执行端：[ZCode Agent](https://zcode.z.ai/cn/docs/agents)、[ZCode 开源仓库](https://github.com/zai-org/ZCode)、[Qoder 桌面 Agent](https://docs.qoder.com/user-guide/chat/agent)、[Qoder deeplink](https://docs.qoder.com/user-guide/deeplink)、[Qoder Agent SDK](https://docs.qoder.com/cli/sdk/overview)。规划模型：[GPT-6 Astra 模型资料](https://developers.openai.com/api/docs/models/gpt-6-astra)。
