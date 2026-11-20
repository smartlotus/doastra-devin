# OpsPipeline 项目适配规范

## 定位
本项目唯一允许的第三方skill在本项目内称为 **OpsPipeline**。它在磁盘上的物理目录仍是宿主全局的
`.agents/skills/pipeline-ops`：那个目录为这台机上所有项目共用，项目边界内不移动、不改名、不复制。
"OpsPipeline" 指的是本项目对那个skill的使用口径，不是新装了一个skill。保留其运行可靠性方法，
不把通用模板中的Git同步、人工确认或新建状态系统机械套用到这里。
用户于2026-09-26新增的开发交付自动备份要求，见项目自有
[doastra-research](../.agents/skills/doastra-research/SKILL.md)；它是明确的用户要求，不是通用模板附加的流程。
本文件是项目内使用规范，不是新安装的skill，也未修改全局skill文件。

OpsPipeline只在多阶段执行、长任务、恢复、验收或交接问题中按需使用。
局部文案、简单查询、界面布局等不必启动整套流水线流程。
若宿主没有该skill，按本项目已有代码和这些规范继续，不为找skill停工。

## 保留的机制
- 明确run身份，禁止猜最新输入。
- 配置、代码、资源hash绑定；恢复前核对。
- 产物write-once；失败现场保留。
- 纳米/开发预算与正式预算分开。
- 单一状态写入者，观察器只读。
- 同一物理GPU/运行写权冲突协调，独立VM按真实配额与合同调度；重试有界。
- 验收票和具体故障交接。

## 对应本项目

### 2026-10-26 正式单对话与云端适配

按[SINGLE_CONVERSATION_WORKFLOW.md](SINGLE_CONVERSATION_WORKFLOW.md)将原部门映射为medium执行子 Agent，统一主对话调度和交付。子 Agent承担代码、实验、运行和分析，不仅审查；旧独立用户聊天和催办不自动恢复。下述owner/资源底座按同一对话中的唯一写权复用。

当前调度入口是 `plans/project_realignment_20261021/CURRENT_DISPATCH.md`，运行事实仍归各线
冻结合同、原始记录和公共资源账本。`.ops/PROJECT.md` 是跨对话摘要；不新增通用 OPS
任务数据库来竞争这些写入者。网页科研工作流按用户最新要求暂停，旧网页步骤仅作历史记录。

云端能力分别核对：公共 Drive CLI 的真实登录/独立 refresh/provider 字节读回；每个新 VM
的环境/来源恢复；原生或训练子进程的实际执行与退出；持久化及资源释放。单项 PASS
不替代整条链验收。云端暂停、跨 VM 恢复和自主释放按各线证据说明，不能从本地旧入口推定。

多 owner 在共享冻结检出内的既有备份采用独立 Git index、精确文件白名单和独立私有支线；
保留 shared HEAD/index，不在运行中 checkout、reset、笼统暂存或合并。检查是否上传应比较
实际文件 blob 和远端 SHA，不能仅看当前分支是否干净。用户指定的整体快照备份也须明确
是时间点保存，未完成代码的备份不构成主线集成或科研验收。

|职责|已有实现/位置|
|---|---|
|执行入口|scripts/run.ps1、src/spatial/__main__.py|
|阶段衔接|src/spatial/campaign.py|
|任务身份与恢复|src/spatial/workflow.py|
|输入/资源检查与锁|src/spatial/runtime.py|
|正式运行产物|runs/<run_id>|
|模型评估验收|各阶段gate.json、verify_complete|
|专家采集与验收|expert_data.py、receipts、dataset、gate|
|人工TUI控制|control.py、control_worker.py、tui.py|
|控制请求/退出日志|.runtime/control/operations|
|暂停|项目根STOP，工作单元边界生效|
|开发证据索引|reports/READINESS.json与对应交接报告|

不要另建与这些实现竞争的pipeline_state、看门狗、自动化定时器或状态写入者。
特别不能改lerobot旧项目的pipeline_state或Alpha看门狗。

## 不机械采用的规则
- 不要求每次开工git pull或每次对话结束git push；科研开发交付按doastra-research的用户授权版本策略备份。
- 不要求为单Agent局部任务建立多层协调架构。
- 不要求每个阶段重新向用户确认已授权事项。
- 不要求先安装工具或重写已有成熟模块。
- 不把纳米成功率设为科学质量门；专家资格回归是另一个明确规则。
- 不为凑记录复制巨型日志；交接提供必要摘要和原始证据路径。

## 恢复判断
进程活着：不删除锁，不启动第二份，不热改代码。
进程已退出且输入不变：按明确run继续，验收已提交记录后补缺失。
输入变化：拒绝伪装同一run，先明确修正或新实验方案。
预算耗尽：不能通过改文件偷偷扩容。
结果低分：保留结果，按预注册后续步骤继续。

## 完成条件
按用户授权范围完成实际工作并验证；不存在“skill全部流程走完就算完成”。
正式发车、数据采集、训练与实机是不同范围，不得混写。

## 本项目自有操作技能：doastra-ops
项目把上面这套使用口径固化为一个自有技能 `doastra-ops`，物理位于宿主全局
`C:\Users\28389\.agents\skills\doastra-ops\`（结构对齐 pipeline-ops：SKILL.md 记准则，references/ 记
文件映射 `project-map.md` 与恢复剧本 `recovery-playbook.md`，evals/evals.json 记只读验收用例）。它便于
调用时不再逐条重申规则，但权威仍是本文件与仓库代码/冻结 manifest：文档与磁盘不一致时以仓库为准。
约束（与本节一致）：该技能不得另建与之竞争的 state writer、看门狗或实验状态系统；2026-10-16用户要求的等待由独立只读观察器 tools/research_wait/observe.py 完成，使用原生进程退出事件和稀疏超时检查，自身报告位于.runtime，见AUTONOMOUS_EXPERIMENTS.md；不依赖Codex定时任务或系统任务调度器，也不控制实验；不引入 git 同步、
多层协调或每阶段重复确认；它只是把本项目已实现机制的调用方法讲清楚，不代替既有入口，也不自行授权发车。
引用技能本身不产生权限；本地发车/采集/训练按用户2026-10-16持续授权自主执行，无需逐项人类指令。人工控制保留，实机及其他外部权限不据此扩张。
