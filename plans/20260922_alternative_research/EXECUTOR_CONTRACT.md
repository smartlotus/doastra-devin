# 执行 Agent 共同合同与交接提示

版本：ALT-EXEC-v1；日期：2026-09-22。这是两份计划的实现合同，不是可以直接发车的配置。当前用户只要求规划文件；本轮不执行下面开发任务。未来用户指定“按计划A/B开发”后，完成该范围的实现、CPU验证和交付，不在常规开发步骤间重复确认。

## 1. 阅读顺序与事实优先级

依次阅读根AGENTS.md、docs/AGENT_WORKFLOW.md、本文件、选中的一份计划、EXECUTION_SPEC.json、ASSET_AUDIT.json和文献表。未选中的课题不自动实施。两计划不取代N9，禁止改动plans/LATEST.md或papers/LATEST.md使当前主线丢失。

实际代码/原始证据高于旧总结；本合同的矩阵和科学限制约束新研究。JSON和正文不一致时必须报告具体字段并修订规划版本，不默默选一个。源数据hash变化只说明当前身份不同，需要查明原因，不能自动用新hash覆盖审计。

## 2. 开发与运行权限

| 任务 | 收到“按A/B开发”后的处理 |
|---|---|
| 新目录代码、schema、CPU单元测试、只读离线分析 | 在指定范围自主完成；不要求每阶段确认 |
| 读取明确输入/指定只读LeRobot环境定义 | 按项目已有边界读取，不遍历外部源码库 |
| GPU推理、渲染、真实短预演 | 需要已有明确覆盖该动作及预算的授权；无授权时完成代码与CPU验证后交付可审查预演清单 |
| 正式launch/collect | 需要用户明确指令；文档、confirm字符串、PASS均不代替授权 |
| 全局环境、doastra、远端发布、实机 | 不在范围 |
| 多Agent | 默认不用；只有用户明确要求并行才分派 |

权限由会话中的真实用户指令决定，不能把JSON里`false`机械理解成已获授权后仍需重复询问。反过来，执行Agent也不能把文件字段改为true就制造授权。

## 3. 写入范围与隔离

开发阶段允许的新目录：

- A：`research/alternatives/failure_calibration/`
- B：`research/alternatives/stochastic_evaluation/`
- CPU分析输出：`reports/alternative_a/<protocol_digest>/<analysis_id>/`或对应B目录。
- 正式运行输出：`runs/alternative_a/<freeze_digest>/`、`runs/alternative_b/<freeze_digest>/`。

研究依赖引用既有模块的精确hash，但不把新研究导入当前N9 worker。不得修改已有run中的任何文件，连“补元数据”也写到新receipt中。

`scripts/run.ps1`是未来正式运行的唯一接入例外：只有新runner已完成本地测试、确认相关正式进程不在使用入口/共享模块后，才能新增`alternative-a`/`alternative-b`分支，转发到相应cli；保留旧命令行为。不要重构原分发器，不改N9配置/采样器，不新增自动发车TUI快捷键。接入前先列出受影响文件和回归范围，不需要额外形式审批，但真实GPU/launch仍按授权边界处理。

实施前检查锁、PID、启动时间和命令行身份；单次无匹配进程不等于没有活动实验。存在相关运行时先完成独立目录开发/CPU工作，接入修改排队；不主动暂停主线，不删除锁。CPU分析默认单进程或至多2个IO线程；不加载torch/MuJoCo做纯CSV/NPZ统计。

## 4. 拟实现CLI契约

以下都是**待实现接口规格，当前不存在，不可当成现成命令执行**。

公共子命令：`preflight, plan, status, verify, report`。A另有`inventory, features, fit, evaluate, shadow`；B另有`probe, freeze, launch, resume`。A的shadow也须先freeze，故A实现`freeze, resume`以支持该可选阶段。

- `preflight --protocol <file>`：只读核验输入、版本、授权缺口和预算，不创建正式run，不执行策略，不改变STOP。
- `plan --protocol <file>`：输出完整矩阵/预期job数/写入目标；没有结果。
- A的离线命令必须显式`--analysis-dir`，拒绝复用已有完成目录。`fit`只能接受冻结FIT/CAL manifest，不能扫描目录自行找test。
- GPU的`probe/shadow/launch`要求明确开发或正式作用域、冻结协议、已核实授权和本项目运行锁。开发和正式窗口分开。
- `resume --run <absolute_path>`：不寻找“最新run”，核对原冻结源码/输入、累积预算和既有batch成员；不自动清理STOP。
- `report --run/--analysis-dir <path> --final`：全部预期key、记录、trace和派生计数验收后才final；缺失时只允许partial。
- JSON/CSV使用UTF-8，浮点单位明确，NA不写成0；分析时区统一UTC，面向用户可展示Asia/Shanghai。

所有入口默认无副作用帮助/状态；错误返回非零并输出机器可读`error_code, detail, input_path, next_action`。配置的DESIGN_ONLY状态不允许进入正式runner。

## 5. 状态机与证据

建议最小状态：`DRAFT → INPUTS_VERIFIED → IMPLEMENTED → CPU_VERIFIED → READY_FOR_AUTHORIZED_REHEARSAL → REHEARSAL_VERIFIED → FROZEN → RUNNING → COMPLETE`。可中断状态为`PAUSED, BLOCKED_TECHNICAL, PARTIAL_BUDGET`。A纯离线在CPU_VERIFIED后可独立完成分析，不被可选GPU阶段阻塞。

每个状态变更包含协议hash、输入hash、代码hash、阶段和receipt路径。科学效果差不触发技术重试；不可用数据、恢复身份不一致和超预算是不同状态。

固定job/batch完成后原子写入；预先存在且hash一致的已完成结果直接验证复用，不重跑。hash不同则停止并保留冲突，不能覆盖。输出最终包通过后不可变，修改分析逻辑使用新的analysis_id。不能用此计划中的ASSET_AUDIT代替新方法验收。

GPU锁必须复用项目现有仲裁能力；如果当前协调器没有新研究作用域，先实现最小适配、CPU假worker测试及必要短预演，不另起不受控后台进程。所有Start-Process后台helper隐藏窗口，不控制其他项目进程。

## 6. 按顺序可交付的任务

| ID | 依赖 | 交付/完成标准 |
|---|---|---|
| COMMON-01 | 用户选定A或B开发 | 输入/进程/依赖快照；现有未提交改动清单；明确只读白名单 |
| COMMON-02 | COMMON-01 | RELATED_WORK_CHECK.md：最近邻全文核对、剩余贡献、是否降级 |
| A-01 | COMMON-01 | inventory、schema、全trace审计；17节点计数对账 |
| A-02 | A-01 | split和features；零group泄漏、未来修改不影响前缀 |
| A-03 | A-02 | 固定基线与校准；零成功/迟到成功/整轨警报测试通过 |
| A-04 | A-03, COMMON-02 | 固定离线矩阵、所有预定单元、英文报告；效果差也交付 |
| A-05 | A-04, GPU授权 | 可选shadow实现与预演/冻结/600次执行；不截断 |
| B-01 | COMMON-01 | RNG_DRAW_AUDIT、noise_plan和adapter；CPU契约验证 |
| B-02 | B-01, COMMON-02, GPU预演授权 | 960请求等价B0微实验；技术门和成本门判定 |
| B-03 | B-02 | 96批job矩阵、STOP/恢复/预算、CLI、入口最小接入；有预演授权时完成独立40episode状态预演，否则交付READY等待该权限 |
| B-04 | B-03, 正式授权 | 冻结和960episode矩阵；partial/complete真实判定 |
| B-05 | B-04 | 配对指标、计时和英文报告，全部数字可复算 |

不得因COMMON-02仍需查文献就停止可独立完成的输入审计。若科学创新被否定，先汇报证据与已完成工程工作，不花正式预算维持原论文主张。

## 7. 给执行Agent的任务提示

**选择A时可直接使用：**

> 按 `plans/20260922_alternative_research/PROJECT_A_FAILURE_CALIBRATION.md` 和共同合同开发ALT-A-v1，先完成COMMON-01/02与A-01至A-04。保留现有主线与历史证据；默认单Agent、CPU离线，不启动GPU、渲染、shadow或正式实验。所有文件在规定新目录，按固定分区、特征和基线实现。完成原始数据审计、泄漏负例、迟到成功与batch成本fixture、离线报告；发现研究空白重合或样本不足如实交付，不扩大模型或预算。只有用户后续明确授权后执行A-05。交付具体路径、验证命令、实际结果及未实现项。

**选择B时可直接使用：**

> 按 `plans/20260922_alternative_research/PROJECT_B_STOCHASTIC_EVALUATION.md` 和共同合同开发ALT-B-v1，先完成COMMON-01/02与B-01，并准备B-02/B-03可审查实现。禁止改全局LeRobot、N9和旧评估记录；默认单Agent，不运行GPU/渲染/正式矩阵。覆盖全部DDPM随机draw，明确legacy与episode_keyed语义，按2模型×40reset×3repeat×2协议×2layout生成960episode/96batch计划。用CPU假worker验证STOP/恢复/预算/身份，完成预演清单与成本公式。取得相应真实授权后按计划执行，不重复请求已覆盖阶段授权。代码可用、技术预演通过、科研假设成立分别报告。

这些提示是未来任务文本，不代表当前对话已选定或授权其中任何执行。
