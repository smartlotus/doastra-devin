# 支线02｜Can 外部复制线专属二端持续工作流

生效：2026-10-20。用户本轮将该执行线称为“支线02”；计划文件的正式科研合同仍为 `BRANCH3_CAN_EXTERNAL_REPLICATION_20261019_V1`，入口为 `webhelp/B3_Can_Plan_AI.md`。本文件只约束这条 Can 线，不改 B2 CubeLift、B1 CubePlace、PushT 或 SmolVLA 的 owner、暂停和预算。

## 两个固定端点

| 端点 | 唯一职责 | 不得越界 |
|---|---|---|
| 当前 Codex 对话 | 唯一执行端：读取本地证据、准备任务包、连接浏览器、发送与归档网页回答、核验来源、改代码和文档、冻结合同、调用既有入口、观察运行、复算原始结果、备份和交接 | 不把网页建议当事实，不改历史冻结结果，不为等待网页而结束总目标 |
| 网页 ChatGPT `https://chatgpt.com/c/6ad71725-6e0c-83ec-b793-44fe739884c7` | 科学规划与审议端：方向研究、竞争解释、文献检索、B3 阶段决策、最小区分实验、停止/升级条件 | 不执行本地代码、测试、下载、训练、评估或 Git；不产生运行状态和发车授权 |

网页端必须实际选中 `@doforastra` 并先调用 `workspace_info`。2026-10-20 已核实该会话标题为“支线03”，工作区为 `doastraforgpt`、ID `422414d348a0`；这只是连接证据，不是 Can 实验结果。

## 总目标与不提前停止

本线的持续目标覆盖 B3-0、B3-1、B3-2、B3-3，直到出现计划定义的有效科研出口，并完成本地交付、网页终态决定、finding 处置、交接和授权范围内的代码备份。有效出口可以是继续、换路线、关闭某版本或 `UNKNOWN`；不要求强行得到正结果。

下列事件都不是总目标完成，也不能让工作流自动停下：

- 单个网页任务发送、网页回答完成或一次 `watch_timeout`；
- B3-0 文档/代码完成、静态审查通过、CPU 测试通过或私有 checkpoint 完成；
- 资源等待、下载准备、环境不兼容或某一阶段完成；
- 计划中的训练/评估尚未执行，或某阶段被条件门阻断。

用户明确 STOP/暂停时服从该指令；B3 计划定义的科学终态与全部交付核对完成后才结束总目标。真实外部权限或输入阻塞须保留证据和下一步，Goal 的 blocked 状态按宿主规定处理，不能自行标 paused。等待网页回答时保持同一完成观察器，不重发、不换会话、不把短 RPC 超时解释为工作流停止。

## 每轮闭环

1. 本地先核对当前计划、原始证据、输入指纹、owner、进程和预算，写出本轮问题、对照、可观察行为、成本和停止条件。
2. 用 `tools/web-review/workflow.py` 建立唯一任务包；发送前执行 `inspect`，确认无输入漂移；实际网页端只发一次并保留 `DELIVERY_ATTEMPT.json`。
3. 在同一 Chrome 会话等待正确 `BEGIN_WEB_REVIEW:<id>` / `END_WEB_REVIEW:<id>`、生成停止和完整原文。网页等待不是本地暂停；等待期间继续独立的本地准备工作。
4. 将完整回答捕获到任务包，打开原始引用核验，在 `LOCAL_REVIEW.md` 写明采纳、不同意或待证据及原因。网页建议不改变权限、不替代原始结果。
5. 当前 Codex 直接实施已授权的最小下一步：文档/代码修复、合同冻结、既有入口发车、控制、观察和复算。不得建立第三个规划端或第二套实验状态库。
6. 用真实原始证据判断阶段出口，保留负结果与 `UNKNOWN`，更新本线交接和计划状态，然后继续下一包或进入计划定义的终态。

## 本周期的实际终态

2026-10-20：本线已完成真实二端闭环和两模型诊断。指定网页的 `b3_009_cycle_exit_20261020_v1` 作出 `STOP_ROUTE / EXIT_CURRENT_FIXED_CAN_CYCLE_NEGATIVE_B3_0_FEASIBILITY`，本地核验采纳。微型模型编译成功、保存Can模型编译失败；没有Can动作、RGB或学生训练结果。

原计划B3-0明确规定无法形成可实现环境/观测合同则停止新线。本轮据此关闭固定Windows/MuJoCo3.2.3/PyPIrobosuite1.5.0实现版本；B3-1未运行，B3-2/3未进入。不是因发包、等待或阶段代码完成停下，也不代表全部科研阶段或长期目标完成。

当前交付：[最终报告](../reports/branch3_can_20261020/B3_CURRENT_CYCLE_FINAL_REPORT.md)、[阶段状态](../reports/branch3_can_20261020/B3_CURRENT_CYCLE_FINAL_STATUS.json)、[当前四项B3-0产物](../reports/branch3_can_20261020/final/DATASET_CARD.json)。原始失败、UNKNOWN、代码审议处置与所有冻结身份均保留。最终需求审计和远端SHA核对见报告目录的FINAL_ACCEPTANCE与CHECKPOINT_BACKUP_FINAL_CYCLE。

专属两端职责规则仍可携带使用；当前无待执行实验。未来只有新的独立辨别证据与新版本身份才重新审议，不能重开旧run、扩大原帽或换版本追求通过；不自动向其他聊天发消息或控制其运行。

## R1 接续（2026-10-20）

用户明确指定的新规划页为 https://chatgpt.com/c/6ad71725-6e0c-83ec-b793-44fe739884c7；本轮计划入口为 `webhelp/doastraforgpt_review_20261020/doastraforgpt_review_20261020/branch3_can/AI_PLAN.md`。旧周期终态作为历史保留，当前进度见 `.ops/PROJECT.md` 的 Can 节。本轮先执行 B3-SOURCE；只有候选、隔离资源和新合同满足后才进入条件阶段。Goal 保持到本轮有证据的终态及交付完成；网页生成与资源等待不等于完成。

## R1 本版本终态

新网页任务 `b3r1_003_dispatch_exit_with_cpu_20261020` 已实际读取5份证据并裁决 `STOP_THIS_RUNTIME_ROUTE / INCOMPLETE_DISPATCH_UNKNOWN`，本地采纳。B3-SOURCE和新隔离环境字节准备完成，但一次编译派发退出且没有worker收据，实际native次数及新栈编译能力保持UNKNOWN。按新计划未知退出停止、禁止重试；不进入语义资格、训练或转移。详见 `reports/branch3_runtime_compile_r1/FINAL_REPORT.md`。这是该版本的工程失败出口，不是长期科研目标完成。
