# CubePlace 支线下一执行计划：H8 判定对账、报告修复与任务失败定位

日期：2026-09-26；版本：v1；性质：计划与交接，不是发车指令。
近期状态：**H8有两个完整交付模型，但预注册交付目标未达成；任务成功仍为0/8。先完成证据裁定，不启动新确认。**

## 0. 下一执行 Agent 必须先知道

- 本次请求是更新计划。以后收到“执行该计划”时，从P0开始做开发/离线工作，不点击旧BAT，不继续旧种子池，不新跑训练。
- 不从experiment_007的“重启策略成立”“L1-C达成”“5/5样本外正确”直接推导下一实验；这些句子与预注册/原记录不一致。
- 用预注册、明确run与最终诊断重新裁定；旧RESULT与DECISION_LOG原样保留，新文件作补充审计，不覆盖历史。
- 不恢复被弃用或超预算的seed，不扩大六候选池，不以不同run名补第三个模型。
- 当前只优先做一项交付：**H8可重算的完整判定包与报告器修复**。之后用已保存的发现/开发轨迹分析抓取、滑落、释放失败；新研究只形成一个提案。
- CubePlace与PushT并列属L1；S1论文不重开。不得访问/控制N9，不读doastra，不修改只读lerobot。默认单Agent，计算按资源串行。

项目自有规范：[doastra-research](../../../../.agents/skills/doastra-research/SKILL.md)。按受影响能力读取运行验收/版本备份参考，不重建已有TUI或状态机，不把文档规划扩大为训练授权。

## 1. 路径、事实时点和最小读取范围

```text
PROJECT = C:/Users/28389/Desktop/doastraforgpt
LAB = C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab
H8 = LAB/reports/m1_transport_20260925/experiment_007
C7 = LAB/reports/m1_transport_20260925/experiment_006
NEXT_REPORT = LAB/reports/h8_adjudication_20260926/<unique-id>
```

缩写为文档路径，不是环境变量。PowerShell从PROJECT执行，模块CLI的run/dataset/config参数相对LAB。

读取顺序：

1. 根AGENTS、`docs/AGENT_WORKFLOW.md`、`docs/RESEARCH_TRACKS.md`、项目自有skill。
2. H8的PREREGISTRATION.md、RESULT.md、DECISION_LOG.json、DECISION_LOG_aborted_envfix.json；只解析，不执行。
3. `LAB/scripts/run_restart_arm_20260925.py` 的筛选、续跑、诊断读取与判定逻辑；相关subset/teacher JSON schema、确认统计函数和测试。
4. H8两模型明确的训练report、manifest、receipt、采样/损失记录、诊断及home episodes；对其余候选只读取对应筛选/技术失败证据。
5. 必要时读旧计划 [20260925_post_confirmation](../20260925_post_confirmation/NEXT_EXECUTION_PLAN.md)，其统计/通道/闭环谨慎解释继续有效，但H8已实际运行，不重复P3候选枚举。

规划时HEAD为 `cf9fd84cb3995ac8566236146577b1d53b2d0d54`；工作区有无关 `learning/doastra-field-guide.html` 修改及未跟踪N9产物。下一Agent重查diff，不还原或提交这些文件，不从Git列出的N9文件推断运行状态。本计划没有进行N9状态检查。

本轮只核对JSON、Markdown和脚本；没有重算模型预测、加载权重或重新验收全部trace。以下区分实测文件计数与报告声称。

## 2. 当前证据：两个条件通过不能替代三交付目标

### 2.1 原始预注册要求

H8固定候选池为879201、879211、879221、879231、879241、879251，按顺序使用；每seed到1000更新，计算751–1000训练loss均值，>0.40弃用，否则续到10000。

预注册主门明确为：**交付3个模型，三个在validation上全过dx门**；规则还明确“六个候选中学习种子少于3”属于失败分支，不允许追加池。

因此在没有更早有效修订协议证据前，本轮状态必须是：**预注册交付/主终点未达成**。可以同时报告两个已交付模型的正面条件指标；不能在结果出来后把分母3改为2而宣告原主张成立。

### 2.2 本轮直接读取的结果

| seed | 当前report更新数 | validation L1 | home记录 | lifted记录 | 完整任务成功 |
|---|---:|---:|---:|---:|---:|
| 879211 | 1000，未完整 | null | 0 | 未观测终点 | 未观测终点 |
| 879221 | 10000，complete | 0.151882 | 4 | 2/4 | 0/4 |
| 879231 | 1000，未完整 | null | 0 | 未观测终点 | 未观测终点 |
| 879241 | 1000，未完整 | null | 0 | 未观测终点 | 未观测终点 |
| 879251 | 10000，complete | 0.082875 | 4 | 2/4 | 0/4 |

879201的decision日志称910步基础设施/超额退出；P0需核对其明确历史身份与receipt，不把它归为规则P的假阴性或静默移出候选池。

最终诊断JSON（policy_clipped口径）确实包含：

| seed | validation dx幅度比/MAE | test dx幅度比/MAE |
|---|---|---|
| 879221 | 0.306156 / 0.066241 | 0.286984 / 0.068926 |
| 879251 | 0.887474 / 0.036341 | 0.825176 / 0.029937 |

validation各265帧、dx运动帧21；test各271帧、dx运动帧25。两模型按此口径均过0.25/0.75门。但预注册主要评价分区为validation，脚本/RESULT却突出test，必须明确原始判据与事后补充，不能因两分区恰好都过就省略差异。

### 2.3 必须补齐的证据矛盾

- DECISION_LOG最后arm_verdict写两个交付者`diag_ok=false`、`dx_test_amp=null`、`dx_gate=false`，同时有lifted=[2,2]；RESULT写test2/2通过。最终诊断文件存在说明可能后来补完，但缺可追溯的补完/重聚合链。不能任选摘要作为权威。
- “5/5判别正确”没有完备终点标签：三个筛掉者只到1000，是否续到10000仍失败未知。短期validation高不能当最终失败的真值。
- 正类应定义为“继续/最终达门”；续跑者最终失败是false positive，不是预注册文字中所写的false negative。混淆矩阵要先定义正类，并为弃用者标`unobserved_counterfactual`。
- 两个被筛选交付者的2/2是条件通过率，不是六候选的交付产出、不等于策略总体可靠率。需至少同时报告6候选、1技术退出、3筛除、2完成、2条件通过、0完整任务成功。
- 旧C7独立确认阴性仍保留；H8使用发现队列且复用875300–875303开发reset，不能“修订为C7现已成功”。查看同一test多次的历史需登记，不能称又一次全新独立确认。

## 3. P0 — 实验身份与判定裁定（不训练）

生成 `CANDIDATE_LEDGER.json`，每个预定候选只有一条主记录，附所有attempt：seed、run路径、config/code/runtime/dataset hash、预算、开始/暂停/失败/弃用/完成、筛选窗口实际step与数值、终点是否观测、实际消耗、排除原因。

多次arm_start/screen_error只是操作尝试，不能重复算候选或训练seed；未开始优化的资源拒绝与实际已消耗训练预算分开。手写的0.519等窗口均值要对照751–1000原始loss重算，要求250个连续、有限、唯一step；缺失时写unknown，不凑值。

对齐最终teacher JSON和checkpoint receipt：明确谁生成、checkpoint hash、partition、policy_raw/clipped、诊断脚本版本和时间。新离线对账只重算保存指标，不再对确认/test跑模型或拿它们挑新阈值。

输出 `ADJUDICATION.json` 至少包括：

```text
protocol_delivery_target = 3
candidate_pool_size = 6
delivered_complete = 2
primary_endpoint_met = false
pool_exhausted = true
delivered_validation_passes = 2  # 通过原始JSON/来源核验后填写
conditional_test_passes = 2     # 次要，明确条件分母
full_task_successes = 0
full_task_attempts = 8
screened_out_final_outcomes = unobserved
scientific_status = preregistered_target_not_met
operational_status = pool_exhausted_with_infrastructure_attrition
```

如果发现结果前另有合法且可追溯的预注册修订，先记录修订时间/内容/授权再判断，不以当前RESULT里的解释作为事前修订证据。无该证据则严格沿用原失败分支。

基础设施退出影响筛选器本身的因果判断，但不允许把未交付第三模型算成功。分别记录“操作性交付目标未达成”和“筛选规则的完整敏感性/特异性尚不可识别”，不要反向宣称已完全证明规则无效。

### P0完成门

六候选一一对账、损失窗口可复算、最终模型与teacher/episode身份相符、机器日志与新判定包差异有解释。旧日志/报告/预注册不修改；生成 `CLAIM_CORRECTIONS.md`，新支线索引引用它。

## 4. P1 — 修复判定器与交接入口，避免下一轮重复误报

最小改动范围：restart脚本中的结果读取/聚合可提取为不启动worker的纯函数或独立离线reconcile命令，以及相应tests和支线文档。不要为此重写模型、数据、资源门或整个调度器。

要求：

1. 缺diagnostic、非零返回码或schema不匹配→`pending_analysis`/`analysis_failed`，不能写成科学dx失败；后续合法补完可以新增分析修订包，绑定明确来源hash，不覆写旧事件。
2. 主门显式检查交付数恰好满足3及三者validation通过；2/2有正面指标但不能PASS。pool耗尽是终态，不自动再生seed。
3. 日志聚合须跨恢复保留原候选顺序和已交付记录；不能因为剩余列表变小、某次arm_start数组为空，就重置实验分母或丢失过去成本。
4. 将validation主终点、test补充、lifted里程碑、home完整成功分别显示。TUI里的COMPLETE仅指计算/分析完成，科研gate失败必须另列。
5. observer关闭不影响运行；本次只读reconcile不创建训练run、不清除STOP/锁、不触发teacher推理。正式启动BAT保持原授权边界。
6. 若生产脚本已有活动run，禁止热改其source；先完成独立纯离线工具，运行代码变更安排在释放后。当前计划不检查N9也不推断整机空闲。

必要测试：2/2不能过3目标、3个齐备且全过才PASS、test过但validation不通过仍失败、缺文件≠科学失败、重复事件不重复计数、技术退出不当plateau、窗口少/多/重复step拒绝、候选池耗尽不自动扩容、恢复后分母与成本保持、未知schema拒绝。

使用最小合成JSON夹具，不再跑10000更新来测报告函数；模型/恢复数值路径未改时保留既有验证证据。

## 5. P2 — 任务成功仍0/8，定位已交付模型的完整失败链

只读879221、879251八条既有home trace和已有RGB；可与发现阶段877xxx记录比较，但不新开rollout、不改变成功定义。P0修正后的筛选结果不取代实际任务能力。

逐episode重建：首次双指接触、带接触抬升、运输、物体离手、触桌、实际开度与夹爪命令、离手时/最终目标误差、撤离及稳定时长。成功判断必须按原任务规格，不用z>0.02替代真实抬升门。

至少区分：从未抓到、接触但未抬起、闭爪滑落、开爪释放过早/落点偏差、落点正确但仍持物、落点/释放后不稳定。缺字段或不能判定记unknown，不依据末帧猜此前机制。

选择可重复的一个最早失效点：如果两模型都在持物阶段发生滑落，先提出控制/时序或专家覆盖的单因素假设；如果多数从未接触，优先接近对准；如果类别不一致，提交异质性结论，不把平均偏差包装为唯一根因。

输出 `CLOSED_LOOP_EVENTS.csv`、`FAILURE_LOCALIZATION.md`和已有RGB联系表。8条轨迹来自两个被选模型及同一四reset，不能当8个独立训练重复。

## 6. P3 — 只提出一个新的研究任务，不自动执行

默认优先任务能力修复，因为已交付模型仍0/8；若选择继续研究筛选规则，应单独清楚说明为何它比闭环修复更优先，不同时启动两条大矩阵。

### 选项A：由P2证据驱动的闭环单因素开发

新提案固定一个失败阶段、一个干预变量、匹配基线、原数据/模型/成功门与新run，规定有限预算和固定checkpoint选择。若增加观测、改动作合同或补专家末段数据，要显式标为新合同/新数据因素，不称纯代码修复。旧test和home窗口只能作开发回归，未来确认必须更换。

### 选项B：筛选/重启策略的独立策略级验证

不能只统计被选择模型中的通过率。预先规定候选池、完整成本、停止规则、同预算不筛选基线、技术失败处理和不可达目标处理；主单位是一次独立队列/候选池的策略运行，而不只是筛出的seed。

需要回答两个不同问题：

- 策略在限定成本内是否提高终点交付产出？统计全部候选、失败、重训、wall/active成本，避免与旧3seed无筛选策略的预算不等对比。
- 阈值0.40能否预测10000步终点？若不继续被拒者则敏感性/特异性未知。必须在新、预先指定的审计样本上测完整终点，或明确仅估计被接受者条件成功率；不能再次声称5/5全分类正确。

不得续训本次三个弃用者来事后补“样本外标签”；它们属于既已决策的历史。反事实审计要在新方案中预注册，成本一起计算。阈值不得靠旧C7test调优。

两选项均需新规格和相应实际启动授权；历史PREREGISTRATION里引用的“全面授权”只记录历史执行背景，不自动覆盖新候选池、新数据或更大预算。已有当前会话授权明确匹配时可继续，不重复索取同一授权。

### 不允许的下一步

- 把2/2改作原3/3主门通过；用“组合证据更强”抵消未达预注册目标。
- 把C7旧阴性改为已获独立支持；把测试集已看过的本队列称fresh test。
- 因loss较低就挑最好seed、删掉技术退出、追加候选直到交付3个。
- 推进C5空间大矩阵或跨任务方法论文，把lifted代替完整放置成功。
- 用零重叠小样本散点断言优化吸引盆已因果证明。

## 7. AI执行流程与明确交付

| 阶段 | 依赖 | 交付 | 可否启动训练 |
|---|---|---|---|
| P0事实裁定 | 明确原记录可读 | ledger、adjudication、corrections | 否 |
| P1报告器修复 | P0定义好分区/分母/状态 | 纯离线入口、定向测试、TUI状态说明 | 否 |
| P2失败定位 | 八条指定trace完整可验证 | 事件表、unknown和唯一候选问题 | 否 |
| P3下一实验提案 | P0–P2有可信结果 | 一个SPEC_DRAFT与资源/成本/比较合同 | 否 |
| 后续运行 | 用户明确授权该规格＋资源门 | 新run、原始记录、预注册判定 | 才可执行 |

若输入不全，先交付partial列出缺失路径，不猜latest。若发现指标来源无法验证，标unverified而不调整数值。可以先完成不依赖缺失内容的报告函数和测试，不能把等待发车当停止开发理由。

建议新报告目录：

```text
LAB/reports/h8_adjudication_20260926/<unique-id>/
  BASELINE.json
  CANDIDATE_LEDGER.json
  ADJUDICATION.json
  CLAIM_CORRECTIONS.md
  CLOSED_LOOP_EVENTS.csv
  FAILURE_LOCALIZATION.md
  NEXT_EXPERIMENT_PROPOSAL.md
  TEST_EVIDENCE.md
  DELIVERY.md
```

每份JSON：schema/version、purpose、status、输入路径/hash、分析版本、分区、分母、结果/unknown、限制。新指标没有实证时为null，不能预填PASS。中文交接可用；稿件、摘要、图注等发表材料默认英文。

开发交付按项目自有skill补齐：已有TUI/手动启动/暂停恢复/独立进程能力只验受影响部分；CPU分析可按资源并行，GPU/渲染串行；不默认多Agent。不得为了报告修复装新管理框架。

## 8. 版本备份和交接准确性

遵循 `.agents/skills/doastra-research/references/versioning.md`：后续已验证代码变更精确暂存、提交，并备份到已确认GitHub仓库的合适支线；备份前检查remote/可见性/完整提交范围和活动冻结身份。不能夹带其他Agent修改、密钥、checkpoint、缓存或未授权数据，不自动合并/公开研究/release。远端SHA核对后才称已备份。

本次是纯计划，没有新增实现代码；未执行远端代码备份，也未改变当前分支/提交，以免影响未知活动冻结身份。下一实现交付须报告commit/远端状态；网络或权限失败给精确未完成原因，不假称上传。

未来handoff必须提供：本任务实际diff、测试命令和结果、明确run/输入身份、哪些操作真的运行、哪些仅计划、技术/科学状态分离、下一条精确操作及前提。新CLI需在实现后用`--help`和fixture验证；本计划里的拟议文件名不是现有可发车命令。

## 9. 可复制给下一执行 Agent

> 请执行 `C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab/plans/20260926_h8_adjudication/NEXT_EXECUTION_PLAN.md` 的P0–P3开发与离线工作。H8六候选只交付两个，原预注册要求三个；不能接受旧RESULT的“2/2即成立”。从原loss、checkpoint/teacher/episode身份重建完整ledger，保留旧日志并修报告器的分区、缺诊断状态与分母处理。随后分析879221/879251的八条既有home轨迹，完整任务仍0/8。只提出一个下一干预，不自动训练、补种子、恢复弃用者、读取N9或重用确认test调参。按项目自有科研skill交付受影响能力、精确测试和本任务已验证代码备份；纯计划/未执行状态如实记录，不扩展为发布研究成果的授权。
