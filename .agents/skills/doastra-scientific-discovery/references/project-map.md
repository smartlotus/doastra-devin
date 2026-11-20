# DoAstra 项目地图与接续规则

## 项目边界

本技能依据当前连接的 `doastraforgpt` 工作区编写。工作区当前项目标题为
`ACT continuation and planar pushing comparison`，核心科研分线为
AB-A、AB-B，另有已经完成执行队列的 ACT 比较基准。

不要把其他工作区或其他项目的模型、指标、结果、训练状态和论文结论混入本项目。尤其不要把其他视觉/K230
项目的目标或结果自动并入 A/B。

## 当前状态快照（2026-11-16）

本节是定位用快照，不是永久状态数据库。每次接手必须重读
`.ops/PROJECT.md`、当前 line handoff、冻结合同和 provider/原始证据。

### A 线

-   A0/A1 的历史输入、机制审计和工程准备已有完成记录。
-   A1 审计范围包括 288 个 A03 episodes、32 个 A04 slots、60 份可用
    branch journals 和 667 个 archive members。
-   A1 的完整历史描述不能单独证明新方法有效。A04 没有形成 learned
    held-out signal；原 broad historical-physical-separation claim 保持
    disabled。
-   A2 的科学问题是：完整的新 prefix commitment 是否相对旧 tail 和
    first-action-only arms 改变 full-task outcomes，并产生有用的
    root-level variation。
-   2026-11-16 的冻结设计包含 32 个前瞻筛选 roots、两个 heads、三个
    arms、八个原始 strata、八个四-root shards，总会话 ceiling 13,920
    秒。A3/A4 仍受预注册 label-support gates 约束。
-   `.ops/PROJECT.md` 记录 Kaggle `145307781 v1` / shard s01 为
    RUNNING，并要求只观察该精确版本、不要再次
    Save；七个后续包是预先冻结的 s02--s08 dispatch002。
-   **状态冲突必须处理**：`scoped_pilot_s01_dispatch002/PROPOSAL.json`
    仍含 `FROZEN_PROSPECTIVE_SHARD_NOT_SUBMITTED` 和
    `execution_enabled=false`；旧 `CURRENT_READINESS.json` 仍写
    `A2 VALUE_CONTRACT_DRAFTED`。冻结文件
    `A2_SCOPED_PILOT_FREEZE_001.json` 则登记了八个 s01--s08 run
    IDs。不要只依据某一份 JSON 推断 provider 终态。先核对精确 Kaggle
    run/version、provider status、archive 和 full-byte
    acceptance；不要重新 Save、重复提交或重发。

### B 线

-   B02b 的匹配恢复监督拟合在两个 seed 上改善了暴露轨迹的 action
    MAE：四个 student cuts 分别下降 26.02% 和 29.17%；350 个
    teacher-followed windows 分别下降 9.05% 和 11.17%。
-   这不是闭环成功的证明。32 个正式 native evaluations 的历史臂为
    3/8、3/8；恢复臂为 3/8、4/8。预注册结论是
    `NO_TWO_SEED_MATCHED_RECOVERY_GAIN`，固定配方已关闭。
-   32 个 evaluation endpoints 共享八个 prospectively fixed physical
    initial states；统计单位是八个 roots，不是 32 个独立 roots。
-   三个恢复 near-miss roots r06/r07/r08 的最后 pre-entry H6 boundaries
    为 controls 126/132/156。它们是 outcome-informed development
    cases，不是 held-out test。
-   `near_goal_state_qualification/REPORT_001.md` 报告 Kaggle
    `145306419 v1` 已完成三个状态的保存/重载/恢复、414 个原始 controls
    和原模型 query parity；`VERIFICATION_002.json` 状态为
    `NEAR_GOAL_SOURCE_AND_COMPARISON_CHECKS_PASS`。
-   **状态冲突必须处理**：`.ops/PROJECT.md` 仍称 exact-state
    qualification RUNNING，并要求先
    observe/publish/audit；`OPS_HANDOFF_048.json` 也保留资格任务作为
    next step。必须核对 provider 终态、Drive full-byte archive 和最终
    audit，再决定是否进入 `near_goal_intervention/PLAN_001.md`。
-   后续候选诊断是同一 near-goal state 上比较 failing head 的 ORIGINAL
    block 与 sibling head 的 SIBLING_BLOCK，之后交回 failing head；固定
    absolute deadline 1000。该计划的预设上限为 5,172 controls、258,600
    physics substeps、6 restores、0 resets、0 teacher calls、0 optimizer
    updates、2,100 active seconds、2,160 lease
    seconds。只有在资格证据被确认后，才能按当前 owner
    和合同决定是否执行。
-   即使 sibling block 在这三个开发案例上有收益，也只能支持局部
    corrective-action
    mechanism；不能直接声称新方法、独立泛化或跨任务有效。长期 useful
    method、independent generalization、profiling、second task 和 paper
    仍未完成。

### ACT

-   原始合同 384 个 units：382 accepted、2 个原始 UNKNOWN、0
    个已知未执行。
-   接受结果为 151 SUCCESS、231 FAILURE。
-   由于两个 UNKNOWN，registered confirmation unavailable；结果只能按
    descriptive evidence 报告，不生成确认性检验结论。
-   最终结果表、摘要和英文报告已交付，现有强模型比较稿已纳入最终 ACT
    结果。
-   不要重启、重发或补跑原始 ACT 队列；不要把 ACT
    队列完成等同于长期泛化方法完成。

## 状态与证据源优先级

1.  原始 provider status、精确 run/version、worker/observer 和终态日志。
2.  冻结合同、source/input hashes、manifest、archive full-byte readback
    和独立审计。
3.  对应研究线最新 report、decision 和 task-specific handoff。
4.  `.ops/PROJECT.md` 当前摘要。
5.  旧 handoff、历史 snapshot、README、`docs/RESEARCH_TRACKS.md`
    的历史语境。
6.  AI 的总结。

`docs/RESEARCH_TRACKS.md` 中较早日期的"当前状态"不能覆盖 2026-11-16 的
`.ops/PROJECT.md` 和实际运行原件。

## 组织和写权

-   当前项目采用单对话 Root 调度 + medium 子 Agent 实际部门执行。
-   A/B 使用各自 worktree、branch、任务 owner
    和研究证据目录；不要混用执行身份。
-   Root 负责共享 `.ops/PROJECT.md`、跨线协调和 Git index；每个
    run/provider 事务必须有唯一 writer。
-   子 Agent 可承担实际实现、执行、分析和交付，但不能自行取得别线、共享
    provider、凭据或 Git 写权。
-   不创建第二总调度、竞争 handoff、额外任务数据库或新看门狗。

## 网页科研状态

`.ops/PROTOCOL.md` 明确要求按当前 `.ops/PROJECT.md` 与
`CURRENT_DISPATCH.md`
服从项目网页科研暂停。除非更新的用户指令或当前项目记录明确解除暂停，不得唤醒历史网页科研聊天、Chrome
工作流或
`doastra-web-review`。本技能仍可整理已有原始文献、内部证据和研究假设，但不得通过其他入口绕过暂停。
