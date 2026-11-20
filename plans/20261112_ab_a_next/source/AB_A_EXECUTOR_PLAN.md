# AB-A 执行 AI 版规划书

版本：v2.0｜状态：PLANNED / NO_LAUNCH｜日期：2026-11-12

## 0. 执行边界

本文件是给执行 AI 的任务合同，不是发车授权。当前只允许读取、hash、CPU 静态分析、生成 proposal/contract 草案和写入规划/审计文件。未经新的明确运行授权和新 contract，不得：

- 训练 gate、加载完整 policy、调用 teacher、执行 MuJoCo control、渲染新 rollout；
- 触碰 ACT 队列、AB-B 进程、旧 A03/A04 archive、旧 checkpoint 或 N9 配置；
- 修改全局 LeRobot/环境源码、外部安装包或旧运行入口；
- 用 A04 的局部标签继续追加 seed、cut、split 或 A05 evaluation；
- 把 plans/20260922_alternative_research/ 的 ALT-A/ALT-B 当作当前 AB-A 输入。

当前 owner 边界：A 支线只改执行器/计划采纳决策，基础 policy 权重冻结；B 支线独立管理学生训练。所有 provider mutation、云端提交和共享 handoff 由 Root 管理。

## 1. 当前状态与事实锁

必须把以下状态原样写入 CURRENT_STATUS.md：

- A01：DISTINCT_TESTABLE_CANDIDATE，只是查新候选，不是有效性证明；
- A02：engineering qualification evidence，通过 restore、processor、RNG/shadow、STOP/resume 等工程检查的范围仍不等于科学收益；
- A03：288/288 完成，95 SUCCESS、181 VALID_POLICY_FAILURE、12 INVALID_INITIAL、0 UNKNOWN/NOT_RUN；H6 rescue 23、反向 loss 1；描述性开发证据；
- A04：32 slots，26 ties、2 CONTINUE-positive、2 REPLACE-positive、2 missing；两个 seed validation MSE 高于 zero predictor，paired gain=0；状态 A04_INCONCLUSIVE_CLOSED_AT_THIS_VERSION；
- A05/A06/A07：当前版本关闭；
- no active A scientific run：新工作点是新 estimand 规划和低成本审计。

原始证据：

- .runtime/ab_a_native_env/reports/ab_a/A03/full_matrix_001/A03_REPORT.md
- .runtime/ab_a_native_env/reports/ab_a/A03/A03_INDEPENDENT_REVIEW.md
- .runtime/ab_a_native_env/reports/ab_a/A03/MOTION_SUMMARY_FULL.json
- .runtime/ab_a_native_env/reports/ab_a/A04/formal_002/A04_REPORT.md
- .runtime/ab_a_native_env/reports/ab_a/A04/A04_CLOSEOUT_001.json
- .runtime/ab_a_native_env/reports/ab_a/A04/A04_NEXT_DIRECTION_MEMO_001.md
- reports/ab_shared/novelty/NOVELTY_MATRIX.md
- plans/20261107_ab_research_v1/shared/COORDINATION.md

不得用 .ops/PROJECT.md 的旧历史快照覆盖上述 final closeout。

## 2. 状态机

状态只能沿此顺序推进：

PLANNED → EVIDENCE_LOCKED → NOVELTY_REVIEWED → MECHANISM_AUDITED → VALUE_CONTRACT_DRAFTED → INPUTS_PINNED → CODE_QUALIFIED → RESOURCE_BOUND → FROZEN → RUNNING → RAW_VERIFIED → SCIENCE_PASS / SCIENCE_FAIL / INCONCLUSIVE → PAPER_READY

规则：

- 未到 EVIDENCE_LOCKED，不读 A04 之外的 outcome 选择性样本；
- 未到 NOVELTY_REVIEWED，不提出“新方法”主张；
- 未到 CODE_QUALIFIED，不做任何 native query/control；
- 未到 RESOURCE_BOUND，不申请 GPU/teacher/仿真；
- FROZEN 后禁止修改 cut、root、head、query clock、success predicate、action envelope、split、seed 和统计规则；
- PARTIAL 不是 FAIL，也不是 PASS；必须保存完整 partial receipt 和剩余 planned rows；
- 所有 UNKNOWN、INVALID_INITIAL、PARENT_SUCCESS、ENVELOPE_REFUSAL、TIMEOUT 单独分类，不自动转成 success/failure。

## 3. A0 只读证据锁任务

### 输入白名单

只读上述证据、当前 v1 计划包、A03/A04 archive manifest 和项目版本 hash。不要扫描全工作树来寻找“更好看的结果”。

### 输出

在新目录下生成：

- reports/ab_a_next/evidence_lock/CURRENT_STATUS.md
- reports/ab_a_next/evidence_lock/EVIDENCE_LEDGER.csv
- reports/ab_a_next/evidence_lock/NAMESPACE_BOUNDARY.md
- reports/ab_a_next/evidence_lock/ARCHIVE_HASHES.json
- reports/ab_a_next/evidence_lock/CLAIM_MATRIX.json
- reports/ab_a_next/evidence_lock/VERIFICATION.json

CLAIM_MATRIX 至少包含 claim、supporting_artifacts、not_supported_by、unit_of_analysis、independence_warning、status。

## 4. A1 机制审计：不重新采集

从已接受 journals 提取 root-cluster 记录。审计必须在任何新合同冻结前完成，且不得使用最终 outcome 选择样本。

必须输出以下字段：

- first_divergence_control；
- old/new/continue/replace 的实际 arm 语义；
- action norm、direction、angle、late-target range；
- plan age、query interval、chunk truncation、forced choice；
- envelope violation、parent success、termination reason；
- 可部署视觉/关节特征与仿真真值分栏；
- root_id、head_id、cut_phase、source_contract；
- missingness reason 和 archive member hash。

统计约束：

- root 是聚类单位；同 root 的两 cut 不是独立；
- A04 的 4 non-ties 不是 n=4 独立效应样本；
- control 7 与 65 必须分 strata，不合并成单一 plan-age 变量；
- 可报告描述性 Wilson/bootstrap 区间，但不得称预注册显著性检验；
- 如果 feature 依赖 outcome-derived selection，标记 POST_HOC_ONLY。

输出：MECHANISM_AUDIT.csv、MECHANISM_AUDIT.md、FEATURE_AVAILABILITY.json、COUNTEREXPLANATION_TABLE.md、VERIFICATION.json。

## 5. A2 新 full-prefix value contract 草案

只有 A1 形成明确、可证伪的变量后才生成草案，状态必须是 DRAFT / execution_enabled=false。

### 5.1 固定四分支

同一 restored state、同一 observation window、同一 active plan、同一 RNG、同一 absolute query clock：

1. COMPLETE_OLD_TAIL；
2. COMPLETE_NEW_PREFIX；
3. NEW_FIRST_ACTION_ONLY；
4. NOOP_OR_PREVIOUS_ACTION（只有 native envelope 和原接口允许时）。

分支 1/2 是主估计量；3/4 只用于机制区分。后续 continuation policy、deadline、success predicate、initial-success exclusion、horizon 和 action envelope 必须相同。完整 new prefix 不能被缩短成“只跑第一步”来替代。

### 5.2 选择和分层

- cuts 在查看 outcome 前冻结；
- phase/plan-age 作为 strata，不事后挑 7/65；
- 每个 root 只进一个预注册 phase，或在分析中显式 cluster；
- roots 新建且排除 A03/A04、B、ACT 共享池及任何用于模型选择的状态；
- root selection、head、query order、seed、max controls、budget 和 STOP/resume 写入 contract。

### 5.3 主终点和统计

主终点：完整任务成功差 Δ_full = Y_COMPLETE_NEW_PREFIX − Y_COMPLETE_OLD_TAIL。

次终点：first-action difference、action magnitude/direction、time-to-success、position/orientation threshold、query count、envelope refusal、valid/invalid/missing/timeout。

分析：root-cluster paired randomization 或 cluster bootstrap；先做 power simulation，再决定 roots。不能将多分支、多 cut、多窗口扔进普通独立二项检验。zero predictor 和简单 same-library ranking 必须预先注册。

### 5.4 进入 predictor 的门

只在出现足够 non-zero labels、跨 root 变化、train/validation/held-out 分区后，才训练两个 seed 的 value predictor。validation 必须超过 zero predictor；held-out 不能由 single root 或 single head 驱动。否则状态是 INCONCLUSIVE 或 ROUTE_CLOSED，不训练 gate。

## 6. 资格、资源和执行前验收

CODE_QUALIFIED 必须包括：

- state restore fingerprint exact match；
- observation adjacency、native control、action scaling、horizon 和 success predicate 等价；
- policy RNG 与 shadow RNG 分离；
- new prefix 与 old tail lane alignment 单元测试；
- envelope/refusal/parent success/STOP-resume fixture；
- full-prefix 不被 runner 截成 single-action；
- ledger 可逐行复算 controls、physics steps、queries、wall/active time。

RESOURCE_BOUND 必须记录：GPU/CPU identity、teacher/model bytes、quota、disk、archive destination、active/lease cap、成本上限和 fail charge。没有 measured budget，不得从 A03/A04 旧 wall time 外推可完成新矩阵。

## 7. 失败处理和停止条件

立刻 STOP：state identity 不一致、future leakage、truth/privileged field、random stream 互相污染、branch action 不对齐、envelope 语义改变、outcome-driven cut、旧合同热改、root 泄漏、unknown 静默删除。

科学 STOP：full-prefix 没有 non-zero variation；held-out 不优于 zero predictor；gain 被 query count、动作尺度、smoothing、RDE/PACE 解释；候选只在一个 head/root/query schedule 有效；先例已覆盖相同 estimand。

STOP 后仍需生成 FINAL_RECEIPT、COST_REPORT、LIMITATIONS 和 raw/compact evidence index。不得自动重试、加 seed、换 split 或扩大 roots。

## 8. 论文交付准入

只有 SCIENCE_PASS 且完成独立确认，才可生成 PAPER_READY。论文主表必须保留 all planned/attempted/valid/invalid/unknown/missing/timeout/refusal；结论限定于实际测试的 head、root、task 和 schedule。

若科学门未通过，生成 evidence-limited/negative result manuscript，不生成“method improves closed-loop success”摘要。

