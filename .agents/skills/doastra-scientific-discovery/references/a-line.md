# A 线科研 playbook：序列承诺与完整任务价值

## 1. 科学问题

当前 A2 的核心问题：

> Does complete new-prefix commitment change full-task outcomes beyond
> the old-tail and first-action-only arms, with useful root-level
> variation?

中文表述：在相同 cut state、相同 observation/RNG identity
和固定任务协议下，完整执行新动作前缀，相比继续执行旧动作尾部或只替换第一个动作，是否改变完整任务结果，并产生可解释的
root-level variation？

这是一个可检验的候选问题，不是已经成立的方法主张。

## 2. 历史证据和边界

A1 已完成有界历史审计：288 个 A03 episodes、32 个 A04 slots、60 份可用
branch journals、667 个 archive members。历史描述显示 A03
的目标增量较小且经常反向；A04 发生了 first-action change，但没有 learned
held-out signal。

这些结果没有单独隔离 plan adoption 与 magnitude、smoothing、delayed
observation、contact 或其他因素。独立审查将"完整序列承诺 + same-cut
paired full-task supervision"保留为
`DISTINCT_TESTABLE_CANDIDATE`，不是新方法有效性或穷尽性新颖性结论。

保留以下边界：

-   不恢复旧 A04/A05--A07 已关闭配方。
-   原 broad historical-physical-separation claim 仍 disabled。
-   G03/G04 的 observer/model/camera witness
    缺口不能通过后来环境重建来补成历史物理排除证明。
-   保留 ACT 两个 UNKNOWN exclusions 和原有 root/seed reservations。
-   A3/A4 只能按预先声明的 label-support gates 条件晋级。

## 3. 竞争性解释

至少比较以下解释，并按 A2 原合同确定哪些实际可检验：

-   **H1：剩余序列效应。** 新 prefix 的多个后续 lanes 共同改变 full-task
    outcome；预测 COMPLETE_NEW_PREFIX 优于 NEW_FIRST_ACTION_ONLY。
-   **H2：首动作效应。** 主要收益来自第一个新动作；预测
    NEW_FIRST_ACTION_ONLY 与 COMPLETE_NEW_PREFIX 接近。
-   **H3：旧尾延续足够。** 新 prefix 没有额外价值；预测
    COMPLETE_OLD_TAIL 与新 prefix 的完整任务结果差异小。
-   **H4：表面差异由简单变量解释。**
    初始增量幅度、方向分歧、smoothness、contact 或 cut phase/age
    解释结果；新序列并未带来独立机制。

必须事前说明每种解释对应的预测、关键对照和会推翻它的结果。

## 4. 主要实验臂

原协议中的主要三臂：

  Arm                     第一个 offset   剩余合法 lanes   其余 lanes
  ----------------------- --------------- ---------------- -----------------------
  COMPLETE_OLD_TAIL       旧 tail         旧 tail          固定短臂 fill
  COMPLETE_NEW_PREFIX     新 prefix       新 prefix        新 prefix
  NEW_FIRST_ACTION_ONLY   新 prefix       旧 tail          与协议相同的固定 fill

NOOP_OR_PREVIOUS_ACTION 是条件性第四臂；绝对目标 API 不能假定
no-op，必须先通过 native qualification。若 remaining length `m=1`，FIRST
与 NEW 等价，该层只能作诊断；主要 multi-lane eligibility 需要
`m>=3`。不得通过 outcome-driven exclusion 改变样本。

所有 arm 应在原协议固定的共同 cut 和 query clock 下比较。未来未执行 lane
不应被提前用来排除样本；只在动作即将执行时按冻结规则检查合法性。

## 5. 统计和实验单位

-   主要单位是 prospectively screened physical root。
-   同一个 root 上的多个 heads、arms、branches 是配对/重复观测，不是独立
    root。
-   报告每个 root 的全部 arms、两头结果、早期成功/拒绝/timeout 和缺失。
-   保留八个原始 strata、seed、root ancestry、顺序和排除规则。
-   不将 32 个 roots、64 个 head outcomes 或更多 branch endpoints
    混为一个独立样本数。
-   报告 root-level variation；不能仅凭 pooled mean 证明每个 root
    或每个任务都受益。
-   对 phase、age、root cluster 和标签支持分别分析，不能将旧 phase/age
    confounding 解释为因果效应。

## 6. 当前 A2 冻结设计

2026-11-16 快照：

-   32 个前瞻筛选 roots；
-   两个固定 heads；
-   三个 mandatory arms；
-   原始八个 strata；
-   八个四-root shards；
-   总 session ceiling 13,920 秒；
-   s01--s08 run IDs 和 bindings 已登记在
    `A2_SCOPED_PILOT_FREEZE_001.json`；
-   每个 shard 在新 policy calls 前重新核验已接受的 full-horizon native
    success/timeout journals；
-   `automatic_replay=false`。

执行时必须核对当前 provider run/version、freeze binding、source
hash、archive acceptance 和独立审计。项目快照曾记录 Kaggle
`145307781 v1` / s01 RUNNING，但 proposal/readiness
文件仍有未提交/旧草案状态，属于必须解决的状态冲突。不要再次 Save
或重复提交来"修复"状态不清。

## 7. A 线结果解释门槛

只有以下证据齐全，才可对 A2 做正式科学解释：

1.  八个冻结 shards 的精确 provider version、原始结果和完整 archive
    均能对齐。
2.  原始 run journal、root identities、arm assignment 和 seed
    顺序通过独立审计。
3.  全部预注册 roots、无效单元、拒绝、早期成功和缺失都进入分母/报告。
4.  统计单位正确，按 root 配对，报告效应量与区间。
5.  对 NEW vs FIRST 的差异进行解释，同时分析 NEW vs OLD。
6.  检查 label support 和 predictor 是否真正超过 zero/ranking/simple
    controls。
7.  分离"动作序列改变了行为""标签可预测""完整任务收益"和"新颖性"四种不同结论。

## 8. 不能作出的主张

在独立确认之前，不得宣称：

-   完整新序列已被证明优于首动作替换；
-   序列承诺机制已被因果隔离；
-   历史物理状态已被完整去重；
-   A3/A4 已满足晋级条件；
-   小型 scoped pilot 已证明可泛化的新方法。

A2 pilot
的正结果首先是开发证据。下一步应由预注册门槛决定是补充独立样本、调整机制假设、推进
A3/A4，还是关闭当前配方。
