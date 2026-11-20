# B 线科研 playbook：恢复监督与闭环行为机制

## 1. 长期问题

B 线关注学生模型在 SO100/PushT
类操作任务中的视觉/状态理解、动作执行和恢复能力。研究目标不是只降低离线
action MAE，而是识别：

-   学生在哪个闭环阶段失去有效行为；
-   恢复监督是否改变学生在真实执行状态上的行为；
-   恢复能力是否能保持到完整任务终点；
-   局部纠正是否能发展为可泛化的恢复机制。

## 2. B02b 已建立的证据

匹配恢复监督拟合：

-   两个 seed，使用相同原始 BASE heads 和 historical retention
    schedules；
-   每个 endpoint 额外 500 updates，合计 2,000 updates、32,000 label
    presentations；
-   四个暴露 student cuts 的 action MAE 分别下降 26.02% 和 29.17%；
-   350 个 teacher-followed windows 的 MAE 分别下降 9.05% 和 11.17%；
-   223 个 historical diagnostic windows 的变化为 +0.19% 和
    -0.59%，均在预设 5% bound 内；
-   没有 encoder、teacher、policy 或 physics calls。

这证明恢复监督在这些暴露监督窗口上改善了拟合，不证明学生闭环学会恢复。

正式 native matrix：

  Seed          Historical   Recovery   Rescue   Loss   Paired net
  ----------- ------------ ---------- -------- ------ ------------
  954111001            3/8        3/8        1      1            0
  954111002            3/8        4/8        1      0           +1

预注册结论：`NO_TWO_SEED_MATCHED_RECOVERY_GAIN`。固定匹配恢复配方关闭。两个
seed 的结果不满足 both-seeds-positive gate。不能把第二个 seed 的 +1
写成总体方法收益。

## 3. 关键行为证据

-   Recovery arm 有 10/16 cells 曾进入 position band，historical 为
    6/16。
-   三个 recovery timeouts 在不同 control 达到 position/yaw
    两个阈值，却未同时保持到成功。
-   选中的三个 near-miss roots 为 r06、r07、r08，对应最后 pre-entry H6
    boundaries 126、132、156。
-   这些是从已知 outcome 选择的开发案例，不能当作 held-out evaluation。
-   contact/pose 只在 control boundary 观察；没有 between-substep
    force/collision 证据。
-   collection regime、teacher sampler 和 state coverage
    同时变化，不能把历史/恢复对比写成纯 architecture-only causal
    effect。

## 4. 同状态资格与当前状态冲突

`near_goal_state_qualification/REPORT_001.md` 报告 Kaggle
`145306419 v1`：

-   重建并恢复三个选定历史；
-   414 个原始 controls；
-   三个 reset comparisons；
-   原始 observation/integration identities 匹配；
-   每个状态保存到 NPZ、重新加载并 restore；
-   failing seed 在 restored input 上 bitwise reproduce 原始 H6
    proposal；
-   sibling seed 的平均 per-lane action difference 分别为
    1.707、2.617、3.568 mm；
-   没有执行 intervention control 或 optimizer update。

`VERIFICATION_002.json` 的状态是
`NEAR_GOAL_SOURCE_AND_COMPARISON_CHECKS_PASS`。

但 `.ops/PROJECT.md` 和 `OPS_HANDOFF_048.json`
仍将资格任务列为运行/下一步。接手者必须核对精确 provider status、Drive
archive full-byte readback 和最终
audit，确认已关闭后才可接续。不能只凭报告正文推断 provider 已完成。

## 5. 候选的最小机制实验

已有 `near_goal_intervention/PLAN_001.md` 描述一个同状态、单动作块比较：

-   `ORIGINAL`：从 exact restored state 执行 failing head 自己的
    block，之后继续 failing head；
-   `SIBLING_BLOCK`：从同一状态执行 sibling recovery head 的六个
    actions，然后在真实相邻 RGB/joint history 和 empty queue 下交回
    failing head；
-   absolute deadline 固定为 control 1,000；
-   primary endpoint 是 simultaneous native 15 mm position 与 5 degree
    yaw success；
-   报告 cut 后首次 position/yaw band entry 和 exit；
-   对照 ORIGINAL suffix 与原始 archived
    control、observation、integration、query 和 terminal records；
-   两个 cut-query vectors 必须在首个 intervention control 前匹配；
-   计划上限：5,172 controls、258,600 substeps、6 restores、0 resets、0
    teacher calls、0 optimizer updates、2,100 active seconds、2,160
    lease seconds、32 MiB archive。

解释边界：

-   至少一个 sibling-block rescue 且 ORIGINAL suffix parity
    完整，只能支持这三个已打开案例中的局部 corrective-action effect。
-   零 rescue 则关闭该 one-block sibling correction recipe。
-   技术 mismatch 使对应因果比较 unavailable，应在对应门停止。
-   不做 block length search、不换 checkpoint、不调阈值、不加
    root、不训练。
-   此计划不是自动发车授权；按当前 user authority、owner、冻结合同和
    STOP 状态决定是否执行。

## 6. B 线下一阶段应回答什么

在上述诊断通过后，仍需分层回答：

1.  **局部可控性**：替换一个短动作块能否改变已知失败轨迹？
2.  **机制可重复性**：该效应是否在未参与机制选择的独立 roots 上重复？
3.  **学生能力**：恢复能力是否由学生自身策略完成，而非外部
    teacher/privileged state？
4.  **泛化**：新初态、不同状态分布或第二任务是否保留收益？
5.  **方法贡献**：相对最接近的恢复/行为克隆/状态重置基线，新增机制是什么？

不得从第 1 项直接跳到第 4 或第 5 项。

## 7. B 线报告必须分开

-   offline action fit；
-   teacher-followed supervision；
-   student-visited state supervision；
-   native closed-loop success；
-   near-goal entry/retention；
-   local intervention effect；
-   independent generalization；
-   second-task transfer；
-   paper-ready method contribution。

任何一个层次的改善都不能自动替代下一层证据。
