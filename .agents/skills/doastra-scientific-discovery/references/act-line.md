# ACT 证据边界与复用规则

## 当前结果

ACT 原始合同包含 384 个 units。最终 accepted ledger：

-   382 accepted；
-   2 个原始 UNKNOWN；
-   0 个已知 unexecuted；
-   151 SUCCESS；
-   231 FAILURE。

所有 384 个原始合同位置都保留在最终结果表中。两条 UNKNOWN
没有被重放或替换。

## 统计解释

由于两个 UNKNOWN，registered confirmation unavailable。当前结果只能作
descriptive report，不得生成确认性区间或假设检验结论。

主要统计单位是原合同中的 root。训练 seed 的结论仅条件于注册的两个
seeds，不可扩展为总体 training-seed uncertainty。

原始 success rule 是 first pose reach，`dxy <= 15 mm` 且
`yaw <= 5°`；不等同于持续十个控制的稳定放置。不要将 pose-reaching
success 写成 sustained placement。

## 证据限制

-   七个历史 accepted episodes 没有保留 trajectories；原始 outcomes
    和可用 counters 保留，但不能重建这些 episodes 的行为机制。
-   缺失 counters 必须保持缺失，不得从 serving prefix 推估。
-   2 个 UNKNOWN 和历史缺失轨迹必须在论文中保持明确。
-   不得把 ACT descriptive comparison 当成独立新方法或因果机制证明。

## 禁止事项

-   不重启或重发已完成的 ACT runs。
-   不为了填满 384 个有效结果而重放 UNKNOWN。
-   不将 ACT 队列完成等同于长期泛化目标完成。
-   不把 ACT 与 A/B 的实验单位、数据 lineage 或 owner 混用。

## 可复用价值

ACT 可以作为已完成的模型比较基准和论文证据来源。若 A/B 研究引用
ACT，必须说明任务、模型、数据、成功定义和统计单位的差异；不能直接把 ACT
的成功率当作 A/B 的对照结果。
