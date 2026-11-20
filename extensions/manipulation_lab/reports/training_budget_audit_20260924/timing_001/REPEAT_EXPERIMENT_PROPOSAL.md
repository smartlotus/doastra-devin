# 新的同预算采样对照提案（C1，尚未冻结或发车）

日期：2026-09-24。依据 [工程微预演](MICROPROFILE_ANALYSIS.md)与[历史时间对账](TIMING_RECONCILIATION.json)。本文件供选择新协议；**不修改旧 `sampling_20260924_002`，不授权或自动启动 500 步实验**。

## 1. 已解决与仍未知

预算 v2 的保存、暂停、活跃/墙钟账本和超额状态在两个新 20-update GPU arm 上完成工程验收：各约 5.3 活跃秒，整段 58.578 墙钟秒，checkpoint/trace/身份全部有效，初始 174 个模型 tensor 相同。该结果没有采样效果推理，也没有覆盖历史 balanced 在 step 200→249 的 181.610 秒异常区间。上一轮 balanced 249/500、323.890/300 秒的性能原因仍未知。

因此，不能凭 20 步平均耗时宣称新 500/300 一定能完成，也不能把更快的这次窗口解释为 motion-balanced 更高效。新配置将统一使用 v2 预算合同和最后完整 checkpoint，超额即 `BUDGET_OVERRUN`、无效果比较。两种方案都从全新的相同随机初始化开始，不能借用旧 uniform500。

## 2. 供选择的两种新协议

| 方案 | 两臂共同更新数与活跃上限 | 总上限 | 回答的问题与代价 |
|---|---|---|---|
| A：保留原时间上限 | 各 **200 updates / 300 秒** | 400 updates / 600 活跃秒 | 有界低预算开发对照。旧 balanced 的 step-200 checkpoint 曾在 134.968 秒进入保存，提供一条可行性观察；任何新窗口仍可能变慢。它不能回答原定 500 更新的效果，拟合门可能因曝光不足而不可通过。 |
| B：保留原 500 更新目标 | 各 **500 updates / 600 秒** | 1,000 updates / 1,200 活跃秒 | 当前 `development_only` TrainSpec 允许的最长单臂上限。旧 uniform500 用 244.843 秒，旧 balanced249 已用 323.890 秒；若历史后段延迟持续，600 秒仍可能不够。成本上限翻倍，仍只是一条示范的小集开发检验。 |

两方案均保留相同 batch、模型、动作执行、训练数据、训练统计量和两臂独立 sampler RNG；checkpoint 间隔恢复为 100 更新并在两个 arm 中一致。20-update 工程微预演每 10 更新保存一次，其保存频率不同，不能直接外推 500 步的总耗时。新的 per-arm 收尾余量包含在上表上限内，不能在到期后追加。

若用户主要关心原 500-update 问题，B 是相应的有界候选，但**600 秒是硬停止上限，不是完成保证或已获准预算**。若用户不接受再次得到 partial 的风险，先另立一个长时段性能诊断协议以定位 step-200 后的异常；它不是给旧 balanced 补跑，也不产出采样收益指标。本提案不自行启动该诊断。

## 3. 两方案共同冻结项

- 使用现有 `cube_place_cohort_a` bundle：64 条单来源 episode，train/validation/test 为 40/12/12。主训练 subset 固定为 train episode `078b9f6ad66e1d92a7bc` 的 88 帧和已登记的 17 个 M 起点；动作/统计量/bundle/subset SHA 在启动前复核。test 数组不打开。
- 候选新 seed：模型 `87201`、sampler `87202`、顺序 `87203`。截至本提案，支线 9 份训练 manifest、相关 configs/plans/reports 文本及 bundle 示范 seed 未见冲突；它们只是候选，正式冻结前再次审计并固定随机顺序。
- 两臂除 `sampling_mode`（uniform 对 motion-balanced）外，TrainSpec、模型初始化、预算版本、设备、checkpoint/validation、归一化与评价集合完全一致。新 run 名、代码/runtime SHA、配置 SHA、初始参数 digest、源归档、账本和逐更新采样轨迹在首次优化前冻结。
- 保留原主指标 H、dx/dy 移动行、天然 88 帧全部合法起点与 offset 0–3、346 个合法组合、raw 主/clip 辅助、phase/axis 面板、两道既定拟合和增益门。均不因旧超时或新短预演而调低。
- 比较器先验证每臂目标更新数、预算合规、最终 checkpoint、完整 trace、相同初始模型和总预算；任一不合格则 `metrics/gates=null`，不进入预测。按同一 run 的 STOP 边界暂停，恢复只在原 identity 与剩余预算允许时执行。
- 对照是开发性机制检验，不能用最终 validation L1 或单示范 H 替代新的闭环 CubePlace 成功率。只有两臂完整且候选过原离线门时，才按[原执行计划](../../../plans/20260923_sampling_execution/NEXT_EXECUTION_PLAN.md)另行考虑最多四次开发闭环。

## 4. 冻结与操作门

本提案不创建两臂效果 run 或新的启动 BAT。选择 A/B（或明确批准先做长时段诊断）后，执行方才生成新的 `EXPERIMENT_SPEC.json`、两配置、seed audit、冻结的比较器哈希、阶段预算估算与**供用户一键启动的 BAT**。当前 [Start_Budget_Microprofile.bat](../../../Start_Budget_Microprofile.bat) 绑定的工程微预演身份已用过，重复点击会拒绝覆盖；它不是新效果实验入口。

新 BAT 必须先通过支线 STOP/锁、GPU、代码/runtime、dataset/subset、fresh seed 与新 run 路径门，串行运行两臂，允许安全暂停并保留不完整结果；不得检查或控制 N9，不借用另一 arm 的剩余预算。用户点击新 BAT 才发车，当前文档不自动启动。

完成后立即做完整性/采样频率/自然评价分析，并按[CubePlace 独立研究路线](../../../plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md)的 C2 决策表推进；无论效果正负，都不能跳过 home 任务能力门直接复制 PushT 的空间大矩阵。
