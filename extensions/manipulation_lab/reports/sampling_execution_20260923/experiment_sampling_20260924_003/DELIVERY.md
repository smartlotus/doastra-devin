# CubePlace C1/C2：新 500 步采样对照交付

日期：2026-09-24。状态：**两臂训练和离线比较完成；增益门通过，拟合门未通过；开发闭环跳过**。本轮只使用 `manipulation_lab` 资源作用域，没有查询或修改 N9。旧 `sampling_20260924_002` 的 500 对 249 不完整结果与原 0/20 闭环结果均保留。

## 冻结身份与实际运行

用户明确要求启动新的 500 步对照。实验在 [EXPERIMENT_SPEC.json](EXPERIMENT_SPEC.json) 中冻结：新模型 seed 87201、采样 seed 87202、顺序 seed 87203；同一随机初始化、同一 88 帧 train episode、同一模型/优化器/归一化/500 更新/600 活跃秒上限，唯一训练干预是 `sampling_mode`。资源门在每臂启动前针对支线通过；两臂串行运行。原始训练规范 SHA256 为 `d34bf9b3a3a6e2e67373f76bef08717580d56ca2e85ef932223778480a81b251`；种子审计见 [SEED_AUDIT.json](SEED_AUDIT.json)。训练代码身份、运行时、dataset/subset、初始模型 digest、checkpoint、预算账本及完整采样轨迹经比较器核验。

| Arm | 更新 | 活跃/墙钟秒 | 初始→最终验证 L1 | M 起点/抽样总数 |
|---|---:|---:|---:|---:|
| uniform | 500/500 | 24.750 / 43.795 | 1.28879 → 0.47960 | 402/2000 |
| motion-balanced | 500/500 | 24.922 / 44.005 | 1.28879 → 0.45865 | 1208/2000 |

两臂均为 `COMPLETE`，无预算超额；合计 1000 更新、49.672 活跃秒，低于冻结的 1200 秒总上限。采样频率分别为 20.1% 和 60.4%，其理论 M 成员概率分别是 19.318% 和 59.659%。这些频率只证明实际抽样分布符合机制方向，不是模型效果指标。训练验证 L1 也不是闭环成功率。

可提交的小型运行凭据、原始报告和轨迹副本位于 [uniform_receipts](uniform_receipts/) 与 [motion_balanced_receipts](motion_balanced_receipts/)；逐文件 SHA、模型 checkpoint 与源码归档的本地路径/哈希见 [RUN_STATUS.json](RUN_STATUS.json)。约 145 MB/臂的 `state.pt` 和约 0.98 MB/臂的 `source.zip` 留在 `.runtime/training/sampling_20260924_003_{uniform,balanced}`，未纳入 Git。恢复/复核必须使用这些精确 run 路径，不能以旧实验模型代替。

## 比较器修复记录

第一次比较通过了两臂身份、预算、轨迹和预测计算，但写 `PREDICTIONS.csv` 时，预测行的 `is_pad` 未包含在 CSV 表头，因而报错。[comparison_001/FAILURE.json](comparison_001/FAILURE.json) 和它的部分 CSV 保留。只修复 CSV 导出字段，不改变模型、评价数据、指标公式或门槛。原冻结规范不回写；[EXPERIMENT_SPEC_COMPARISON_R1.json](EXPERIMENT_SPEC_COMPARISON_R1.json) 记录原规范 SHA、失败路径和新比较器 SHA。修复后的完整结果在 [comparison_002/SAMPLING_COMPARISON.json](comparison_002/SAMPLING_COMPARISON.json)，逐预测与分阶段原始表分别在同目录的 `PREDICTIONS.csv`、`PHASE_AXIS.csv`。新比较规范 SHA256 为 `b3329f123d73c1cbcee059ac664ca743ee674d27ee18577f4d871324be097abf`。

## 固定离线指标与门

自然 88 帧起点、offset 0–3，共 346 个有效组合；它们来自**同一条示范**，不能当成 346 个独立样本。未打开 test 样本。raw 动作为主，clip 为辅助。

| 指标 | uniform | motion-balanced | 预定判定 |
|---|---:|---:|---|
| 水平综合 H | 0.99311 | 0.62893 | balanced 改善约 36.7%，增益门通过 |
| dx 运动行归一化误差 R | 0.99508 | 0.98353 | balanced 未达 ≤0.5 |
| dy 运动行归一化误差 R | 0.99114 | 0.27433 | balanced 达到 ≤0.5 |
| dx 预测 P95−P05 | 0.00260 | 0.01365 | balanced 未达 >0.05 |
| dy 预测 P95−P05 | 0.00915 | 0.97036 | balanced 达到 >0.05 |

dx 运动行只有 7 个组合（approach 3、transport 4）；dy 有 50 个。dy 的改善主要出现在 transport，逐阶段原始值见 `comparison_002/PHASE_AXIS.csv`。额外的[探索性 C3 入口诊断](C3_ENTRY_DIAGNOSTIC.json)表明，balanced 在这些 dx 行的平均预测绝对幅度仅 0.0142，目标为 0.8602；dy 则为预测 0.7162、目标 0.9499。两轴符号均与本条示范目标相同，但这不构成独立方向准确率证据。预定门一要求 **dx 与 dy 同时**达到拟合误差和预测幅度标准，实际 `fit_signal_pass=false`；门二 `intervention_gain=true`。所以不能把 H 的改善写成“小集水平动作已拟合”，更不能推断学生会抓取、放置或泛化。

## C2 决策与下一步

两臂均未满足完整的水平拟合门，按 [CubePlace 独立研究路线](../../../plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md) 的 C2 决策表，结束本轮单示范采样充分性检验。原执行计划规定短闭环必须先通过两道离线门，因此本轮 **0 次开发 reset，状态 skipped**；不打开空间矩阵，也不重新调 M、概率或阈值来追求通过。

下一项 C3 入口是**基础 home 能力与水平动作的竞争假设诊断**。现有 [diag_002/HYPOTHESIS.md](../../learning_repair_20260923/diag_002/HYPOTHESIS.md) 已记录两种解释：水平运动标签稀少，以及学生输入缺少专家累积的 Cartesian command target。本轮在放大 M 成员比例后，dy 有改善而 dx 仍接近零动作误差；单条示范、7 个 dx 运动组合无法把这两种解释分开。先用现有 train/validation 轨迹与两个新 checkpoint，固定受试帧、输入扰动和行动方向/幅度指标，核查 dx 的条件敏感性及标签与实测末端/隐含 command 的关系；输出按 episode、阶段和动作轴分层，不使用 test，也不改变当前模型/数据合同。然后只选一个可证伪的观测或任务学习改动，另立数据/训练身份和 home 闭环预算。C3 的出口仍须由实际 home reset 的抓取→抬升→放稳原始轨迹与预先冻结的成功门决定。

本轮完成的是工程执行和固定单示范离线诊断。学生闭环能力、空间泛化、跨任务方法效果均未得到新证据。历史 0/20 仍是现有闭环事实。
