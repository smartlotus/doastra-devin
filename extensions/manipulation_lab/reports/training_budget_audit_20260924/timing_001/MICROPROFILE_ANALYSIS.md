# 工程微预演 `budget_microprofile_20260924_001` 分析

日期：2026-09-24。用途：训练预算 v2 的阶段计时与退出验收。原始结果为 [MICROPROFILE.json](MICROPROFILE.json)，独立复核为 [MICROPROFILE_VALIDATION.json](MICROPROFILE_VALIDATION.json)。**没有运行采样效果推理、闭环 rollout 或正式 500 步对照。**

| 指标 | uniform | motion-balanced |
|---|---:|---:|
| 更新、状态 | 20/20，COMPLETE | 20/20，COMPLETE |
| 活跃时间 / 单臂上限 | 5.343 / 60 秒 | 5.250 / 60 秒 |
| 进程墙钟 | 26.786 秒 | 27.497 秒 |
| 模型与优化器构造 | 0.938 秒 | 0.906 秒 |
| 初始验证 | 0.844 秒 | 0.703 秒 |
| host-observed forward/backward/optimizer 合计 | 1.470 秒 | 1.561 秒 |
| batch 构造 | 0.094 秒 | 0.189 秒 |
| checkpoint 状态序列化与提交 | 1.406 秒 | 1.328 秒 |
| 最终验证 | 0.375 秒 | 0.343 秒 |
| 原始抽样数；motion 分支 | 80；0 | 80；41 |
| M 成员起点数 | 18/80 | 49/80 |

两臂合计活跃 10.593 秒，监督器整段墙钟 58.578/180 秒；无 STOP、超额或账本异常。两个最终 step-20 checkpoint 的 receipt、源归档、trace 和训练 identity 均通过。CPU 复核 step-0 checkpoint：174 个模型 tensor 逐项相同，初始参数 digest 同为 `ad7036f795fd1b9488eb385933a2394c85422153e32c71e14fadd39f83a9309f`；除 `sampling_mode` 外 TrainSpec、统计量相同，两个优化器 state 均为空。

这些计时覆盖 20 次更新和每 10 次一次的工程 checkpoint。`sample_selection` 汇总为 0.0 秒，受当前计时分辨率限制，不能解释为采样完全没有成本。host-observed 分阶段时长也不是单独同步的 CUDA kernel 时长。验证 L1 的两个终值只是短程描述，不能用它们推断采样收益、夹取能力或泛化。

历史 `experiment_sampling_20260924_002` 的 uniform 500 次用了 244.843 活跃秒，balanced 在 249 次已报告 323.890 秒。其 step 200→249 检查点间隔增加 181.610 秒；本次 20 次更新没有覆盖这一长时段，**没有复现或解释该异常**。历史进程创建到 manifest 的墙钟间隔约 50/112 秒，本次两臂墙钟减活跃时间约 21.443/22.247 秒，也显示冷启动/身份准备受运行窗口影响。不能仅把 5.250 秒除以 20 再外推为可信的 500 步时间或把差异归因于 sampler。

工程结论限于：在这一次空闲 GPU 窗口、相同模型/数据形状及 20 更新范围内，v2 预算、保存、观测和监督器完成了预设短预演。下一步是 [新的同预算对照提案](REPEAT_EXPERIMENT_PROPOSAL.md)；正式效果发车仍需另行冻结并由用户启动。
