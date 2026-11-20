# C3 有界离线判别：完成

日期：2026-09-24。只对 CubePlace 支线原有 train/validation 示范做 CPU 教师帧推理与轨迹审计；无 optimizer、渲染、闭环 reset 或 N9 状态访问。使用两组新的 500 步 checkpoint，分别对全部 40 条 train（3552 帧）与 12 条 validation（1061 帧）运行现有 `diagnose_policy_20260923.py`。新目录保留各臂 `CONTRACT_AUDIT.json`、`TEACHER_DIAGNOSTICS.json`、逐 episode/阶段/offset/预测原始表。程序核对 checkpoint 与数据来源 SHA、train-only 统计量及对应源轨迹；test 样本没有用于推理或指标。

| arm / 分区 | dx 运动行 | dx 预测幅度/目标 | dx 运动 MAE | dy 运动行 | dy 预测幅度/目标 | dy 运动 MAE |
|---|---:|---:|---:|---:|---:|---:|
| uniform / train | 154 | 0.57% | 0.8221 | 553 | 0.63% | 0.9446 |
| balanced / train | 154 | 1.72% | 0.8145 | 553 | 56.22% | 0.4161 |
| uniform / validation | 47 | 0.54% | 0.8515 | 164 | 0.59% | 0.9516 |
| balanced / validation | 47 | 1.64% | 0.8448 | 164 | 52.97% | 0.4501 |

train 原始水平运动帧占比 dx 4.34%、dy 15.57%。balanced 的 dy 改善跨 train/validation 存在，而 dx 仍接近零幅度；旧 ACT3000 的 dx 也弱。输入扰动诊断显示 balanced 对状态及两路 RGB 有非零反应，但 dx 反应仍小，不能证明视觉或命令目标被正确理解。重建专家 command target 与实测末端的偏差在 train 的 x 均值约 1.96 mm、transport y 均值约 4.83 mm；它是竞争解释，不能从此确定为 dx 失败根因。

[C3_OFFLINE_SUMMARY.json](C3_OFFLINE_SUMMARY.json)绑定各原始输出和 checkpoint 哈希，并把本轮决策标记为**见结果后的工程分流，不是预注册效果门**。选定下一项可证伪的开发干预是独立专家队列中的 x 位移覆盖。新 source 使用未在本轮 smoke 中选择过的 20 个 seed，正负 x 位移各 30 mm，目标 y 按原 reset 抽样；学生观测仍只有 RGB 与本体状态，不输入目标真值或专家阶段。它属于新的数据队列/任务分布开发试点；与旧 40 条单来源数据在数量和分布上都不同，不能把模型差异归因于一个纯粹采样因素。隐藏 command 可观测性仍保留为下一竞争假设。

新的数据训练门在模型训练前核查：至少 16 条成功示范、train 的 `|dx|>0.2` 帧占比至少 6%、正负 dx 运动帧各至少 8。失败即保留结果并停止下游。预先标记两个**开发信号**：新 validation 的 dx 运动误差/目标幅度 ≤0.75 且预测幅度/目标 ≥0.25；四个新 home reset 中至少一次成功。它们只用于决定是否设计后续重复种子和独立确认，不能据此宣布学生学会。正式 C3 仍需多优化种子、冻结实用 home 门、原始阶段轨迹和独立队列。

一键试点设计及安全边界见 [HOME_PILOT_PLAN.md](../../c3_home_pilot_20260924/experiment_001/HOME_PILOT_PLAN.md)。
