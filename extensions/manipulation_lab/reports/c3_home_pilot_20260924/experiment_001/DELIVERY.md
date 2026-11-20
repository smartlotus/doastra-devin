# C3 手动 home 开发试点：发车前交付

日期：2026-09-24。状态：**READY_FOR_MANUAL_LAUNCH；20 次专家队列、学生训练和 home 闭环均未启动**。用户双击 [Start_C3_Home_Pilot.bat](../../../Start_C3_Home_Pilot.bat) 是首次发车指令；本交付没有替用户执行 BAT。

已完成的 C3 离线判别见[独立交付](../../c3_offline_20260924/diagnostic_001/DELIVERY.md)：两组 500 步 checkpoint 均对固定 40 train/12 validation 全量诊断；balanced 的 dy 恢复，但 dx 在两个分区预测幅度仅约目标的 1.7%。已选定独立 x 位移专家队列作为下一项有界开发干预，隐藏 command 解释仍未排除。[HOME_PILOT_PLAN.md](HOME_PILOT_PLAN.md)冻结了单独的来源、数据质量门、模型配方、四个新 home reset、开发信号和停止边界。

代码和入口已准备：`c3_x_offset_v1` 专家 reset、支线作用域采集/数据准备、写一次的训练前 dx 覆盖门、1000 更新预算 v2 ACT、训练前与最终模型的配对 home 评估、按阶段结果解析、手动 BAT 与轻量实时 TUI。BAT 只调度 core 六阶段，禁止空间阶段。模型/数据/源码及整个 operation 的身份绑定同一冻结路径；不覆盖旧 run。

恢复边界已用真实短预演核查：[ENGINEERING_SMOKE.json](ENGINEERING_SMOKE.json)中的第 30 步暂停后同路径恢复，与不中断的两条轨迹逐字节同 SHA；正负 x 位移的两条 RGB 专家轨迹均成功。[DATASET_GATE_SMOKE.json](DATASET_GATE_SMOKE.json)中的 8 条队列外成功专家示范形成 6/1/1 切分，train dx 运动占比 7.14%，并通过同一门函数的缩小规模检查。`c3-pilot --once` 的只读 TUI 显示所有六阶段 WAITING；`c3-report` 在当前无试点时返回 WAITING。源码语法、JSON、计划兼容性、链接和工作区 diff 检查通过。没有把 smoke 的 875100/101、875140–157 seed 用进正式试点 875120–139。

控制方式：双击 BAT 首次发车；TUI `P` 在阶段安全边界请求停止，`R` 核验无活进程、同一输入/源码与剩余预算后恢复，`Q` 仅关闭界面。采集保存 MuJoCo/专家状态，训练保存 optimizer/RNG/采样轨迹，评估保留已完成 episode 及预算 partial；资源/质量门失败时停止下游并保留现场。恢复不是无条件重新开始，也不会扩充任一 600 秒上限。

交付限制：这只是单个优化 seed 的开发试点。由于新队列同时改变来源、数据量和 x 目标分布，即使 dx 或 home 指标改善，也不能从旧队列对照中单独归因于 x 位移，更不能完成 C3 多种子确认。正式 20 条队列的专家成功率、dx 覆盖门、模型拟合和 home 成功率目前均为**未运行**。大型 smoke/source 轨迹和未来 checkpoint 留在本地 `.runtime`/`datasets`；Git 只保存冻结配置、代码、小型凭据与离线诊断结果。

## 交接补充：定向测试与既有套件修复（2026-09-24 晚）

本会话接手上一会话未提交的 C3 试点代码，先补测试再谈提交。新增 `tests/test_c3_pilot.py`（16 项）与 `tests_learning/test_c3_home_report.py`（1 项）：`c3_x_offset_v1` 的目标 x 必须等于物体 x ± 0.030 m、按 seed 奇偶定号并保留原抽样目标 y；plan schema 与覆盖门阈值的 12 种负例（research purpose、缺 reset profile、shared_project 作用域、阈值越界、缺键、多余键）；写一次的 `C3_COVERAGE_GATE.json` 的 PASS、FAIL（Blocked）、二次调用幂等、receipt 被改后拒绝；`launch` 对 C3 计划一律拒绝 spatial 阶段；冻结身份对源码字节漂移、research profile、与离线决策不一致三种情况拒绝；`c3-report` 在试点未发车时返回 WAITING 而不是构造成功。

同时修复三处测试与生产签名不一致造成的既有红：`tests/test_recovery.py` 的 `should_stop` mock 由今天未提交的 `runner.py` 变更带红（缺 `scope` 关键字）；`tests_learning/test_data_learning.py` 的同一 mock 在 **HEAD 上即为红**（`learning.py` 早已传 `scope`），非本次改动引入；`tests_learning/test_dataset_recovery.py` 的 mock 由未提交的 `dataset.py` 变更带红。三处都只改 mock 签名，分支本地 STOP 文件依旧决定每一次停止。

实际验收：`scripts/run.ps1 test` 81 项 OK；`scripts/run.ps1 test-learning` 34 项 OK（97.9 秒）；根项目 `tests/test_n9_battery_guard.py` 11 项 OK。`c3-pilot --once` 只读显示六阶段 WAITING 且冻结身份校验通过；`c3-report` 返回 `WAITING`。这些测试不采集、不训练、不评估、不渲染，也不替代用户双击 BAT 的发车授权。

## 试跑结果（2026-09-24 19:41–19:48，用户手动 BAT 发车后完成）

operation `.runtime/control/operations/20260924_194101_ec6b3810`，`status=COMPLETE`，六阶段串行：collect 59.3s、prepare 11.1s、train 71.6s、baseline 18.3s、evaluate 31.9s、compare 3.1s，无暂停、无身份漂移、未启动预留 spatial run。

| 阶段 | 原始证据 | 结果 |
|---|---|---|
| collect | `.runtime/rehearsals/c3_x_offset_20260924_001/STATUS.json` | 20/20 专家成功，0 技术失败，全部到 `retreat` 相位，rendered=true |
| 覆盖门 | `datasets/c3_x_offset_20260924_001/C3_COVERAGE_GATE.json` | **PASS**：train 12 条/1070 帧，`|dx|>0.2` 帧 82（7.66% ≥6%），正 54、负 28（各 ≥8），test 数组未打开 |
| train | `.runtime/training/c3_x_offset_20260924_001/TRAINING_REPORT.json` | 1000/1000 完成，budget COMPLETE，活跃 53.3s/600s，overrun 0，L1 0.7011→0.5829 |
| home 闭环 | `HOME_STAGE_REPORT.json` + 两个 EVALUATION_REPORT | 4 个新 reset，训练前 4 次 policy failure；训练后 4 次全部超时（240 步上限），**七类里程碑全部为 0**（无双爪接触、无抬升、无靠近目标） |
| 教师帧 | `teacher_diagnostic/TEACHER_DIAGNOSTICS.json`、`CONTRACT_AUDIT.json` | validation dx 运动帧 29、MAE 0.9170、预测幅度/目标 0.0020；dy 0.0016；test 未用于推理或指标 |

**两个预注册开发信号均为 false**（`dx_signal`：需归一化运动误差 ≤0.75 且幅度比 ≥0.25，实测 1.0008 与 0.0020；`home_signal`：需 ≥1/4 成功，实测 0/4）。据此：该单 seed 试点否定了“补足正负 x 位移示范即可在该剂量下恢复水平动作”，但**不能**据此宣称 x 位移示范假设被证伪（seed/更新数/剂量与被试干预捆绑），也不能把验证 loss 下降当作学生学会。竞争解释仍在：新队列 validation 的专家 command target 与实测末端重建偏差平均 x 2.07 mm、y 1.23 mm、z 3.73 mm，z 向 30% 帧超过 4 mm。结论与进入条件已写入 `plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md` 的 C3 段与决策表。

## 交接更正：smoke 数据集被误删后的可核验性说明（2026-09-24 晚）

清理过程误删了 `datasets/c3_dataset_smoke_20260924_001`（[DATASET_GATE_SMOKE.json](DATASET_GATE_SMOKE.json) 引用的 smoke 数据集）。已从完整保留的 source run `.runtime/rehearsals/c3_dataset_smoke_20260924_001`（8 条全部成功）用默认 split seed 82001、支线作用域重建为 `datasets/c3_dataset_smoke_rebuild_20260924_001`（不写回原路径，避免与收据混淆）。重建结果与本收据逐项一致：train/validation/test = 6/1/1、train 532 帧、正 dx 帧 26、负 dx 帧 12、dx 运动占比 0.0714285714……即**数字全部复现**；但 bundle 负载摘要不同（重建 `f8a53b37dd01b57592169f6a2b3b0ccaefbc4495c040f5391b1bf211f9ce3ce1`，收据记录 `c7579e7577f671dc5113c97f832db1dcb6f7aff7c6e2aad6eb223299cdf7f501`）。因此该 smoke 的**指标可复现、原始 bundle 字节不可复现**，`dataset_bundle_sha256` 与 `gate_receipt_sha256` 不能再逐字节复核；两个字段仍以原收据为准，不得用重建值改写。试点冻结身份不绑定该数据集（冻结项为计划/配置/源码与 `C3_OFFLINE_SUMMARY.json`），发车身份不受影响。
