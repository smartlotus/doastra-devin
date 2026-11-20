# B0–B2 verification evidence

日期：2026-09-24。范围：`manipulation_lab` 训练预算、退出、恢复、两臂比较与监控。本文件记录实际执行的检查；`MICROPROFILE_SPEC.json` 尚未执行。

## 历史只读对账

- 两个明确的 `sampling_20260924_002` run 的 manifest、training report、sampling trace 与上一交付副本逐字节 SHA-256 相同。两个 source archive 的 SHA-256 均与各自 manifest 相符。抽出的历史 `learning.py` 和 `telemetry.py` 与冻结源码清单相符。
- 在 CPU 上逐个读取 10 个已提交 checkpoint payload，各读取一次；校验 payload SHA-256、receipt identity/step 后取 `elapsed` 字段。没有构造 policy、调用 CUDA 或打开 test 分区。
- `TIMING_RECONCILIATION.json` 对齐 checkpoint 单调计时、报告、progress 进程创建/最终更新时间和文件时间戳。balanced 在最终 checkpoint 入口已超 16.578 秒，入口至报告另增 7.312 秒；step 200→249 区间累计 181.610 秒。历史记录不能区分这段的具体阶段耗时。

## 代码验证

| 检查 | 实际结果 |
|---|---|
| `tests/test_training_budget.py`，假时钟、两次暂停、异常恢复上界、错误账本拒绝 | 4/4 PASS |
| `tests_learning/test_training_budget_flow.py`，小模型及真实原子文件写入、预算前拒绝、预算退出不做终验、超额、损坏/失败 checkpoint、两次暂停恢复数值对照 | 6/6 PASS |
| `tests/test_sampling*.py`，采样/资源/TUI/两臂比较 | 23/23 PASS |
| `tests/test_operator.py`，通用监控/操作回归 | 14/14 PASS |
| `tests_learning/test_sampling_training.py`，真实 CPU ACT 采样与恢复 | 1/1 PASS，71.798 秒 |
| 变更后的比较器专测 `tests/test_sampling_comparison.py` | 13/13 PASS |
| `tests/test_microprofile_launcher.py`，180 秒 STOP、第二臂准入、资源拒绝零子进程、双臂仅走开发训练入口 | 4/4 PASS（模拟 worker） |
| `scripts/run_budget_microprofile.py` 不带 `--launch` 的静态检查 | `STATIC_READY`，未调用 GPU 门、未建训练 run |
| Windows `cmd.exe` 的临时 LF 换行 BAT 标签/跳转探针 | exit 0、`LF_BATCH_OK`；未执行实际启动 BAT |
| AST、JSON、候选微预演配置 SHA、全源码 identity、两配置仅 sampling_mode 不同 | PASS |
| `git diff --check`（当前跟踪代码） | PASS；仅提示将来 Git 转换 LF/CRLF |

工程微预演发车前再次检查了两个新配置、当前源码 identity、LeRobot runtime identity、数据与 subset 哈希、候选 seed、支线锁及 STOP；这些检查通过。支线 GPU 资源门拒绝启动：利用率 0%，但计算进程列表另有 `QQ.exe` 和一个权限不足、无法辨认名称的进程。详情见 `RESOURCE_PREFLIGHT.json`。随后按用户要求只实现并测试一键 BAT 与监督器，没有执行 BAT 的 `--launch` 路径。BAT、监督器及冻结配置的哈希见 `LAUNCHER_RECEIPT.json`。本次没有训练进程、GPU 微预演或 `MICROPROFILE.json`。

真实 CPU ACT 回归验证了 checkpoint 恢复后的模型张量、优化器、loss、采样器状态与轨迹等值。假时钟测试验证了完成全部更新但实际超预算时报告 `BUDGET_OVERRUN`、`complete=false`，比较器拒绝；预算或暂停出口的 `final_validation_l1` 为 `null`；未提交的 `.pending` checkpoint 不推进 `LATEST`。

## 未执行范围

- 没有启动 GPU 微预演、新的 500 步效果对照、rollout 或空间评估。`MICROPROFILE.json` 和 `REPEAT_EXPERIMENT_PROPOSAL.md` 均未生成。
- 未修改旧 experiment 001/002、旧 checkpoint、模型结构、数据集、采样候选/概率、原 0/20 结果或 N9。
- 以上工程测试证明代码路径和保存/恢复合同，不证明学生学会、夹取成功率提升或泛化改善。balanced 在 step 200→249 变慢的性能原因仍未知。
