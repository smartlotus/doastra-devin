# 操作台、自动衔接与中断保护交付

日期：2026-09-22。范围：独立 manipulation_lab 的运行控制开发；未发车默认正式配置，未更改原 PushT/N9 控制与科学协议。

## 可使用的入口

- [只读实时监控](../../Open_Monitor.bat)
- [手动发车操作台](../../Manual_Launch.bat)
- [耗时估计](../../Estimate_Times.bat)
- [完整操作手册及并行架构](../../docs/OPERATOR_GUIDE.md)

实时进度包括阶段、单元数、episode 步数、loss、checkpoint、PID、耗时、预算、成功/失败和 ETA。读屏不加载模型，不扫描全部历史 run；明确计划与 operation 指针负责定位。不同计划各有自己的操作指针。

`A` 自动执行六个核心阶段，`E` 明确加入第七个空间阶段；`F` 单阶段，`P/R` 暂停和精确恢复，`Q` 仅退出窗口。实际 Windows 终端已测试数字键选择与 Q 退出，未按正式发车键；窄窗口已改为紧凑布局并保留控制键和 loss。

## 实际验证

| 检查 | 结果 | 证据 |
|---|---|---|
| 原环境/恢复测试 | 20 项通过 | [core_tests.log](core_tests.log) |
| 操作台/调度测试 | 13 项通过 | [operator_final.log](operator_final.log) |
| 数据/ACT/恢复测试 | 12 项通过 | [learning_final.log](learning_final.log) |
| 实际后台核心链 | 6 条开发示范、数据转换、4 次真实 CPU ACT 更新、训练前/后各一次评测、配对报告自动衔接完成 | [operation state](../../.runtime/control/operations/20260922_160259_f902aa32/state.json) |
| 正常 P/R | 在评估阶段暂停为 0/1，保留已完成的采集、数据、训练、基线，再完成剩余阶段 | [chain_paused.json](chain_paused.json)、[实时视图](live_chain_view.txt) |
| 强制终止本次开发 worker | checkpoint 6 后被终止；R 归档匹配死锁并恢复到 24 updates | [CRASH_RECOVERY.json](CRASH_RECOVERY.json)、[日志](crash_drill.log) |
| 与不中断训练对照 | 最终参数逐位相同、loss 序列和采样器相同，第 6 步 checkpoint 字节不变 | 同上 |
| 原主项目隔离核对 | 对照起始 154 个文件，发现 6 个主线路径同期变化；本任务写入仅限扩展目录，未覆盖或回滚这些并发改动 | [ISOLATION.json](ISOLATION.json) |

合计 45 项测试；不是 45 个科研试验。硬终止演练只操作经 PID、创建时间、明确 run 和父进程链核实的本次开发 Python worker，没有 kill 其他项目进程。没有物理断电测试，也没有将 CPU 的逐位证明扩张为 CUDA 认证。

交付时主项目仍有其他开发活动。快照中的变化涉及 `n6_chain.py`、N9 monitor/operations/evaluator、checkpoint audit 与 BAT 生成器；本任务没有编辑这些文件。因此这里不声称“整个工作区哈希未变”，只记录本任务的写入边界和观察到的并发差异。

预演首次在 Windows 后台传递 `--out` 时遇到 PowerShell 公共参数歧义，停在 prepare，未产生假成功。[该失败 operation](../../.runtime/control/operations/20260922_160000_3e02ca3b/state.json)保留。修复参数数组传递后，新 operation 复用了已审计完成的六条采集，没有重写旧 request 或重新采集。

完整链路和硬终止证据形成后，增加了每计划指针、显式 E 全流程选择和窄窗口布局，并对这些控制分支做了针对性测试；模型、数据和恢复数值证据未因此重跑或覆盖。Windows 短暂读锁的 atomic replace 采用有限重试，单测验证一次读锁后仍提交正确 JSON。

## 时间与资源边界

默认 64 次采集、3,000 次 batch-4 ACT 更新、训练前/后各 20 次评测的核心流程约 10–31 分钟；额外五条件共 100 次空间评估约 5–16 分钟；完整七阶段约 15–47 分钟。[最终估计和原始计时来源](ESTIMATES_FINAL.json)。

这些是本机旧开发计时的外推，等待其他任务、启动开销和不同轨迹长度会改变实际时间。早期基线很快越界，上界已允许跑满 episode。CPU/不同模型配方没有适配计时锚点时显示未知。阶段预算保留原配置，不因估时改变而自动扩大。

并行用于监控、协调与原子文件通信；计算 worker 只有一个，GPU 训练与渲染串行。后台没有重启系统服务、计划任务或全局看门狗。后续正式默认配置由用户在手动操作台实际按键或明确发车指令启动。

本批验证的是运行可靠性。先前学生 0/4 的负结果没有改变；四步或二十四步的控制测试不能当作学生学会、空间泛化改善或新科研结果。
