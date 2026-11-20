# P2 本轮恢复代码交接

这轮只准备代码，未执行恢复、训练或仿真。本对话自本轮结束后只负责 PushT 主线，P2 后续工作使用支线自己的对话和入口。

## 原始事实

绑定 operation：`.runtime/control/operations/20261011_122421_residual_79f88a7a`。存储标签 `RUNNING`，记录的进程均已退出；训练报告与完整头为1000更新，约135.7秒。闭环目录尚未创建，不能声称 P2 评测完成。

原始故障包括：`train_residual` 提交了 COMPLETE 报告，却未发布终态 progress；`horizon_runtime.dispatch` 根据 progress 拦下后续闭环。另一个真实风险是 coordinator 未脱离 launcher 的 Windows job；本轮新增外部操作适配器，使用与主线通过CPU生命周期预演的 DETACHED/NEW_PROCESS_GROUP/BREAKAWAY flags。

## 准备件

`p2_recovery_adapter.py` 和 `p2_recovery_entry.ps1` 放在lab根，未修改旧 `src/`、`scripts/`、request、合同、头、预算或原始证据。恢复时仍先调用原 `verify_request` 与 `verify_preparation`，不能绕过源漂移或资源门；校验训练manifest身份、源归档、头SHA、base checkpoint、spec和step后，仅把该训练单元的读取视图判为完成。实际推理、成功条件、资源锁、预算与结果统计全由原runtime执行，overlay有独立SHA和验证记录，在用户点击恢复后追加操作记录。

- `Preview_P2_Recovery.bat`：读取、验证、显示准备状态，无启动副作用。
- `Resume_P2_Recovery.bat`：仅续跑上述确切operation，跳过已验证的头，完成注册的十回合无解析助手闭环。
- `Pause_P2_Recovery.bat` / `Status_P2_Recovery.bat` / `Monitor_P2_Recovery.bat`：对应同一operation，观察不控制。

真实 preview 已确认 `adapter_ready=true`, `head_complete=true`, `owner_alive=false`, `executed=false`。旧 `Resume_P2.bat` 的生命周期/陈旧progress缺口仍保留，后续使用新增 Recovery 入口。源或验收票漂移时拒绝，不重新铸票或新建替代run。

CPU验证覆盖读视图只影响已验证头、评测视图不被改、Windows分离进程的父退出存活。没有真实恢复/闭环预演，因此剩余实际风险需在下一次明确授权的支线恢复中确认。预计十回合约2–10分钟，含模型加载/校验，剩余预算约1062秒；锁/资源等待另计。
