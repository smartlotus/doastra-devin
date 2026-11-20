# 实时监控、手动发车、自动衔接与恢复

本页只适用于 `extensions/manipulation_lab`。原 PushT/N9 入口、STOP 和锁保持原样。正式默认配置尚未发车；打开界面不会开始采集或训练。

## 双击入口

在文件资源管理器打开本模块目录：

| 文件 | 行为 |
|---|---|
| [Open_Monitor.bat](../Open_Monitor.bat) | 只读实时 TUI，每秒刷新；关闭不影响后台任务 |
| [Manual_Launch.bat](../Manual_Launch.bat) | 有操作按键的发车 TUI，打开时只显示计划 |
| [Estimate_Times.bat](../Estimate_Times.bat) | 显示每阶段估时、计时来源与限制 |

建议将终端放大到 110 列以上；80 列也有紧凑布局。阶段列表显示状态、完成数、总量、耗时和成功/失败；选中阶段显示当前 episode 步数、seed、条件、loss、checkpoint、PID、预算和实时 ETA。WAITING 没有真实吞吐，ETA 显示 `--`；LOADING/STALE/INTERRUPTED 与 RUNNING 分开。

**COMPLETE 只表示该阶段执行完成，不表示学生学会。** 成功次数独立显示，0 成功不触发偷偷重训或换种子。

## 按键与授权范围

| 键 | 手动发车窗口中的作用 |
|---|---|
| `1`–`7` | 选择一个阶段 |
| `F` | 发车当前选中阶段；前置材料不齐会拒绝 |
| `A` | 一次发车并自动衔接核心 1–6 阶段 |
| `E` | 一次发车全部 1–7 阶段，明确包括空间评估预算 |
| `P` | 请求当前明确 operation 暂停，等待保存边界，不强杀进程 |
| `R` | 恢复当前计划记录的明确 operation；活 worker、输入或代码漂移会拒绝 |
| `Q` | 退出窗口，后台继续运行 |

只读窗口只响应选择和退出，不能发车、暂停或恢复。每个计划分别保存操作指针，不通过扫描目录猜最新模型。`F/A/E/R` 是用户实际操作指令；代码里的 `--execute` 字符串本身不代表 Agent 获得正式运行授权。

默认 [operator_plan.json](../configs/operator_plan.json)对应 CubePlace、64 次专家尝试、ACT 3,000 次更新、训练前/后各 20 次 home 评测，以及可选 100 次空间评测。所有 checkpoint 路径明确：基线 step_000000、训练后 step_003000，不按结果挑选最好模型。

## 各阶段时间

适用本机 RTX 5060 Laptop 8 GB、现有双 128×128 RGB、单计算 worker 和默认配方。等待其他任务的时间不包含在内。

| 阶段 | 默认规模 | 预计运行时间 | 配置中的计算预算上限 |
|---|---:|---:|---:|
| 1. 仿真专家采集 | 64 次固定尝试 | 约 2–6 分钟 | 10 分钟 |
| 2. 数据转换、分组切分与审计 | 同一批示范 | 约 30 秒–2 分钟 | 未另设硬限时，可在 episode 转换边界暂停 |
| 3. ACT 训练 | 3,000 updates，batch 4 | 约 6–16 分钟 | 60 分钟 |
| 4. 未训练基线 | 20 episodes | 约 15 秒–3.5 分钟 | 10 分钟 |
| 5. 训练后 home 评估 | 20 episodes | 约 1–3.5 分钟 | 10 分钟 |
| 6. 配对报告 | 同一批 20 个 reset | 约 5–40 秒 | 一次原始记录审计，不另设硬限时 |
| 7. 可选空间评估 | 5 条件 × 20 reset | 约 5–16 分钟 | 30 分钟 |

`A` 核心流程约 **10–31 分钟**；`E` 含空间的流程约 **15–47 分钟**。预算上限是停止规则，不是预计耗时，也不是到时扩容的理由。

来源是本机已保存的开发记录：16 条专家轨迹用时 39.735 秒，300 次 batch-2 ACT 更新的早期计时为 22.375 秒，四次训练后闭环为 14.375 秒。训练对 batch 4 的比例外推只是近似，早期训练计时不含完整冷启动；数据/报告使用 I/O 余量估计。未训练模型旧记录多数很早越界，上界因此参考跑满 episode 的评测速度，而不是承诺基线总能很快失败。

精确数值与来源见 [ESTIMATES_FINAL.json](../reports/operator_delivery_20260922/ESTIMATES_FINAL.json)。不兼容的 CPU/模型配方或缺失计时记录显示未知，不套用 GPU 数值。运行中根据已完成单元的实际速度计算 ETA；早期 ETA 可能变化。

## 自动衔接与并行结构

```mermaid
flowchart LR
    User[Manual console F A E P R] --> Coordinator[Coordinator process]
    Coordinator --> Worker[One compute child via run.ps1]
    Worker --> Stages[Collect / Prepare / Train / Evaluate / Report]
    Worker --> Files[Atomic progress and committed artifacts]
    Coordinator --> Control[Request / State / Child identity]
    Monitor[Read-only TUI processes] -. read .-> Files
    Monitor -. read .-> Control
```

监控、调度和计算是独立进程，界面不等 GPU、不做训练或渲染；关闭界面不会终止 worker。可以同时开多个只读窗口。计算侧只允许一个 worker：GPU 训练、仿真渲染、评估按顺序执行；数据处理也按阶段完成，不引入会改变采样顺序的并行 DataLoader。

调度器只组织本模块的子命令，不建立全局看门狗、不接管主项目状态。三个写入职责明确：调度器写 operation 状态，计算 worker 写阶段进度/产物，TUI 只读。全局模块调度锁、单 operation 独占 claim 与已有计算锁共同防重复发车；PID 与创建时间一起核实，不能只看一个 PID 数字。

每次发车保存不可变 request、完整展开的配置、代码指纹及显式阶段列表。后台只调用模块 `scripts/run.ps1`；Windows 参数通过 JSON 文件和 PowerShell 参数数组传递，避免 `--out` 等参数被 PowerShell 公共参数误解析。

阶段退出码为 0 后，还要重新验证对应产物再衔接下游。已经完整且与计划吻合的前置产物可以复用；不完整产物必须恢复其原 operation。技术异常、损坏记录、配置不符或未完成预算会停在相应阶段，不自动扩大预算或换参数。

## 中断与恢复

正常 `P`：采集保存当前 episode 状态；数据转换保留已写数组；训练在优化步骤边界保存模型、优化器、采样器、Python/NumPy/Torch/CUDA RNG；评估在 episode 边界暂停。发出请求后等待状态 PAUSED，再按 `R`。数据/训练加载期间可能仍需要等待当前只读审计结束。

进程意外退出后：TUI 将旧 RUNNING 但已死亡的进程显示为 INTERRUPTED，调度器暴露失败。`R` 先验证原 coordinator、shell 子进程和实际计算 worker 已退出；如任何一个仍存活或身份不可读，拒绝第二份 writer。只把属于该 run 的已确认死亡锁归档；不删除主项目锁、不覆盖 gate，不修改 checkpoint hash。

训练读取最高的完整已提交 checkpoint，即便异常发生在目录提交后、LATEST 指针更新前也可以发现它。临时 `.pending` 目录保留到该 operation 的归档中，不当作有效存档。最新已提交 checkpoint 损坏则拒绝，不静默退回较早模型来掩盖损坏。

“无损”指**从已提交存档恢复完整训练状态**。硬中断后，未保存的更新会回退重算，最坏约一个 checkpoint 间隔；当前正式模板间隔为 1,000 updates。正常 P 会立即在步骤边界保存。模型恢复还要求代码、数据、依赖、配置身份一致；不能改完代码再伪装为同一个 run。

已执行的硬中断演练：对本次创建的 CPU 开发训练 worker，在 checkpoint 6 后核对 PID、创建时间、run 和父进程链，随后强制终止。通过正式恢复入口继续到 24 updates，与不中断对照的模型参数逐位相同，loss 序列和采样器状态相同，checkpoint 6 字节不变。[演练证据](../reports/operator_delivery_20260922/CRASH_RECOVERY.json)。这不等于物理断电测试或 CUDA 逐位等价认证。

## 命令行与精确重入

从主项目根目录：

```powershell
.\extensions\manipulation_lab\scripts\run.ps1 monitor
.\extensions\manipulation_lab\scripts\run.ps1 launch-menu
.\extensions\manipulation_lab\scripts\run.ps1 estimate
```

只有实际决定发车时，才执行对应命令：

```powershell
.\extensions\manipulation_lab\scripts\run.ps1 operator-launch --plan configs/operator_plan.json --stage core --execute
```

`--stage full`包含空间阶段；也可指定 `collect/prepare/train/baseline/evaluate/compare/spatial` 单阶段。按输出中的明确 operation 路径暂停/恢复：

```powershell
.\extensions\manipulation_lab\scripts\run.ps1 operator-pause --operation .runtime/control/operations/<id>
.\extensions\manipulation_lab\scripts\run.ps1 operator-resume --operation .runtime/control/operations/<id>
```

若代码变了、源文件坏了或预算用尽，保留现场并处理具体问题；不要改 request/hash、删锁或把旧输出改名充当新运行。原始日志在 operation 下的 `<stage>.log`，完整状态在 `state.json`，原 checkpoint 位于训练 run 的 `checkpoints/`。
