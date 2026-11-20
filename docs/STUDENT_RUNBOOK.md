# 学生阶段操作手册

更新：2026-09-10。唯一写入目录：C:/Users/28389/Desktop/doastraforgpt。
源模型、运行时及环境从 lerobot 的指定路径只读调用。不得访问另一份 doastra 项目。

## 当前授权与入口

本次已授权真实训练小试及开发验收。完整第二轮实验须收到用户“再度发车”指令。
打开 Open_Monitor.bat 不会自动开始实验。
TUI：B 启动学生完整流程；P 在安全边界暂停；R 恢复所选运行；Q 只退出界面。
F 仍然启动旧评测流程，E 仍然仅采集专家数据。第二轮应使用 B。
训练暂停在优化器更新边界保存 checkpoint；评测暂停在 episode 边界。
恢复使用明确 run，核对冻结配置、代码、资源身份；不通过删除锁或修改 hash 强行恢复。

收到“再度发车”后，从本项目 PowerShell 执行：
```powershell
.\scripts\run.ps1 student-launch --confirm RELAUNCH
```

暂停后优先在 TUI 选中对应 student_campaign 运行并按 R。
命令行恢复须确认原进程已退出、按原停止协议解除本项目 STOP，然后：
```powershell
.\scripts\run.ps1 student-launch --confirm RELAUNCH --run "实际 student_campaign 绝对路径"
```

验收已完成运行：
```powershell
.\scripts\run.ps1 student-verify --run "实际运行绝对路径"
```

## 自动执行顺序

完整流程有 24 个执行节点，之后生成报告。报告不是额外实验。
1. 数据准备：核验固定专家 dataset 的 SHA256、轨迹质量、缓存及训练/验证划分。
2. 小试训练：16 条 home 示范，ACT 1000 次优化器更新。
3. 未训练对照：初始 checkpoint 在 20 个 home 新种子评测。
4. 小试评测：仅按 home 验证轨迹 L1 选出的 checkpoint，在相同 20 个种子评测。
5. 局部独立确认：home、target+x20mm、joint+x20mm；旧 A0/A2/DP，每条件每模式 100 次，共 900 次。
6. 配对专家诊断：这三个条件各 20 次，与局部确认的初态种子配对，共 60 次尝试。
7. 至 24. 三组 × 三训练种子的 9 对“训练→评估”节点。

小试成功数须比未训练对照至少多 2/20，才执行第 7—24 节点。
此门槛是工程可学习性筛查，不是显著性检验。未达到时仍完成局部确认和专家诊断，
并明确将 18 个矩阵节点记为跳过，终态 COMPLETE_WITH_LIMITATIONS，不伪造训练效果。
故一次发车能自动走到对应终态，但不承诺假设成立或所有条件均成功。
新完整运行会在冻结代码下重做小试；开发小试不会自动冒充正式流水线的阶段产物。

## 三组同预算实验

固定可用池为 40 条合格 train 示范：home 24 条及 target x/y ±20mm 各 4 条。
每个模型只用 20 条，不读取 test 示范：
- current_support：home 中选 20 条。
- random：40 条池中随机选 20 条。
- stratified：五个位置各选 4 条。

训练种子 101、202、303；配对选择种子 901、902、903。
三组共用仅由允许训练池计算的归一化统计；这属于共享训练池统计设定，
不能解释为严格只知道本组 20 条数据的设定。
每模型 5000 次优化器更新，微批 4、累积 4、有效批 16，fp32。
学习率 1e-4、warmup 500、余弦调度、梯度裁剪 10。
学生策略从随机策略参数和 ImageNet 视觉骨干开始，不从旧 ACT 已训练权重微调。
输入为双 RGB 与五维关节状态，输出二维动作；不输入专家的物体/目标真值。

正式模型仅用五个训练位置的独立 validation 轨迹选 checkpoint。
固定 rollout 评估 13 个条件：home、target x/y ±10/±20/±30mm。
±10 为插值，±30 为外推，±20 是训练位置。每条件 100 个新初态，每模型测 A0、A2，
共 2600 次/model，九模型共 23400 次。新初态种子从 80000 开始。
最终 rollout 不参与选 checkpoint，不从 A0/A2 中事后只挑最好模式报告。

三次训练重复才是模型重复；不得将几百个 episode 当作几百个独立训练模型。
当前报告提供分组/种子/模式/区域成功计数。科研结论仍需结合重复间差异和原始配对数据分析。

## 产物与故障

每次运行在 runs/student_campaign_* 保存：
- manifest.json：配置、资源和代码身份、24 节点计划。
- heartbeat.json：训练 updates/loss/lr 或评测进度；供 TUI 读取。
- prepare/bundle.json：数据 ID、缓存和共享统计来源。
- train_*/checkpoints：模型、预处理器、优化器、调度器、随机状态及采样器状态。
- train_*/terminal.json：完成更新数、验证选择和明确 checkpoint 路径。
- eval_*/：固定 jobs、逐 episode 记录、轨迹和 gate。
- pilot_learning_gate.json：小试两组真实成功数。
- report_pointer.json：最终报告目录。
- terminal.json：终态和跳过列表；failure_*.json 保留错误。

训练每 1000 步保存（小试每 500 步），暂停也保存；保存前需要至少 3 GiB 空闲空间。
单次训练预算 8 小时；普通评估 24 小时、局部确认 36 小时、专家诊断 8 小时。
这些是预算上限，不是预计耗时。资源不满足、损坏记录或身份漂移应停下并保留现场。
使用 scripts/run.ps1，以确保缓存、临时目录和运行环境隔离。不要直接调用系统 Python。

## 能力边界

本阶段实现 ACT 学生训练与三种数据选择对照；Diffusion 是旧 checkpoint 的评测对照。
Diffusion 学生重训、真正自适应边界采样、第二任务、实机迁移尚未实现。
学生 loss 下降、专家质量通过、流水线终态完成，均不能单独证明空间泛化改善。

