# 数据、ACT 训练与评估开发交付

日期：2026-09-22。范围：原有独立抓取放置模块的后续开发，属于 L1；不改写 S1 已完成论文。此前的 [环境阶段验收](../development_20260922/DELIVERY.md)保留。

## 当前完成程度

**首版两任务的软件链路已实现，并完成实际数据、训练、闭环与恢复检查。学生尚未学会，科研目标尚未达成。**

当前可用链路为：CubeLift/CubePlace 仿真专家 → 固定尝试预算与失败留存 → RGB 数据及来源审计 → episode/来源分组切分 → 训练集归一化 → 四维 ACT 优化训练/checkpoint 恢复 → 无专家回退的视觉闭环 → 配对统计与有限空间条件报告。

正式 collect/train/evaluate 入口及预算模板已提供，但未执行正式运行。模块仍独立于 `src/spatial`、根 scripts/configs、N9、论文和主控制状态；没有并入原项目入口。

## 实际证据

| 项目 | 结果 | 原始入口 |
|---|---|---|
| 带双 RGB 的开发专家轨迹 | 16 次固定尝试，16 次成功 | [learning_rgb16 manifest](../../.runtime/rehearsals/learning_rgb16/manifest.json) |
| 数据切分 | train 10 / validation 3 / test 3；训练统计不使用保留集 | [bundle.json](../../datasets/learning_dev16_v1/bundle.json) |
| 实际 ACT 优化 | 300/300 updates，模型参数确实改变 | [训练报告](../../.runtime/training/act_dev300/TRAINING_REPORT.json) |
| 验证集归一化 L1 | 0.8786450600 → 0.4690062075 | 同上；不是闭环成功率 |
| 未训练闭环 | 四个新 reset，0/4，均为策略越界失败 | [未训练评测](../../.runtime/evaluation/act_untrained_dev4/EVALUATION_REPORT.json) |
| 训练后闭环 | 相同四个 reset，0/4，均达到时限 | [训练后评测](../../.runtime/evaluation/act_trained_dev4/EVALUATION_REPORT.json) |
| 配对改善 | gains 0 / losses 0，成功率差 0 个百分点 | [PAIRED_RESULT.json](PAIRED_RESULT.json) |
| 测试 | 基础 20 + 数据/学习 9 + 资源预检 1，共 30 通过 | [基础日志](tests_core.log)、[最终学习日志](tests_learning_final.log)、[资源预检日志](tests_preflight_guard_final.log) |
| 真实训练恢复 | 计划 4 更新，在第 2 更新暂停，同路径续至 4 | [暂停记录](paused_training.json)、[恢复后报告](../../.runtime/training/recovery_delivery/TRAINING_REPORT.json) |
| 主线隔离 | 起始记录的 154 个 src/scripts/configs 文件未变化 | [VERIFICATION.json](VERIFICATION.json) |
| 最终评估入口 | 一次实际推理记录与完成运行重入均通过；新运行带源码归档 | [入口短预演](../../.runtime/evaluation/final_entry_smoke/EVALUATION_REPORT.json) |

开发采集 seeds 为 730000–730015；闭环 seeds 为 740000–740003，与任何示范分区都不相交。保留的三个 test episode 没有用于训练、超参数选择或验证损失。闭环新 reset 仍是开发评测，不是正式独立确认集。

现有模型只使用十条训练示范、随机视觉骨干与 300 更新。我们只报告实际结果，不将 0/4 解释为 ACT 家族无效，也不将“从越界变成超时”表述为放置能力提高。没有更换种子、追加同 run 预算、降低成功阈值或挑选最佳中间 checkpoint。

## 数据合同

`dataset.py`只导出两路 RGB、六维关节/夹爪状态和四维动作。物体/目标真值仅作为数据审计的初始几何记录，不进入 batch。T 动作/T+1 状态按 episode 对齐；动作 chunk 尾部复制最后动作并提供 padding mask。

同一任务环境身份与 reset 组成源轨迹组，重复来源或重放不能跨 split。每条数据保留 source manifest、trace SHA256；审计把训练缓存逐字段与源轨迹比较，重新计算训练统计量。混合任务/环境合同、无 RGB、不完整专家运行、重叠成员、验证集归一化或文件变动均拒绝。

原始尝试包含失败和终止原因；成功轨迹可作为 BC 标签，失败轨迹不被删掉。坐标 min/max 只表示经验支持，不是完整空间覆盖或可达性证明。

## 训练与运行合同

沿用只读 LeRobot 0.4.4 的 ACTPolicy；新配置使用四维动作头、六维状态、双 128×128 RGB、ResNet18、128 维 Transformer、两层 encoder、一层 decoder、16 步 chunk、每次执行 4 步。随机骨干与随机策略初始化，不下载权重，不加载旧二维 PushT 动作头。

基础工具在模块 `.venv`；训练在 `.venv-train`，只读共享指定基础解释器的 PyTorch/torchvision/LeRobot 包。没有向 lerobot 或全局环境安装/修改依赖。运行缓存、临时文件、模型输出均在模块目录。训练 manifest 记录包版本和 ACT 源文件哈希。

测试证明真实参数更新，以及模型、优化器、采样器和 RNG 恢复后与不中断训练的参数和 loss 序列一致；完成运行重入不加载模型；数据/运行时改变拒绝恢复。CPU 检查不会为了保存 RNG 而初始化 CUDA。CUDA 训练仍需要 GPU/进程预检，计算与渲染串行。

资源忙碌的训练/评估新启动在创建 run 前拒绝，负例测试确认不会遗留无法恢复的空运行。最后的预检调整只改变入口顺序，沿用未受影响的模型/恢复证据并补跑针对性测试；没有为文档或入口修正重训 300-update 模型。

最终运行器会归档源码并校验源码归档，累计计时包括模型构造和验证；正式/开发使用不同目录与预算上限。正式训练拒绝 development_only 数据，正式评估拒绝开发 checkpoint。暂停/恢复只清理明确目标 run 自己的 STOP，不删除主线锁或 STOP。

300-update 开发运行发生在训练器建设期间：有数据/配置/代码哈希、完整模型与优化器 checkpoint，但当时尚未启用新的 source.zip 归档和初始化计时范围。没有事后给旧 manifest 补写字段；最终归档/计时行为由后续小型恢复运行与测试覆盖。22.375 秒是该早期运行器记录的训练/末尾验证时间，不是冷启动墙钟或正式预算承诺。

## 评估与尚未覆盖的范围

学生只能看到图像和本体状态，反归一化动作后执行固定 [-1,1] 限幅并统计限幅次数。没有专家救援或隐式可达域投影。非法控制位置是保留的策略失败；底层异常使运行保持不完整并写错误记录，不补成功计数。

空间模式有 home 与 ±10 mm joint x/y 五条件。真实 reset 几何测试验证物体/目标平移和相对位置保持；home 仍在地板，因此未启动有科学解释要求的空间 rollout 矩阵。它不包含 target-only、多半径、连续边界估计、多队列因果对照或新泛化方法。

评估暂停在 episode 边界生效；若预算在 episode 内耗尽，保留 partial，不计为策略失败，也不扩大预算。它不声称具有专家预演的步级恢复。旧代码身份不能在新代码下伪装继续；源哈希变化需要新开发 run，旧证据仍可以离线报告。

当前实际训练/评测验证集中于 CubePlace；CubeLift 与之共享训练数据/策略合同，已验证专家任务，但没有独立训练 CubeLift 学生。StackTwo、Diffusion、实机和主线合并未实现或执行，属于后续条件性扩展。

## 使用与复核

完整命令见 [模块 README](../../README.md)。只读重建本批证据：

```powershell
& .\extensions\manipulation_lab\.venv-train\Scripts\python.exe -B .\extensions\manipulation_lab\scripts\verify_learning_delivery.py
```

该脚本核对来源数据、参数变化和全部八条闭环原始轨迹，输出配对计数与主线差异，不启动训练或 rollout。

下一步如果要让学生获得可验证的任务能力，是独立的学习校准实验。提供的 `collect_research_template.json` 是 64 次固定尝试/600 秒的采集候选，`act_research_template.json` 是 3,000 更新/3,600 秒的训练候选；它们是待冻结的研究预算，不是已经得到的运行授权，也不用于宣称某一个因素导致提升。执行前仍要核对资源、数据质量、种子窗口和用户正式发车指令。本次没有自动执行这些模板。
