# 本机与 Colab 部署方案｜给人看的操作计划

审查日期：2026-10-20。适用项目：doastraforgpt 的第二轮扩大实验。此文件与 AI_DEPLOYMENT_PLAN.md 配套。附带 COLAB_ENV_PREFLIGHT.ipynb 可实际执行环境预检；正式训练适配器尚未在远程项目实现，本方案不会把拟新增命令描述成现成按钮。

## 1. 可行性结论

可行，优先把“准备好的离线数据 → GPU训练”放到 Colab。Windows 电脑负责本地项目、数据来源核验、必要原生采集、下载结果和主线闭环评测；浏览器连接 Google 托管的 Linux/GPU 虚拟机。这样可以使用云端算力而减轻本机训练负担。

截至本次查询，Google 已在2026年9月22日宣布 Google AI 订阅加入 Colab 权益；FAQ 说明合资格付费 Google AI 方案会按计划获得计算额度等权益，同一账户自动关联。试用/促销等资格存在限制，具体以账户订阅页为准。[G1][G2]

不能从“Google AI Pro”几个字推定具体 CU 数、显卡型号、显存、每次可运行时长或后台执行待遇。官方公告将额外后台执行能力明确联系到 Ultra；本计划按可能中断的会话设计，不假设 Pro 能持续无人值守跑完。[G1][G2]

“连接到本地运行时”使用的是你电脑的硬件；要用 Google GPU，应选择托管运行时。[G3]

## 2. 哪些环节放哪里

| 环节 | 默认位置 | 原因与条件 |
|---|---|---|
| 原始来源/切分/重复核查 | 本机 CPU | 不应为文件整理消耗 GPU |
| PushT 原生示范生产 | 可工作的原生环境；优先沿用可核对任务资产 | 现主要瓶颈是 CPU、物理与 I/O；若 Windows 入口仍不可用，另立 Linux 前台原生路线资格 |
| 方块同源扩量 | 当前任务环境 | 保持相机、控制、成功定义一致 |
| Can HDF5 校验 | 本机或 Colab CPU | 文件已到手，先确认 masks、控制和渲染语义 |
| 正式 ACT 训练 | Colab GPU | 数据/环境完成后，一次一个模型 |
| 高频训练读取 | Colab 本地磁盘 | 避免 Drive 多小文件读取开销 |
| 已提交 checkpoint/结果备份 | 个人 Drive 目录，再下载本机 | 虚拟机临时磁盘可能回收；不是仅保存 Notebook |
| 闭环评测 | 同一已资格的平台 | 不把 Windows小剂量和Linux大剂量直接配成数据实验 |

Colab 不会自动接管现有 Windows BAT、PowerShell/WMI 或桌面文件路径。当前项目没有经过验证的一键云调度入口，需要按 AI 计划新增可移植入口。

## 3. 现在即可完成的准备步骤

### 步骤 A：确认账户和额度

1. 用拥有 Google AI Pro 权益的同一 Google 账户打开 https://colab.research.google.com/ 。
2. 查看设置中的 Subscription / 订阅、资源面板，记录日期、资格状态、可用 CU、刷新/到期信息。不要使用独立 Colab Pro 定价页的100CU代替你的账户实际额度。
3. 新建托管 Notebook，选择 GPU 运行时。拿到什么设备就记录什么设备，不将 A100/L4/T4 当保证。
4. 上传本包 COLAB_ENV_PREFLIGHT.ipynb 并运行环境检查单元。它记录 Python、CUDA、GPU、内存/磁盘和主要包版本，不训练模型、不上传项目数据。
5. 将生成的 runtime_preflight.json 下载回本机，交给实施 AI 生成兼容的 Linux 环境锁。

如果看不到额度，先确认是否同一付费账户以及资格/地区是否受限；仍未出现则暂停正式 GPU 作业，保留本机数据准备任务。不要先购买额外算力来掩盖未核实的账户状态。

### 步骤 B：在电脑整理一个新的第二轮目录

路径由你选择，放在磁盘空间足够的位置。下列是建议结构，不是声称这些文件已在你的电脑生成：

~~~text
doastra_round2/
  export/
    source_snapshot/
    assets/
    datasets/
    manifests/
    wheels_or_locks/
  transfers/
  received/
  local_evaluation/
~~~

原项目与原始 run 留在原位置；新目录保存明确白名单导出，不进行全盘复制。实际项目工作树含未提交修改，单独 git clone 或只记录 HEAD 无法保留完整状态；还必须导出依赖文件的内容哈希、dirty 文件以及外部场景、LeRobot 实现和骨干权重。

### 步骤 C：由实施 AI 准备一个可核对的输入包

导出包至少包含：

- 本轮实际会调用的模型、数据、训练和评测代码快照，入口与版本说明。
- 本线观察/动作定义，场景 XML、依赖资产、骨干权重和许可记录。
- 数据文件、不可变 episode/root/parent ID 列表、小剂量与大剂量嵌套清单。
- 原始内容 SHA-256、旧绝对路径和新相对路径映射；不修改旧 evidence/contract。
- 统计量及 fit_ids：主线 base24、方块 base30、Can base45，仅训练数据。
- 可在当前 Colab Python/CUDA 上安装的环境锁；Windows虚拟环境目录不能复制过去充当Linux环境。
- 新 worker 的帮助、训练、恢复、导出命令；逐项说明已实现和待实现。

现在已知扩展 pyproject 只列 numpy/mujoco/Pillow/psutil，不包含完整 Torch/LeRobot 训练依赖；禁止盲目以“pip install -e 扩展”作为已配好 ACT 的证据。

在 Windows PowerShell 可用以下命令检查已生成压缩包的内容哈希（需替换成实际文件）：

~~~powershell
Get-FileHash -Algorithm SHA256 -LiteralPath "D:\doastra_round2\transfers\pusht_round2_input.tar"
~~~

这条命令只计算哈希，不代表输入包已经存在。完整导出与新 worker 的实现任务在 AI 方案 C2/C3 中。

### 步骤 D：传到个人 Drive，再复制到 Colab 本地磁盘

将输入 archive、输入 manifest、环境锁放到自己的 Drive，例如 MyDrive/doastra_round2/input/。使用 archive 可以减少海量小文件访问。Colab FAQ 明确提示 Drive 文件数量与小读写可能引发超时/慢速，因此训练读取应放在虚拟机本地磁盘。[G2]

在 Notebook 中手动挂载 Drive：

~~~python
from google.colab import drive
drive.mount("/content/drive")
~~~

之后使用 Python pathlib/shutil 将输入包从 Drive **复制**到 /content/doastra_round2/input/，校验 SHA-256 后再安全解压。保留 Drive 原件。不要以移动唯一原件作为省空间方案；解压程序应拒绝绝对路径、.. 越界和符号链接越界。

不要把 Windows 的 C:/Users/... 路径硬凑为 Linux 的奇怪目录。由 manifest 的相对路径映射解析，原来源路径仅作追溯字段。

### 步骤 E：创建兼容环境并确认真实能力

先记录系统 Python/驱动；在 Colab 本地目录创建隔离 venv，并安装 AI 生成的 Linux 锁定依赖。不能直接把 Windows pip freeze 全量装进 Linux，也不能随机升级全部依赖到 latest。

确认：

- Torch CUDA 可用，显存足够；名称不同不能被简单字符串条件误拒绝。
- ACT 和实际修改过的 LeRobot 源码正确加载，骨干权重来自指定离线资产。
- 数据第一批的 shape/dtype/单位/时间窗与主合同相同。
- 非图形离线训练不需要启动 MuJoCo；若执行原生渲染，另验证 EGL/OSMesa 所需能力，不凭 import mujoco 通过就认定渲染可用。
- 两剂量使用同一已锁平台/精度。Windows旧模型仅作历史参考；新小剂量和大剂量都在同一环境重训。

### 步骤 F：一次有目的的云端恢复资格，然后正式训练

新平台需要一次真实数据批次、真实优化器更新、中断后恢复的检验。可沿用本机已经验证的“连续两步 vs 一步保存后恢复一步”的思想；再在同一首次真实作业上短时测吞吐/磁盘峰值/CU消耗。不要扩成一串只有 metadata 的验收程序。

正式作业用前台 Python 进程启动；保存完整 stdout/stderr、run_id、attempt_id、首个实际工作回执和退出码。WMI 返回 PID 的旧证明方式不适用。

两剂量×三优化 seed 默认顺序配对排队，共六模型；顺序事前冻结或平衡，避免把所有小剂量与所有大剂量分配到不同 GPU/软件批次。同一线平台若变更，按迁移合同处理，不无条件从另一种GPU继续算同一个原始run。

### 步骤 G：保存、恢复、下载与评测

Notebook 保存只保存代码/输出，不替你保存临时虚拟机的数据和内存。[G2]

每个可恢复状态至少包含模型、优化器、相关 scheduler、Python/NumPy/Torch/CUDA RNG、独立 sampler generator、当前 optimizer step、数据合同和累计计数。使用 AMP 才需要 scaler；没有 scheduler 的实现不伪造 scheduler 状态。恢复应发生在 optimizer update 边界，不能丢掉未提交的梯度累积语义。

建议新 run 每5–10分钟或一次预算内工作段提交完整 checkpoint；最终频率由实际写入成本决定。每次：

1. 写虚拟机本地临时文件，计算大小和哈希。
2. 复制到 Drive 新的不可变 generation 文件名。
3. 从 Drive 读回校验大小和哈希。
4. 再写 COMMITTED 回执；当前/前一有效 generation 至少保留两代。
5. 删除中间临时文件仅作用于本次新 run，不能清理旧正式资产。

重连新 VM 后重新导入输入包和环境，校验最后一个完整外部提交，恢复全部状态。没有 COMMITTED 或哈希失败的文件不得作为“最近 checkpoint”。先保存的完整状态仍可用，不从损坏的新文件猜进度。

训练结束下载：最终权重、完整恢复状态、所有模型指标、loss/样本曝光、数据与代码哈希、资源用量、日志、关闭状态。导入本机的 received/新runID/，核对后在资格平台评测。任何云端输出都不能覆盖旧 M1/FAIL/UNKNOWN 文件。

## 4. 资源预算：用实测算，不凭订阅名称猜

填写四个数：

| 字段 | 填写来源 |
|---|---|
| B：现有可用 CU | 账户资源面板 |
| r：该配置平均 CU/小时 | 面板速率或带时间的额度差 |
| s：秒/optimizer update | 真实数据、实际模型测量；另计首次编译/热身 |
| T_io：数据、环境、checkpoint 的时间 | 实测，包含上传读回 |

主线六模型总训练更新30,000，纯更新小时约 30,000×s/3600；加上准备、I/O、必要资格、评测后乘相应 CU 速率。例：若实测 s=0.2，则纯更新约1.67小时；若 s=0.8，则约6.67小时。这只是计算示例，不是本项目在 Colab 的测量结果。

本方案建议先保留25% CU作中断/环境变动余量；其余再分配模型。优先按 CU/实际完成更新比较设备效率，而不是只看GPU名字。有空闲GPU却大量等待Drive读文件也会消耗资源，应先解决I/O。

主线已观察完整恢复 capsule 约618.9MB；六模型各保留两代同尺寸状态约7.43GB（十进制），还未含数据、导出、缓存和临时副本。方块旧终态约148.7MB；旧每250更新一份、10k更新若全部保留，六模型状态历史可达约36.6GB的粗上界。新方案必须有限保留，不能以“原始数据才1GB”判断磁盘够用。

## 5. 常见问题与具体处理

| 问题 | 首先检查 | 处理 |
|---|---|---|
| Google AI Pro没显示CU | 同一账户、付费资格、订阅页 | 记录实际资格，暂留数据准备；不把独立Pro100CU当已有额度 |
| 无法分配GPU | 当前资源供应/额度 | 保存输入与合同，稍后手动重新分配；不依赖固定型号 |
| GPU可用但T4被拒 | 项目字符串判断 | 修正新平台能力准入，保留显存/实际执行检查 |
| pip安装冲突 | Python ABI、Torch/torchvision、LeRobot源码版本 | 生成可解Linux锁，隔离环境；不要反复latest覆盖 |
| 找不到C:/... | 导出缺资产或未做路径映射 | 修复manifest和导出闭包；不修改原文件哈希 |
| 数据加载慢/Drive超时 | 多小文件、读写位置、完整源验证扫描 | archive复制至本地SSD；校验结果绑定不可变hash后避免每step全盘扫描 |
| OOM | 实际峰值、两路图像、batch、精度 | 开跑前资格确认微批/累计并两臂冻结；正式途中先保存停止，不能静默只改一臂 |
| 会话断开 | 最后外部COMMITTED状态 | 新VM重建环境并完整恢复；不靠保持在线脚本延续 |
| checkpoint文件半截 | 大小、sha、提交回执 | 回退上一个完整代；保留损坏证据 |
| MuJoCo可import但渲染失败 | Linux图形后端与资产版本 | 一次真实渲染核验；离线训练可继续独立路径，原生任务另处理 |
| Colab像素与Windows不同 | 同状态双视图及渲染栈 | 报新平台域差异；不能只因top一致就宣称全像素等价 |
| Can只有低维状态 | raw文件内容与官方图像处理流程 | 用确切兼容环境生成允许RGB；真值可诊断，不能偷偷输入学生 |
| 数据多了仍差 | 训练拟合、标签、动作对齐、覆盖、更新预算 | 按统一实验协议分支定位，不能自动再下载无关大数据 |
| 训练完成但没有正式比较 | 缺配对另一剂量/seed/eval | 保留已完成状态并补预定缺项，不能把单模型loss称科学结论 |

## 6. 部署完成的判定

以下五件事同时成立，才称“可以承载第二轮正式训练”：

- 输入包和所有被调用依赖可在新 VM 从零还原、内容可核对。
- 一次真实云端训练/恢复资格完成，有工作结果而非仅启动响应。
- 实际 CU/时间/存储预算能够覆盖冻结的最小实验。
- 正式各模型完整状态可从 Drive 读回恢复，最终模型可回本机或同资格平台评测。
- 人读状态与机器状态一致，FAIL/UNKNOWN/NOT_RUN 未被掩盖。

本次已交付的是经过源码审查的部署方案和可运行的环境预检 Notebook；本次没有登录你的 Google 账户、消耗 CU、上传项目资产或修改远程项目。下一位 AI 可以按照配套执行书实现必要适配。

## 官方来源

- G1，2026-09-22：https://developers.googleblog.com/colab-is-now-part-of-your-google-ai-plan/
- G2，2026-10-20查阅：https://research.google.com/colaboratory/faq.html
- G3，本地运行时说明：https://research.google.com/colaboratory/local-runtimes.html
- G4，PyTorch平台复现边界：https://github.com/pytorch/pytorch/blob/main/docs/source/notes/randomness.md

