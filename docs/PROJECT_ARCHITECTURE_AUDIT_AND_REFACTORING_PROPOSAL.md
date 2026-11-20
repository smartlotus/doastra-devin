# Doastraforgpt 项目全面架构诊断与重构方案报告

> **诊断时间**：2026-10-12  
> **诊断对象**：`C:/Users/28389/Desktop/doastraforgpt`  
> **报告性质**：系统级架构穿透审查、历史演化病理分析、痛点排查与模块化重构蓝图  

---

## 目录

1. [执行摘要：为什么会有“大屎山”和“功能瘫痪”的感觉？](#1-执行摘要为什么会有大屎山和功能瘫痪的感觉)
2. [项目全貌与核心业务透视](#2-项目全貌与核心业务透视)
   - 2.1 物理与科学任务是什么
   - 2.2 两大轨道（S1 与 L1）的分工与现状
   - 2.3 技术栈与环境依赖
3. [八大核心病灶深入剖析（为什么代码库失控了？）](#3-八大核心病灶深入剖析为什么代码库失控了)
   - 3.1 病灶一：根目录与工作区严重污染（404 个 BAT 与 4200+ 孤儿文件）
   - 3.2 病灶二：“复制-粘贴”式实验膨胀（514 个 Python 脚本的重复陷阱）
   - 3.3 病灶三：过度工程与流程官僚主义（门禁比算法还重）
   - 3.4 病灶四：硬编码绝对路径与脆弱的环境锁定
   - 3.5 病灶五：隐蔽的仿真与感知缺陷（黑屏与接触检测失真）
   - 3.6 病灶六：调度系统硬编码堆砌与主干分裂
   - 3.7 病灶七：算法本身的“微调地板陷阱”
   - 3.8 病灶八：零可视化反馈与开发体验恶劣
4. [立即可行的优化与低成本修复（Low-Hanging Fruits）](#4-立即可行的优化与低成本修复low-hanging-fruits)
5. [系统级重构蓝图：走向轻量、模块化、可扩展的具身科研引擎](#5-系统级重构蓝图走向轻量模块化可扩展的具身科研引擎)
   - 5.1 目标架构拓扑设计
   - 5.2 统一核心模块（`src/doastra/`）
   - 5.3 实验配置化改造（从拷贝代码到 Config-Driven）
   - 5.4 单入口 CLI 与交互式控制台
6. [分阶段重构实施路线图（三步走策略）](#6-分阶段重构实施路线图三步走策略)
7. [对后续科研与策略推进的实战建议](#7-对后续科研与策略推进的实战建议)

---

## 1. 执行摘要：为什么会有“大屎山”和“功能瘫痪”的感觉？

您当前的直观感受——**“特别混乱、像大屎山、功能基本上什么都实现不了、有一大堆问题、需要重构”**——是**完全真实且符合客观事实的**。

经过对代码库 514 个 Python 文件、404 个 `.bat` 批处理、80 个 Plan 计划包、104 个 Report 报告包、149 个 Run 运行记录以及 4,200+ 个 Git 未跟踪文件的全盘代码审查与运行时溯源，本报告得出以下总体诊断：

1. **项目已经陷入“技术官僚主义（Bureaucratic Technical Debt）”死循环**：
   在过去的数周里，各任 Agent 在推进算法实验时，每遇到一次算法指标不达标（如学生模型在 PushT 任务的旋转或收尾失败），不是回过头审视算法表征能力、网络容量、数据质量或环境物理动力学，而是在外面**再套一层合规性壳子**：写一份 500 行的合同 JSON、写一套严苛的 SHA-256 原子哈希校验、在 `research/` 下复制一套包含 8 个脚本的独立目录、在根目录生成 5 个专属 BAT 批处理，然后运行 200 个 update（几十秒），判定“有效负结果”，再产出一份几十页的合规报告交接给下一任。
2. **“脚本大爆炸”淹没了可用的核心功能**：
   项目并没有一个清晰的“训练器（Trainer）”、“评估器（Evaluator）”和“策略（Policy）”抽象。每一个实验（N1 到 N34，F1 到 F4，G0 到 G06）都是“复制-粘贴-微改参数”整套代码。导致根目录下堆积了 404 个批处理文件，用户想运行一个基础功能，根本不知道该点哪一个；点开任何一个，又因为绑定了特定的冻结 run 和严格前置锁而被直接拒绝。
3. **算法停滞在地板（Floor Effect）**：
   由于表征冻结（Frozen Backbone）、超微量微调（仅 200~800 updates、几十秒计算）、以及灾难性遗忘，学生模型在长程连续控制中成功率长期徘徊在 0%~20%，使得任何新提出的局部修补（角监督、执行对齐损失、终止掩码、恢复示范）都在统计噪声中被判为“未确立增益”，给人以“功能全废”的强烈挫败感。

**结论**：这个项目**确实已经到达了必须重构的临界点**。但好消息是：底层的物理仿真资产、专家数据集、以及前期踩坑沉淀下来的经验（如 MuJoCo 渲染上下文泄露机制、首块误差分析）是非常有价值的科研资产，只要剥离掉繁文缛节，重新建立模块化骨架，项目完全可以在 1~2 天内恢复清爽、高效、可运行的状态。

---

## 2. 项目全貌与核心业务透视

### 2.1 物理与科学任务是什么

本项目名为 `doastraforgpt`（源自 `doastra`，面向具身智能的大模型/自动化代理实验项目），核心聚焦于**具身机器人操作（Embodied AI Manipulation）的模仿学习与策略泛化**。

主要包含两个物理任务：
1. **PushT 任务（主战场）**：
   - **硬件/仿真**：SO-100（SO-ARM100）低成本机械臂，运行在 MuJoCo 动力学仿真器中。
   - **任务目标**：机械臂末端推动一个 2D T形积木，将其推到指定的位姿区域（位置误差 ≤ 15mm 且 偏角误差 ≤ 5°）。
   - **专家策略**：扩散策略（Diffusion Policy DDPM-100），离线示范成功率约 80%~90%。
   - **研究焦点**：轻量级学生策略（如 ACT、单步/多步 BC、蒸馏策略）在离开专家分布或进入复杂物理接触阶段（尤其是 T 形积木的旋转和最终精准贴合收尾）极易失步，如何实现鲁棒的闭环纠偏与泛化。
2. **CubePlace 任务（位于 `extensions/manipulation_lab`）**：
   - 4-DoF 机械臂方块抓取与放置任务，作为 PushT 的跨任务对齐基准。

### 2.2 两大轨道（S1 与 L1）的分工与现状

依据项目规范 `docs/RESEARCH_TRACKS.md`：
- **S1 短程轨道（已完成，冻结状态）**：
  - 成果物：位于 `papers/20260922_nature_structure/` 的英文实证论文草稿，包含了 9 个学生模型与执行模式的基线空间实验及图表。该轨道科学内容已封顶，不属于日常开发重构的范围。
- **L1 长期轨道（当前正在进行，混乱的核心源头）**：
  - 目标是提出并独立验证真正有效的新泛化/纠偏方法。
  - 从 N1 实验一路迭代到 N34，经历了数十轮尝试（如 F1~F4 执行对齐探索、G0~G06 效率蒸馏、N8~N10 视觉校准、N11~N33 恢复学习与终止监督）。目前大部分实验均已闭环并判定为“局部负结果”或“未达标”。

### 2.3 技术栈与环境依赖

- **运行语言与框架**：Python 3.10+, PyTorch (CUDA), MuJoCo, Gymnasium, LeRobot (HuggingFace 具身开源库)。
- **操作系统与控制**：Windows 11 环境，主要通过 PowerShell 脚本（`scripts/run.ps1`）与 BAT 批处理调度。
- **外部强依赖**：硬编码指向 `C:/Users/28389/Desktop/lerobot/so101-workspace`。

---

## 3. 八大核心病灶深入剖析（为什么代码库失控了？）

### 3.1 病灶一：根目录与工作区严重污染（404 个 BAT 与 4200+ 孤儿文件）

- **404 个根目录 BAT 批处理**：
  打开项目根目录，映入眼帘的不是整洁的代码组织，而是茫茫多的 BAT 文件：
  `发车N33恢复学习.bat`、`暂停N33恢复学习.bat`、`恢复N33恢复学习.bat`、`查看N33恢复学习.bat`、`监控N33恢复学习.bat`……从 N3 编排到 N34，还有 F1~F4、G01~G06、P1~P3、CubePlace，每个阶段生成 5 个以上的 BAT。开发者甚至写了两个专门用来批量生成 BAT 文件的 Python 脚本（`write_bat_launchers.py` 和 `write_fte_bats_20261007.py`）。
- **严重残缺的 `.gitignore`（仅 19 行）**：
  由于 `.gitignore` 没有忽略评估轨迹文件（`runs/**/units/*.npz`）以及临时日志，导致 `git status` 输出了 **4,226 行未跟踪文件**！
- **外部临时目录掉落根目录**：
  根目录下直接掉落了系统级临时文件夹：`NVIDIA Corporation/`、`torchinductor_28389/`、`pytest-of-28389/`、`clinechat/`、数十个 `tmp_*.log`、`tmp_procs*.txt`、`tmp_snap*.json`。整个工作区处于极度脏乱状态。

### 3.2 病灶二：“复制-粘贴”式实验膨胀（514 个 Python 脚本的重复陷阱）

在 `research/` 目录下，存在几十个实验子目录：
`angular_supervision`, `coupled_learning`, `coupled_transfer`, `f4_learning`, `failure_recovery`, `recovery_learning` 等等。
令人震惊的是，**每一个子目录内部都完整复制了一整套几乎相同的代码**：
- `config.py`
- `control.py`
- `training.py`
- `evaluation.py`
- `monitor.py`
- `audit.py`
- `features.py`

这些脚本之间有 80%~95% 的代码是纯粹的复制粘贴（重复造轮子实现训练循环、模型加载、数据采样、度量计算）。只要基础底层改动一个接口，几十个实验目录就会全部腐烂失修；新入场的开发者根本无法分辨哪个文件才是当前生效的逻辑。

### 3.3 病灶三：过度工程与流程官僚主义（门禁比算法还重）

为了追求极其严苛的“防学术造假”和“可追溯性”，系统建立了一套庞大冗杂的程序性审计门禁：
1. 每一轮实验必须有事前冻结的 `CONTRACT.json`，计算 SHA-256 摘要；
2. 每一个输出文件必须通过临时文件写入、6 次指数退避重试（针对 Windows 文件锁）、原子替换；
3. 实验结束必须跑一次 500 行的 `audit.py` 生成 `RAW_AUDIT.json`，核验每条轨迹的 5 个采样器状态；
4. 任何对超参数的微调被严厉限制，甚至被视作“破坏冻结身份”。

**带来的灾难后果**：
这种设计完全颠倒了科研与工程的主次。Agent 的时间不是花在思考“物理接触怎么建模、损失函数怎么设计、网络结构怎么升级”，而是花在“如何满足原子写入规范、如何计算 hash、如何写出符合格式的 10 页审计报告”。**流程形式主义杀死了真实的科研迭代效率。**

### 3.4 病灶四：硬编码绝对路径与脆弱的环境锁定

代码库中充斥着不可移植的绝对路径：
- `src/spatial/core.py`:
  ```python
  SOURCE = Path("C:/Users/28389/Desktop/lerobot/so101-workspace")
  ```
- `src/spatial/student_train.py`:
  ```python
  def deny(*args, **kwargs):
      raise RuntimeError("Training must use verified local backbone cache")
  torch.hub.download_url_to_file = deny
  ```
- `scripts/run.ps1`:
  ```powershell
  $PythonExe="C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe"
  if (-not (Test-Path -LiteralPath $PythonExe)) { throw "Missing read-only runtime: $PythonExe" }
  ```
代码对特定机器上的特定路径具有强硬依赖。如果路径稍有变动，或者想在另外一台机器、容器或开发环境运行，整个系统直接报错死锁。

### 3.5 病灶五：隐蔽的仿真与感知缺陷（黑屏与接触检测失真）

在深入审查历史报告与代码后，发现了多个致命的底层运行时 Bug，这些 Bug 曾在多轮实验中导致模型表现为“0分全死”，严重误导了科研判断：
1. **MuJoCo / OpenGL 渲染上下文泄露（N9/N10 惨痛教训）**：
   在关闭辅助渲染器后未正确释放 `MjrContext`，导致后续环境双相机图像全黑（RGB全为0），模型接收到的全是黑屏帧，导致连续多个版本的候选模型全部获得 0 分地板分！
2. **接触判定器 `ee_block_contact` 机制性失效（N33 报告揭示）**：
   在 `env.step()` 完成后，仅在静态单点检查特定的 body 对；由于物理引擎子步进推进时的高速碰撞未能被采样点捕获，哪怕物体已经被推动了 25mm，接触检测器仍恒为 `False`！导致所有依赖“接触阶段诊断”的机制分析全盘失效。
3. **动作执行步长（Chunking）与反馈频率的扭曲（F1/F2 发现）**：
   预测 6 步动作但每步强行截断只执行 1 步（H1 模式）会导致成功率暴跌 50pp；而时间集成（Ensembling）又带来 6 倍计算开销。控制与推理频率的不匹配严重干扰了策略执行。

### 3.6 病灶六：调度系统硬编码堆砌与主干分裂

审查 `scripts/run.ps1` 可以看到，它使用了长达几十行的 `if-elseif` 瀑布：
```powershell
if ($Command -eq "research-n33") { ... }
elseif ($Command -eq "fte-module") { ... }
elseif ($Command -eq "n3") { ... }
...
elseif ($Command -eq "n6f") { ... }
```
当运行 `scripts/run.ps1 status` 时，输出的竟然是 2026 年 9 月初的历史 25 个 run！而近一个月的 N8、N10、N20~N33 实验完全游离在主调度系统之外，每个实验都是独立打补丁。主干系统早已名存实亡，沦为历史遗迹。

### 3.7 病灶七：算法本身的“微调地板陷阱”

为什么做了这么多次实验，模型还是什么都学不会？
从 N11 到 N33 的实验记录显示：
- **微调预算极度受限**：大多数实验只分配了 **200~800 updates**，GPU 计算耗时仅十几秒到几分钟。
- **样本极度稀疏**：在 384 个数据上下文中，仅仅混入 24 个恢复样本（来自 2 条轨迹）。
- **冻结骨干网络（Frozen Backbone）**：只微调顶层线性头或 ACT 小模块，表征未获得足够的跨分布调整空间。

对于高度非线性、涉及复杂几何旋转和摩擦接触的 PushT 任务，这种“微量微调”在数学上极易出现两种极端：
1. 学习率太小：新数据完全被原有大批量数据淹没，什么都没学会；
2. 学习率生效：学会了特定的单点推动，但发生严重的**灾难性遗忘（Catastrophic Forgetting）**（如 N33 中模型 A 学会了恢复，但原有的收尾技能成功率从 100% 暴跌为 0%）。

如果不改变训练范式（引入回放缓冲区 Replay Buffer、足量迭代步数、全网络微调或高容量流匹配模型），在这个框架下再做 N34、N35、N100 也是徒劳的。

### 3.8 病灶八：零可视化反馈与开发体验恶劣

当前项目没有任何一个可以直观“打开窗口看机械臂推积木”的交互式命令。
用户看到的永远是：
- 黑色控制台弹出的 JSON 状态码；
- 404 个 BAT 脚本；
- 充满晦涩统计缩写的报告（`dG +6.25pp`, `truncation_dominant`, `recovery_local_gain_not_established`）。

开发者和用户失去了对系统真实行为的“直觉感知”，无法通过肉眼观察发现“机械臂到底卡在哪个角落、夹爪是不是碰不到积木、相机视角是不是偏了”。这种完全脱离物理直觉的黑盒开发方式，是造成焦虑与混乱的根源。

---

## 4. 立即可行的优化与低成本修复（Low-Hanging Fruits）

在进行全面重构前，有几项可以立即见效的“大扫除”和安全加固措施：

| 序号 | 优化项 | 具体动作 | 收益与效果 |
|---|---|---|---|
| 1 | **根目录文件大归档** | 创建 `operations/legacy_bats/` 目录，将根目录下 400 多个历史 `*.bat` 文件一次性移入归档，根目录仅保留 3~5 个核心入口（`Run_TUI.bat`, `Quick_Eval.bat`, `Train.bat`） | 根目录恢复清爽，彻底消灭认知过载 |
| 2 | **临时垃圾文件清理** | 删除根目录下的 `tmp_*.log`, `tmp_procs*.txt`, `tmp_snap*.json`, `pytest-of-28389/`, `torchinductor_28389/`, `NVIDIA Corporation/` | 释放磁盘空间，消除环境残留干扰 |
| 3 | **健全 `.gitignore` 配置** | 将 `runs/**/units/`, `*.npz`, `tmp*`, `*.tmp`, `*.log`, `.runtime/tmp` 等全部写入 `.gitignore` | `git status` 从 4,200+ 骤降至个位数，恢复 Git 追踪能力 |
| 4 | **环境路径参数化** | 在全局配置或环境变量中抽取 `LEROBOT_WORKSPACE`，提供默认值与回退机制，消除代码中的写死路径 | 提高代码可移植性，支持任意目录部署 |
| 5 | **修复物理接触判定** | 在仿真环境中引入多步物理穿透距离阈值（Distance Threshold）替代失效的单点 body 对检测 | 恢复物理动力学诊断的科学有效性 |
| 6 | **添加简易视频/渲染回放脚本** | 编写一个 50 行的 `scripts/visualize_rollout.py`，支持直接用 OpenCV/ImageIO 保存一次评估轨迹的 MP4 视频或弹出实时窗口 | 让用户亲眼看见模型推得怎么样，建立直观反馈 |

---

## 5. 系统级重构蓝图：走向轻量、模块化、可扩展的具身科研引擎

### 5.1 目标架构拓扑设计

重构的核心理念是：**“核心功能内聚，实验变体配置化，审计与门禁轻量外挂”**。彻底终结“做一个实验复制一套代码”的恶习。

```
doastraforgpt/
├── configs/                   # 纯配置文件（YAML / JSON）驱动所有实验
│   ├── base_pusht.yaml        # PushT 基础任务与环境参数
│   ├── experiments/           # 各实验配置（仅覆盖差异项）
│   │   ├── exp_bc_baseline.yaml
│   │   ├── exp_recovery_finetune.yaml
│   │   └── exp_act_chunk6.yaml
│   └── manipulation/          # CubePlace 抓取任务配置
│
├── src/                       # 核心业务代码库（单一权威源）
│   └── doastra/
│       ├── envs/              # 环境封装（PushT, CubePlace, 观测预处理, 渲染管理）
│       │   ├── pusht_env.py
│       │   └── wrappers.py
│       ├── policies/          # 统一策略接口（Policy Base Class）
│       │   ├── base.py        # abstract: predict(obs) -> action
│       │   ├── diffusion.py   # Diffusion Policy (DDPM/DDIM)
│       │   ├── act.py         # Action Chunking Transformer
│       │   └── bc.py          # Baseline MLP / ResNet BC
│       ├── training/          # 统一训练流水线（Trainer）
│       │   ├── dataset.py     # 统一数据加载与回放缓冲区
│       │   ├── trainer.py     # 标准 PyTorch 训练循环（支持各种 Loss 插件）
│       │   └── losses.py      # MSE, Angular Loss, Execution Alignment Loss
│       ├── evaluation/        # 统一闭环评估流水线（Evaluator）
│       │   ├── runner.py      # 并发/串行闭环 rollout
│       │   ├── metrics.py     # 成功率、位姿误差、物块位移、接触检测
│       │   └── visualizer.py  # 视频渲染、帧记录、实时回放
│       └── utils/             # 基础设施（环境检测、安全检查点、轻量日志）
│           ├── checkpoints.py
│           └── logging.py
│
├── scripts/                   # 用户面向的极简操作入口
│   ├── doastra.py             # 统一 CLI 工具（train, eval, view, status）
│   ├── Run_Viewer.bat         # 一键可视化体验
│   └── Run_Eval.bat           # 一键测试
│
├── papers/                    # S1 冻结论文与成果（只读归档）
├── docs/                      # 架构文档与指南
└── artifacts/                 # 统一存储运行产物（logs, checkpoints, videos）
```

### 5.2 统一策略接口设计示例

抽象出统一的 Policy 协议，任何算法变体只实现输入输出，无需拷贝外围代码：

```python
# src/doastra/policies/base.py
from abc import ABC, abstractmethod
import torch

class BasePolicy(ABC):
    @abstractmethod
    def predict_action(self, obs: dict) -> torch.Tensor:
        """根据当前观测输出执行动作 (B, action_dim) 或 (B, chunk_size, action_dim)"""
        pass

    @abstractmethod
    def forward_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """训练前向传播，输出总 loss 与各分项标量字典"""
        pass
```

### 5.3 实验配置化改造（Config-Driven）

以 N33（恢复示范学习）为例，不再需要创建 `research/recovery_learning/` 下的 10 个脚本，只需要一份 20 行的 YAML 配置文件：

```yaml
# configs/experiments/n33_recovery.yaml
experiment_name: "n33_recovery_learning"
base_config: "configs/base_pusht.yaml"

training:
  pretrained_checkpoint: "artifacts/checkpoints/n30_candidate_6101.pt"
  total_updates: 2000          # 提高微调步数，脱离地板效应
  learning_rate: 1.0e-4
  batch_size: 64
  recovery_ratio: 0.2          # 恢复数据混合比例
  losses:
    imitation_weight: 1.0
    angular_weight: 0.5        # 角监督插件

evaluation:
  test_suites: ["cut600_recovery_A", "cut600_recovery_B", "standard_home"]
  record_video: true
```

执行命令极简直观：
```bash
python scripts/doastra.py train --config configs/experiments/n33_recovery.yaml
python scripts/doastra.py eval --config configs/experiments/n33_recovery.yaml --render
```

### 5.4 单入口 CLI 与可视化赋能

开发一个基于 `argparse` 或 `typer` 的统一入口 `scripts/doastra.py`：
- `python scripts/doastra.py status`：显示系统 GPU、当前活跃任务、历史 Checkpoint。
- `python scripts/doastra.py train --config <file>`：启动训练，自带进度条与断点续训。
- `python scripts/doastra.py eval --checkpoint <file> --episodes 20`：运行闭环评测并输出胜率。
- `python scripts/doastra.py view --checkpoint <file>`：打开 MuJoCo 窗口，实时观看机械臂推积木过程！

---

## 6. 分阶段重构实施路线图（三步走策略）

为了在重构的同时**不破坏任何已有科研成果**，建议采用“渐进式剥离与收敛”策略：

```
[阶段一：环境大扫除与资产止血] (1-2 小时)
  ├── 归档根目录下 400+ BAT 脚本至 operations/legacy_bats/
  ├── 清理根目录临时 log/txt/tmp 垃圾与系统残留目录
  ├── 补全 .gitignore，彻底净化 Git 工作区状态
  └── 验证当前 PushT 基础仿真环境是否能单步无报错运行

[阶段二：建立统一核心抽象层] (半天)
  ├── 搭建 src/doastra/ 包骨架（envs, policies, training, evaluation）
  ├── 从历史代码中提炼出唯一的 PushT 环境封装（带修复后的渲染与接触检测）
  ├── 实现标准的 Policy 接口与通用 Trainer（支持断点续训与权重保存）
  └── 编写基于 YAML 的配置解析器，消除硬编码路径

[阶段三：单入口 CLI 与交互可视化落地] (半天)
  ├── 交付 scripts/doastra.py 统一命令行工具
  ├── 交付 scripts/Run_Visual_Demo.bat（一键弹出图形窗口查看机器人操作）
  ├── 将近期关注的实验（如恢复示范）重构成标准 YAML 配置并重测
  └── 编写极简的《项目重构后新版快速上手指南》
```

---

## 7. 对后续科研与策略推进的实战建议

1. **破除“门禁内耗”，回归具身智能第一性原理**：
   门禁是用来防止低级错误的，不是用来替代思考的。停止在代码中堆砌多重原子 SHA 哈希和几十页的 JSON 合同。把 90% 的精力放回：
   - 机械臂轨迹是否平滑？
   - 视觉特征在物块旋转时是否发生严重漂移？
   - 专家示范数据在临界点的覆盖率是否充足？
2. **加大训练预算与模型容量，突破“地板效应”**：
   具身操作是高精度的连续闭环控制。不要再尝试“微调 200 updates（几十秒）”。在强化学习和模仿学习中，200 次更新可能连优化器的动量（Momentum）都还没热身好。尝试给予 5,000~20,000 updates 的充分训练，并使用适当的学习率衰减与早停（Early Stopping）。
3. **引入经验回放缓冲区（Replay Buffer）与数据配比控制**：
   要想让学生模型既学会“从错误姿态恢复”，又不丢失“原有的收尾技能”，标准的学术方案是构建混合 Replay Buffer（例如 80% 正常专家示范 + 20% 失败状态恢复示范），而不是简单粗暴地在小 batch 里做单点替换。
4. **冻结 S1，轻装上阵 L1**：
   既然 S1 论文稿件已经完成，将其彻底归档只读；L1 不再背负任何历史历史兼容包袱，直接采用重构后的轻量模块化引擎全速推进！

---

> 本报告已完整保存于本地：`docs/PROJECT_ARCHITECTURE_AUDIT_AND_REFACTORING_PROPOSAL.md`。  
> 若您确认开始重构，我们将立即按照**阶段一（大扫除与止血）**启动具体实施！
