# 定向文献研究与路线选择
检索截止：2026-10-01｜仅以论文原文、作者摘要与官方文档为技术依据

## 1. 结论与检索边界

本轮检索覆盖了相对动作、等变策略、几何/因果示范增广、局部交互表示及模仿学习基线设计。检索到并阅读的近期原始材料包括 2026-09-08 的 Foci Policy、2026-09-20 标记版本的 Acting in Meters，以及 2026-06-15 的 R2RDreamer。

这是与当前代码问题直接相关的定向研究，不是声称收集了截至该日所有论文的系统综述。新预印本中的实验成绩按作者报告理解；本轮没有复现外部方法，也没有将其结果与本地 PushT/CubePlace 跨基准直接排名。

最重要的路线结论：**相对动作适合作为基线；物理单位和局部一致性的组合不能仅凭名称宣称新颖；信息来源、作用对象、部署路径和真实成本必须成为方法差异的一部分。**

## 2. 原始资料与本地含义

### R01｜ACT：训练路径与部署路径不是同一概念
**Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware**，2023。  
来源：https://arxiv.org/html/2304.13705v1  
阅读位置：图3说明、IV节的 action chunking/CVAE 方法。

论文的 CVAE 训练编码器使用动作序列与关节观测；部署时不使用该编码器，latent 取先验均值。对本项目的含义是：RC1 的训练 forward hook 不应未经验证就称为“部署策略一致性”。应核对本机安装源码及实际调用路径；这不是仅凭原论文即可认定的本机缺陷。对应 A05/A07。

### R02｜LeRobot 官方动作表示文档
**Action Representations**，本轮读取的是 `main` 文档。  
来源：https://huggingface.co/docs/lerobot/main/en/action_representations  
阅读位置：Absolute, Relative, and Delta Actions；processor 顺序。

文档区分固定当前状态锚点的 relative chunk 和逐步差分的 delta，并说明表示转换与 normalization 的顺序。RC0 必须对应前者；CubePlace 命令增量不应混称同一种表示。该线上文档不保证与本机 0.4.4 API 完全一致，不能因此自动升级只读外部环境。对应 A05。

### R03｜Foci Policy：局部交互已有很接近的先行工作
**Foci Policy: Focus on Object-Centric Interactions for Relational Manipulation Policies**，arXiv:2609.08743v1，2026-09-08。  
来源：https://arxiv.org/html/2609.08743  
阅读位置：摘要、3节方法、4.1/4.2实现设置。

它把交互时段与对象间相对 SE(3) 运动结合。实验设置包含点云、语言与位姿/分割链；RLBench 设置使用 mesh 和 ground-truth mask 初始化位姿估计，所报实验为 open-loop。不能将“少示范”直接等同于本项目两路 RGB+关节的信息与成本。其作用是约束局部交互方向的新颖性主张，而不是要求立即迁移其整套感知系统。

### R04｜Acting in Meters：物理尺度与动作关系也已有近期工作
**Acting in Meters: Learning Metric Interactions for Precise Robotic Manipulation**，arXiv:2609.18243v2，网页标记 2026-09-20。  
来源：https://arxiv.org/html/2609.18243  
阅读位置：摘要、3节总体框架。

该工作将对象相对末端轨迹与动作联合建模，并用物理尺度场景几何进行动作修正，面向 VLA/WAM 适配。它使“在米制空间约束动作关系”不足以单独成为本项目创新点。可比较的差异应是部署所需信息、局部有效性定义、固定机器人可行性和可核算的小模型方案。本轮未验证它能在用户8 GB设备上运行。

### R05｜RoCoDA：几何变换与视觉扰动必须区分
**RoCoDA: Counterfactual Data Augmentation for Data-Efficient Robot Learning from Demonstrations**，arXiv:2411.16959v2，2025-05-20。  
来源：https://arxiv.org/html/2411.16959  
阅读位置：摘要、III–IV节框架。

它结合局部因果不变性、SE(3)对象/动作联动变换和普通视觉增广。本项目不能把图像平移等同于可执行物理场景平移；新方法也必须说明与已有局部几何/因果增广的区别。示范生成后的资格筛选、尝试次数和观察—动作一致性需要单独核算。

### R06｜EquiBot：几何结构是基线，不是自动成立的物理对称
**EquiBot: SIM(3)-Equivariant Diffusion Policy for Generalizable and Data Efficient Learning**。  
来源：https://proceedings.mlr.press/v270/yang25a.html  
出版记录：The 8th Conference on Robot Learning，PMLR 270:1048–1068，2025。  
阅读范围：出版信息与作者摘要，未在本轮全面复现实现。

该方法把 SIM(3) 等变网络结构与 diffusion 结合。对本地固定底座、有限可达域、接触动力学的启发是：应明确被假定的群作用以及观测/动作怎样随之变换，不能仅移动物体就宣称整个机器人系统满足全局对称。将其列入结构基线范围，实施前仍需接口与资源核查。

### R07｜R2RDreamer：几何一致增广不是廉价图像编辑
**R2RDreamer: 3D-aware Data Augmentation for Spatially-generalized 2D Manipulation Policies**，arXiv:2606.17040v1，2026-06-15。  
来源：https://arxiv.org/html/2606.17040  
阅读位置：摘要、3节的3D共编辑与视频补全。

它联动编辑三维观测和末端轨迹，再经遮挡感知投影及视频模型补全 RGB。即使最终训练的是二维视觉策略，准备链仍有额外几何与生成依赖。本项目已有可控仿真与采集链，优先复用实际执行数据更符合当前约束；引入该链需另计数据准备、模型资源、失败率和验证成本。

### R08｜Equivariant Diffusion Policy
**Equivariant Diffusion Policy**，arXiv:2407.01812，v3 2024-10-15；作者页面注明 CoRL 2024。  
来源：https://arxiv.org/abs/2407.01812  
阅读范围：作者摘要、版本与会议记录。

论文分析 SO(2) 与6DoF控制中的等变性条件，并把结构用于 diffusion 去噪。它是“结构化策略优于单纯数据扰动”这一思路的重要参照。当前项目若探索等变性，必须定义作用对象和适用条件；本轮不据摘要声称已审完其全部架构或成本。

### R09｜robomimic 的系统性经验：闭环能力不能由训练 loss 代替
**What Matters in Learning from Offline Human Demonstrations for Robot Manipulation**，arXiv:2108.03298v2，2021-09-25。  
来源：https://arxiv.org/html/2108.03298v2  
阅读位置：摘要、研究设计与主要讨论。

研究指出示范质量、观测空间、算法选择以及训练目标与评测目标不一致等因素会影响结果。它支持本项目把基线学习能力、完整任务成功率和固定模型选择规则单独验收，而不是用 validation L1 降低证明 CubePlace 已学会。它不证明当前随机视觉骨干就是零成功的唯一原因。

### R10｜UMI：相对轨迹不是当前项目首次提出
**Universal Manipulation Interface: In-The-Wild Robot Teaching Without In-The-Wild Robots**，arXiv:2402.10329v3，2024-03-06。  
来源：https://arxiv.org/abs/2402.10329  
阅读范围：作者摘要与版本信息；具体 relative/delta 操作顺序另由 R02 核对。

UMI 明确将 relative-trajectory action representation 和推理时延匹配作为策略接口的一部分。RC0 的价值应定位在本地任务和严格条件下的表示复验，而非首次发明相对动作。新方法应回答在此基线之外多解决的具体问题。

## 3. 新颖性与可实施性对照

| 拟主张 | 已有相关工作 | 本项目仍需证明什么 |
|---|---|---|
| 相对动作改善泛化 | R02、R10 | 相同信息/资源下的独立队列效果；不能单独称新方法 |
| 局部交互比全局轨迹更有效 | R03、R05 | 局部有效性是否可检验，是否真优于简单相位/配对对照 |
| 在物理坐标中约束动作 | R04 | 不同的信息假设、约束对象、机制与成本收益 |
| 结构化几何归纳偏置 | R06、R08 | 固定机器人下成立的作用范围、实际任务收益 |
| 几何增广提高空间响应 | R05、R07 | 观察/动作联合一致、执行可行、尝试成本公平 |
| loss 改善即控制变好 | R01、R09 不支持此简化 | 部署路径与闭环主终点的实际证据 |

## 4. 当前推荐，不是性能排名

近期采用：已有 ACT 小模型、经审计的动作表示、共同采样、正确的来源/暴露账本。近期复验：RC0 的独立队列表示收益。近期只设计而不自动发车：部署路径、chunk 有效性与 train-only 权重的窄候选。

暂不默认引入：完整对象位姿感知、语言/大模型、点云策略迁移、视频生成增广或实机。理由是这些会改变当前输入、工程与预算边界；不是宣称它们理论上不适用或硬件上绝对不可能。

## 5. 在方法冻结前的最后一次定向核查

针对候选章程的精确关键词与最接近方法做更新检索，记录日期、版本、比较接口和无法核查项。输出必须是“差异成立/仅基线价值/证据不足”之一，不能仅列论文数量。

若要引用具体效率、成功率、模型大小或显存，必须进一步阅读对应实验设置并核对分母与依赖。本包刻意不将不同 benchmark 的作者成功率放在同一排行榜，也不将外部文献当成本机代码已通过验收的证明。
