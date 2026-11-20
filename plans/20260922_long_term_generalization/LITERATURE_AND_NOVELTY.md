# 方法近邻与新颖性边界

检索日期：2026-09-22。核查层级：原论文条目/摘要、会议论文库或作者项目页。
这是针对计划的初步查新，不是系统综述；未完成所有方法细节和消融精读，不声明候选M1具有新颖性。

| 工作 | 一手来源 | 与本计划的关系 |
|---|---|---|
| HAN，2021 | [原论文](https://arxiv.org/abs/2103.00375) | 通过手眼关系和动作空间实现空间泛化已有先例；相对动作本身不是新贡献 |
| MimicGen，CoRL 2023 | [PMLR论文](https://proceedings.mlr.press/v229/mandlekar23a.html) | 从少量源示范适配新情境的自动数据生成已形成系统；本项目不能把“自动生成示范”当首创 |
| Efficient Data Collection via Compositional Generalization，RSS 2024 | [会议条目](https://www.roboticsproceedings.org/rss20/p013.html) | 利用组合泛化决定数据覆盖已有研究；单纯更合理分配位置不够构成方法新颖性 |
| Equivariant Diffusion Policy | [作者项目页](https://equidiff.github.io/) | 使用对称性改善策略的样本效率与泛化；需先验证本任务哪些变换满足对应假设 |
| ET-SEED | [作者项目页](https://et-seed.github.io/) | 轨迹级SE(3)等变扩散已有方案；不应把等变约束或相对坐标重命名为新方法 |
| Diffusion Meets DAgger，RSS 2024 | [会议条目](https://www.roboticsproceedings.org/rss20/p048.html) | 模仿学习的分布偏移与专家纠正已有对应方法，且有特定观察/任务假设 |
| Active Incremental Learning of Robot Movement Primitives，2017 | [PMLR论文](https://proceedings.mlr.press/v78/maeda17a.html) | 主动请求示范和置信信息驱动采样并非新概念 |
| DataMIL，2025初稿，2026-06修订 | [arXiv v2](https://arxiv.org/abs/2505.09603v2) | 面向策略表现的数据选择已有强近邻；M1需解释配对空间信号与其目标/成本/信息假设的实质差异 |
| RECALL，2026-06预印本 | [arXiv](https://arxiv.org/abs/2606.23617) | 不确定性指导恢复数据获取及旧能力保留已有研究；不能把主动补失败数据加home回放直接声称首创 |

## 候选差异，而非既成创新

M1拟关注相同底层reset上的home成功/位移失败事件，以减少基本学习不足对空间采样的干扰。
该信号在本项目可由仿真确定性标签获得，但配对平移并不是固定机器人系统的严格对称变换。
需要检验这个条件化信号是否比普通失败率、均匀覆盖和已有数据选择更有信息，以及成本是否合理。

下一轮精读必须回答：

1. 近邻方法是否已经使用条件配对的任务成功差异？如果是，M1应降级为复现/适配基线。
2. 是否仅通过更昂贵的策略查询换来更好数据？所有query与专家成本需计入比较。
3. home预算保留的效果是否可以由普通回放完全解释？需要去配对/去保护等消融。
4. 基本失败地板下，条件化带来的选择偏差是否反而减少学习难例？保留该失败情形。
5. 若差异只是工程协议更严谨，它应作为评测或数据研究贡献，不强行包装为策略架构创新。

最终新颖性判断需要完整阅读、可比基线和独立实验共同支持。此文件不改变S1短程成果已完成的状态。
