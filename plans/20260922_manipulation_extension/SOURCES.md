# 开源资源核查与采用建议

核查日期：2026-09-22。只读联网调研；未下载数据、权重或依赖，未验证本机安装。以下 main/master/latest 链接是调研入口，**不是已冻结的依赖版本**。实现时记录精确 commit、安装包版本、资产/数据哈希和许可；代码许可不能自动覆盖所有外部资产和数据。

## 1. robosuite：MuJoCo 任务与控制参考，备用后端首选

- [官方仓库](https://github.com/ARISE-Initiative/robosuite)
- [任务文档](https://robosuite.ai/docs/modules/environments.html)
- [安装与 Windows 指引](https://robosuite.ai/docs/installation.html)
- [Stack 源码](https://raw.githubusercontent.com/ARISE-Initiative/robosuite/master/robosuite/environments/manipulation/stack.py)
- [PickPlace 源码](https://raw.githubusercontent.com/ARISE-Initiative/robosuite/master/robosuite/environments/manipulation/pick_place.py)
- [许可](https://github.com/ARISE-Initiative/robosuite/blob/master/LICENSE)

提供 Lift、Stack、PickPlace、NutAssembly 等操作；Stack 包含两块物体、抓取和堆叠阶段。PickPlace 是分箱类任务，不能把现成 Can 任务直接称为方块放到任意桌面标记。

官方主要支持 Linux/macOS，另有 Windows 故障处理说明。因此“都用 MuJoCo”不等于无缝安装。本项目若采用，先在模块独立环境验证双相机离屏渲染和控制，不按文档在 C 盘根目录、全局环境或只读 lerobot 中修改文件。需主机改动才能解决时，报告具体阻塞。

采用判断：优先参考成功判据/观测控制，作为原机械臂扩展受阻时的 Panda 路线。更换机器人后不能声称只改变了任务。

## 2. robomimic：现成数据与外部学习复现

- [官方数据目录](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html)

包含 Lift、Can、Square 等。PH 每任务 200 条成功人类示范，MH 每任务 300 条；MG 的 Lift/Can 来自多个 SAC checkpoint，是混合质量机器数据。raw 数据需要后处理提取观测，不能假定自带当前双相机图像。

当前文档把数据与 robosuite v1.5.1 关联，并说明早期 offline_study / v1.4.1 版本可能不同。复现必须同时锁数据和环境版本。

采用判断：可做读取/训练 sanity check 或独立外部基准；PH/MH 不纳入要求 `simulation_expert` 的主采集池。MG 也需要单独审计质量和来源。它不是原 SO100 CubePlace 可直接使用的数据。

## 3. Meta-World：轻量动作空间与脚本专家参考

- [官方仓库](https://github.com/Farama-Foundation/Metaworld)
- [任务表](https://github.com/Farama-Foundation/Metaworld/blob/main/metaworld/env_dict.py)
- [pick-place 专家源码](https://github.com/Farama-Foundation/Metaworld/blob/main/metaworld/policies/sawyer_pick_place_v3_policy.py)
- [pick-place 环境源码](https://raw.githubusercontent.com/Farama-Foundation/Metaworld/main/metaworld/envs/sawyer_pick_place_v3.py)
- [许可](https://github.com/Farama-Foundation/Metaworld/blob/main/LICENSE)

提供 push、pick-place、drawer、button 等任务，当前任务 ID 为 v3。已核对专家动作是三维末端位移加抓取力度；专家读取手、物体和目标位置。环境允许高于桌面的目标，专家到达后保持抓取，不能视为稳定释放协议。

采用判断：借鉴 `simulation_expert` 有限阶段和四维接口；不把其状态观测直接交给视觉学生，也不把其原生成功率与自定义 CubePlace 混报。本次未验证其 Windows 渲染。

## 4. ManiSkill：丰富任务和自动数据，当前机器的次选

- [官方项目](https://www.maniskill.ai/)
- [桌面双指任务](https://maniskill.readthedocs.io/en/latest/tasks/table_top_gripper/index.html)
- [系统支持](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html)
- [PickCube 源码](https://raw.githubusercontent.com/haosulab/ManiSkill/main/mani_skill/envs/tasks/tabletop/pick_cube.py)
- [许可](https://github.com/mani-skill/ManiSkill/blob/main/LICENSE)

任务库包含 PushCube、PickCube、StackCube、PegInsertionSide 等，可参考示范生成能力。源码提供 SO100 适配，但已有 Panda 的规划器/示范不等于 SO100 也有相同支持，使用前逐项核验。

PickCube 判据是物体接近目标且机器人静止，不要求松爪；目标可在空中。目标 marker 在默认隐藏对象列表里，额外观测含 goal_pos 和 is_grasped。故 RGB 适配必须明确目标可见性、真值字段边界，并为释放放稳另定义任务。

官方支持表列 Windows/NVIDIA 为 CPU 仿真和渲染可用、GPU 仿真不可用；WSL 行也不提供 GPU 仿真/渲染支持。不要把迁到 WSL 当成本机现成解法。采用判断：有价值的参考/未来后端，本轮不重构项目到 SAPIEN。

## 5. MimicGen：后续扩数据候选，保留谱系

- [官方快速入门](https://github.com/NVlabs/mimicgen/blob/main/docs/tutorials/getting_started.md)
- [自定义任务接入](https://github.com/NVlabs/mimicgen/blob/main/docs/tutorials/datagen_custom.md)
- [许可](https://github.com/NVlabs/mimicgen/blob/main/LICENSE)

官方流程从少量源人类示范开始，利用物体相对阶段和任务接口生成新数据；自定义任务需要物体 pose、末端 pose、阶段终止信号等接入。它不是直接提供任意任务的无源专家。

采用判断：首版脚本专家足够时不增加该依赖。以后如用脚本专家的源轨迹接入，应作为待验证适配而非官方已保证功能；如用公开人类源数据，明确派生谱系及来源组。固定尝试预算，不能直接沿用“持续生成直到成功数足够”的默认方式而隐去失败率。

## 6. 模型：延续 ACT，Diffusion 作后续验证

- [ACT 官方实现](https://github.com/tonyzhaozh/act)
- [Diffusion Policy 官方实现](https://github.com/real-stanford/diffusion_policy)

两者可作为结构和训练实现参考；本项目已具有这两个策略家族的实践，首轮没有必要增加第三个模型家族。新增任务动作/本体状态维度、处理器和数据分布不同，需要创建对应配置与新 checkpoint，不能只修改旧 checkpoint 的元数据。

本次未寻找可直接宣称兼容原 SO100 CubePlace 的预训练模型，也没有此兼容性证据。初期从一致初始化训练，更容易解释数据分配的影响。大模型预训练迁移是另一个实验因素，留到任务和数据链路稳定之后。

## 7. 实施前仍需核验

本机新环境能否离屏渲染；原 SO100 资产许可和可再分发边界；夹爪真实接触与三维工作空间；模块内新依赖版本组合；图像中目标是否清楚；实际专家合格率；ACT 显存与训练速度。上述未知不会阻止当前规划交付，但不能提前写成实现验收通过。
