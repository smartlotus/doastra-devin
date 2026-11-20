# 人类可读的长期研究计划（2026-10-03 起）

后续研究不再围绕某一个算法名称展开，而围绕“质量—延迟—模型体量”三目标 Pareto 前沿展开。现有证据已经给出两个极端：ACT 快且小但空间泛化不足（home 72% / shifted 39% / 最差 8%），Diffusion 稳健但慢且大（home 76% / shifted 68% / 最差 64%、1.65 s/chunk、266.6M）。下一阶段的核心科学问题是：**能否将高质量 Diffusion teacher 的空间行为迁移到一个 ACT 级别或更小的 compact policy，并通过同架构 BC_ONLY 对照证明蒸馏本身是否必要。**

## 长期目标

交付一个在 PushT 空间扰动下仍保持可靠任务能力、推理足够快、模型足够小、可独立复现的视觉运动策略。空间泛化是**质量约束**，不是独立支线；蒸馏是**条件性手段**，不是目的。

## 当前证据（全部实测，非估计）

| 端点/基线 | 参数量 | 权重 | p95 延迟 | 峰值显存 | home | shifted macro | 最差条件 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACT A0 | 51.55M | 196.6 MiB | 30.1 ms | 0.241 GiB | 72% | 39% | 8% |
| Diffusion DDPM-100（teacher） | 266.55M | 1016.8 MiB | 1668.5 ms | 1.224 GiB | 76% | 68% | 64% |
| DDIM-25（同权重，少步） | 266.55M | ≈1016.8 MiB | — | 同量级 | 84% | 56% | 48% |
| CompactACT-2F（结构探测） | 18.75M | 75.0 MB | 13.54 ms | 98.0 MiB | 未测 | 未测 | 未测 |

三个必须一起读的口径：

1. G03 是**现成系统选型**，不是 ACT 与 Diffusion 架构家族的普遍因果比较（原始训练 split/recipe 不在本仓库）。
2. G04 证明“可以让它快很多”，**没有**证明“可以把它变成小模型”——两个少步候选都是同一套 266.6M 网络。
3. CompactACT-2F 那一行只有结构测量；**这个模型是随机初始化**，闭环成功率不存在。实测吞吐 2.85 updates/s（100-update 工程前缀，2.85 为测量值），5000 updates 约 0.49 GPU 小时/实例。

## 研究假设

H1（主）：在相同数据、相同输入信息合同、相同训练预算下，compact student 从冻结 teacher 的动作目标中获得的**空间鲁棒性**显著高于同架构纯 BC 学生。

H0（对照，必须一起测）：compact student 的**架构与数据本身**已经足够，教师监督不带来可测量的质量增益。

两个假设都是好结果：H1 成立 → 条件性蒸馏被证明有必要；H0 成立 → 直接交付 compact BC，关闭蒸馏支出。**不允许只跑蒸馏臂**。

## Compact student 路线

`CompactACT-2F`：共享 ResNet18（ImageNet 初始化）+ 两帧时间融合 + 4 层 encoder/4 层 decoder、hidden 256、FFN 1024、8 heads，chunk 16、executed 6。输入必须与教师一致：两帧观测、两台 RGB 相机、5-D state、horizon 16、executed chunk 6。

**不能让一个 1 帧学生与 2 帧教师比较后，把性能下降全部归因于“模型压缩”。**

## 蒸馏条件

- 第一版只做 teacher-action supervised policy distillation：`L = 0.5·SmoothL1_masked(a_S, a_E) + 0.5·SmoothL1_masked(a_S, a_T)`，所有尾部 padding 必须 mask，比较在**反归一化后的物理动作空间**，teacher 权重 `requires_grad=False`，教师输入不得出现 object/target 真值。
- `α=0.5` 在正式闭环结果出现之前冻结；若认为不合理，应在 CPU/小 prefix 阶段一次性改版本号，而不是看完成功率后调参。
- Teacher target 离线缓存：`teacher_seed = SHA256(teacher_weight_hash, protocol_id, cache_version, window_id)`，只来自 train split，并做同窗口重采样位一致性检查。
- 该基线必须称为 **fixed-target distillation**，**不得**冒充 OneDP 复现（没有 score network、没有 KL 梯度、不做分布保持）。

## 空间泛化质量合同

学生必须同时满足：home ≥75%、shifted macro ≥65%、最差单条件 ≥50%，且相对**同一批 reset 上**的教师 home / shifted macro 损失各 ≤5pp。空间覆盖为 home + joint x/y ±20mm 全部必须有结果。不允许用 home 平均值掩盖方向性失败。

## G05 → G06 → G07

```text
G05  开发轮（本轮之后的阶段）：
     teacher cache → 同种子 pair pilot → 四实例 5000 updates → 共享 reset 评测 → 自动门
G06  独立确认：只带一个获胜策略、全新 reset、教师同跑、结果前完成功效冻结
G07  交付：MODEL_CARD + 部署包（只有同时过质量+速度+大小门才叫 DELIVERED_COMPACT_POLICY）
```

## 负结果如何收口

| 观测 | 决策 |
|---|---|
| compact BC_ONLY 已达全部质量+轻量门 | 直接部署 BC；关闭蒸馏 |
| BC 失败、DISTILLED 达标且两个种子方向一致 | 推进蒸馏路线，进入 G06 |
| 两者都轻量、都低于质量门 | 改进教师/训练信息合同；不要继续压缩一个学不会的学生 |
| DISTILLED 只比 BC 好一点但仍远低于绝对门 | 记录科研正向效应，`DEV_RESULT_NOT_PRODUCT_QUALIFIED` |
| 质量够但参数 >60M / p95 >50ms | 不能叫 compact；进入结构压缩/量化新版本 |
| checkpoint/source/preprocessing/hash 漂移 | 回退工程修复，禁止解释科学结果 |
| 8 GB 无法可靠训练 | `NOT_ADMISSIBLE_WITH_CURRENT_RESOURCES`；不偷减必要对照 |
| compact 蒸馏明确失败 | 才考虑 OneDP-D 作为 **ACCELERATION_ONLY** 科研支线 |
| teacher 在 fresh reset 上突然失去质量 | 回到 teacher improvement，不再蒸馏 |

模型质量够、参数够小但空间 macro / 最差条件不达标 → 不允许用 home 平均掩盖泛化问题。

## 论文主张边界

可以主张：在一个高质量但昂贵的 Diffusion visuomotor teacher 与一个快速但泛化不足的 ACT 类学生之间，教师监督能否在严格受控的数据、输入信息与训练预算下，把空间鲁棒性迁移给一个显著更小、更快的策略。

不可以主张：ACT 与 Diffusion 谁更好的普遍排名；本文提出新的空间泛化算法；OneDP 复现；实机可用性；用一个学生的最好一次代表方法。**S1 短程论文已完成，不等于长期方法已被独立支持。**
