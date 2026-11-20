# 文献深研与方法决策

文献选择遵循“与本地教师合同匹配优先、原始论文优先、实现改动最小优先”的原则。ACT 与 Diffusion Policy 定义当前 Pareto 两端；Consistency Policy 证明少步蒸馏可显著减少推理延迟，但其 EDM teacher 与本地 DDPM-100 不同；OneDP 与本地 100-step epsilon-prediction DDPM 最匹配，是首要蒸馏方法参考；One-Step Flow Policy 代表更长期的无外部教师路线，但不应在当前阶段替换已经验证的 Diffusion teacher。

## 五篇核心文献

| 工作 | 核心意义 | 与本项目匹配度 | 本阶段处置 |
|---|---|---|---|
| ACT（Zhao et al., RSS 2023） | action chunking；Transformer + CVAE | 高：本地轻量端点 | 保留为 compact-student 思想来源；其 checkpoint 已作为 Pareto 端点被测 |
| Diffusion Policy（Chi et al., RSS 2023 / IJRR 2024） | 多模态 action diffusion | 极高：当前合格教师 | 冻结为质量教师（DDPM-100、epsilon、squaredcos_cap_v2） |
| Consistency Policy（Prasad et al., 2024） | consistency distillation 加速扩散策略 | 中 | 参考，不作首选实现 |
| One-Step Diffusion Policy（Wang et al., ICML 2025） | DP → 单步生成器，score/KL distillation | 非常高 | G05 方法学首要参照（但**不是**本版协议的实现） |
| One-Step Flow Policy（Li et al., 2026） | 从零 self-distillation，无外部教师 | 中长期 | 不在现在切换主线 |

## 本地兼容性判断

- **OneDP 最匹配**：它明确讨论 100-step discrete DDPM + epsilon prediction，并在离散时间蒸馏中使用 diffusion timestep `[2,95]`——与本地教师合同（`num_train_timesteps=100`、`prediction_type=epsilon`、`beta_schedule=squaredcos_cap_v2`）高度相符。
- **CP 不优先**：其方法建立在 EDM teacher / CTM 路线上；直接移植会连 teacher formulation 一起改变，不是一个 loss 开关。

## OneDP-S 与 OneDP-D，以及为什么本版不实现

原论文中 OneDP-S 同时训练 action generator 与 generator-score network，并保持预训练 teacher score network 冻结；OneDP-D 省掉辅助 score network，训练结构更简单，但确定性版本可能略弱。

两个都不作为 G05 第一版的原因：

1. **显存**：RTX 5060 Laptop 只有 8 GB，而 G04 已经出现过 CUDA OOM。teacher + generator + score network + optimizer + activations 同时驻留不现实。
2. **目标错配**：OneDP 的 generator 与 generator-score network 从预训练 Diffusion 网络的结构和权重 warm-start，所以它首先解决的是**采样步数与延迟**，不会天然把 266M 参数变成 50M 参数。它即便成功也只能叫 `DELIVERED_ACCELERATED_POLICY`。

因此 G05 的第一版是 **PARAMETER_COMPRESSION**：先回答“能否做小且好”，而不是先回答“能否让原来的大模型单步运行”。只有 compact 蒸馏明确失败后，才考虑把 OneDP-D 作为 ACCELERATION_ONLY 科研支线。

## action-target distillation 的声明边界

本版实现的 loss 是：

```text
L_BC = SmoothL1_masked(a_S, a_E)
L_KD = SmoothL1_masked(a_S, a_T)
DISTILLED: L = 0.5 · L_BC + 0.5 · L_KD
BC_ONLY:   L = L_BC
```

它必须而且只能被称为 **teacher-action supervised policy distillation baseline**，因为在协议 `claims` 中显式登记为：

- `is_onedp_reproduction = false`
- `distribution_matching = false`
- `uses_score_network = false`
- `uses_kl_gradient = false`
- `cache_character = fixed_target_distillation, not distribution preservation`

缓存只保存教师对注册窗口的一次采样结果，因此它牺牲了教师完整的多模态分布：任何结论都不能写成“保持了教师的分布”。

## 未来结构压缩

2025 年面向端侧的 Diffusion Transformer 压缩工作把 consistency distillation 与 learnable pruning 联合起来并在 Jetson Orin NX 上实测，说明“减少采样步数”和“减少参数/算力”本来就应该被当作两个独立问题。如果 G05 的质量门通过但尺寸门不通过，正确的下一步是**新的结构压缩/量化版本**，而不是把同一版协议的门放宽。
