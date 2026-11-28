# RT1 红队审稿：W2 稿件（sprint/lanes/paper/manuscript/main.tex @ 1a4ef7f）

审稿人敌意视角逐条攻击。分级：**must-fix**（不处理会被拒或审稿人必抓）/ **should-fix**（显著削弱说服力）/ **nit**（细节）。每条附具体修改建议。

红线核查先行：
- ✅ **S7 未声称跨策略复现**：§4.2 末段明确"no matched control for this result and we draw no conclusion"（11.6–22.6%@40mm 与红线数字一致）——合规。
- ✅ **REL 臂无结论**："we draw no conclusion about relative actions from it"（home 0.0–2.0%）——合规。
- ✅ **混合硬件已披露**：§2.5 + Limitations 双处——形式合规，但披露引出一个实质性漏洞，见 M1。

---

## MUST-FIX

**M1. 宽/窄量程跨评测硬件对比，但 Discussion 把差异归因于量程宽度（因果 claim 超出设计）**
Table pubmatched 把 matched-range 与 wide-range 并排呈现，Limitations 自承两行在不同评测硬件上跑出。然而 Discussion "Why the range matters" 断言"伤害来自过大的不一致平移""wide range 的 follow–precision trade-off 是该条件的性质"——这是跨硬件的因果归因。96.2% 的 control 一致性只刻画了 control 单臂、且 3.8% 的不一致噪声地板从未传播到对比中；remedy 臂跨硬件一致性完全没有数据。审稿人只要看到 Limitations 这句话再回看 Discussion 的因果语气，必杀。
*修改建议*（三选一，按成本排序）：① 在同一硬件上重评 wide-range 行（最干净，Kaggle/AMD 成本数小时）；② Discussion 该段降级为"consistent with / suggests"，删除机制性断言，加一句噪声地板定量讨论（3.8% 不一致相对 36pp 效应虽小，但须明说 control-only）；③ 若留跨硬件对比，在 Table pubmatched 标题行加 † 标注两行异源。

**M2. 动机场景（joint/重装夹具）在公开基准的对策评测中缺失**
引言的动机是 re-fixturing——块与目标一起动（joint）。但 §4.1 公开基准对策评测与幅度扫描全部为 goal-only，joint 只出现在现成检查点的诊断里。也就是说：论文最核心的生态场景，在最强的对策证据（matched-range effective）上完全没有覆盖。审稿人会问"你的药治不治你主诉的病"。
*修改建议*：补 matched-range 臂的 joint 72px 评测（每种子 100 初态 × 4 方向，约 12 格，Kaggle ~2h，成本 $0）；若冲刺期内不做，必须在 Limitations 显式承认"remedy 证据仅限 goal-only，joint 未测"并解释为何 goal-only 是 joint 的下界/上界（若有论证）。

**M3. 臂平台基线的 pilot 泄漏方向未分析：test 状态上选训练预算 + 首种子即 pilot 模型**
Limitations 披露了"40k 预算从 pilot 曲线选出、pilot 用的是后面正式评测同 50 个初态、第一个训练种子就是 pilot 模型本身"。披露不等于免责：这是教科书式的选择偏差——基线 home 成功率被高估，而 home 成本（−24pp）是 varied-goal 判定的关键输入。偏差方向是**高估基线 home → 高估对策的 home 代价**，恰好影响"partially effective"的核心判据。
*修改建议*：正文/Limitations 加一句偏差方向与量级的分析（例如 pilot 曲线在 40k 处平台的平坦程度、换 20/30k 预算结论是否翻转）；更干净的做法是明示"判定对预算选择的敏感性"或承诺用留出状态复测基线 home。

---

## SHOULD-FIX

**S1. Wilson 区间把同策略 rollout 当独立样本**
三个训练种子共享的表格若以 rollout 为单位池化算 Wilson 95% 区间，忽略了同种子内相关性——区间反保守（过窄）。判据本身用 per-seed 符号一致性是对的，但图表里的区间会给审稿人错误的精度印象。
*修改建议*：核对每个 Wilson 区间的池化单位；凡跨种子池化处改为 per-seed 区间或 cluster 调整，或在图注注明"区间为 binomial 名义精度，不含种子间方差"。

**S2. 判定规则的敏感性未展示**
20pp/10pp/5pp 阈值已注册、合理，但 n=3 下审稿人必问"阈值动一点结论翻不翻"。例如 matched-range hold-10 home 代价若恰在 5pp 边界附近，verdict 对阈值选择敏感。
*修改建议*：加一段三行的敏感性说明：各判定量与最近阈值的距离（如 home −1.0pp vs 5pp 上限、follow +35.3pp vs 20pp 下限——这些余量很大，写出来反而是加分项）。

**S3. 非单调幅度依赖"unexplained"——P9 新数据已提供部分解释**
稿件写"highest at 48px — which we leave as an unexplained observation"。P9（16/32/64px，刚交付 PR #60）显示 32px 才是全扫描最高点（0.51–0.57）、64px 回落，且亚像素假说严格判据未过但方向性支持——非单调性比稿件呈现的更复杂。
*修改建议*：P9 合入后引用其数据更新该句；至少在 Discussion 加"perceptual quantization at sub-pixel displacements may contribute, but a registered test of this hypothesis did not pass its criterion (2/3 seeds)"——这比"unexplained"更诚实也更有趣。

**S4. 未与架构类方法（transporter/equidiff）划清边界**
Related Work 引了等变架构但不解释为什么不做对比。审稿人会问"既然改架构能内建等变，你的数据对策优势何在"。
*修改建议*：Discussion 加 2-3 句：数据层对策与架构层对策正交、可组合；本文界定在"零架构改动、零额外演示成本"的实操场景；架构对比留给未来工作。

**S5. 专家演示丢弃率未报告**
"conditions the expert could not complete were dropped"——丢弃率若随臂/目标位置变化，varied-goal 与 home 臂的演示分布就有系统性差异，污染"等预算"对比。
*修改建议*：报告各臂/各目标位置的丢弃率；若均匀则一句话即可消除疑虑。

**S6. 评测种子集不可复现**
"100 paired initial states"未给出种子编号/生成方式（实际为 seeds 3000–3383 固定集）。同样，arm 平台 50 初态的来源未述。
*修改建议*：方法节加种子范围或生成器参数一句话。

---

## NIT

**N1.** "off-the-shelf checkpoints fail at both locations"（abstract）语气偏强——diffusion 在 12px 有 0.79 追踪增益、VQ-BeT 12px 有非零 follow；"fail"指完成任务层面。建议 abstract 改"complete the task at neither location at a usable rate"。

**N2.** Colab 控制臂的 GPU 型号未写（"a Google Colab GPU runtime"——T4？）；硬件披露节三种硬件两种具体一种模糊，不一致。

**N3.** matched-range 72px 评测点处于训练量程边缘（±74.7 env px 内 72px），abstract "effective" 的 follow +35.3pp 是边缘幅度数字；正文有幅度扫描支撑，但 abstract 未提示该数字对应的幅度。建议 abstract 加"@72px"。

**N4.** "stale remains possible and is merely rare"（abstract）——"merely rare"口语化，且摘要此处逻辑跳跃（先说不能同时满足、再说 stale 罕见），建议重写为"there stale is geometrically possible but observed only rarely"。

**N5.** 声明区全占位符（Data availability 等）——投稿前必须填，尤其代码/数据可用性是可复现性审稿第一项；建议现在就起草仓库+归档 DOI 预案。

---

## 总评

稿件的披露纪律整体很好（pilot 泄漏、硬件异源、post hoc 阈值分析都自己写了），这让红队的主要火力集中在**披露的后续处理**上：披露了但 Discussion 的因果语气没有相应降级（M1）、披露了但偏差方向未分析（M3）。最大的实证缺口是 M2（joint 对策缺失）——好消息是它可以用 $0 Kaggle 额度在 ~2h 内补上，且 PUB 线已具备全部基础设施。三个 must-fix 中没有致命伤，全部可在冲刺内修复。
