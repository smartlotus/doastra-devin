# 研究支线 A｜计划采纳与续接价值约束的执行方法

## 用户版长期规划书

版本：v2.0｜日期：2026-11-12｜命名空间：AB-A｜状态：新合同规划，当前不发车

## 1. 一句话判断

A 线已经完成“候选定义 → 工程接口 → 完整机制矩阵 → 成对局部干预”的一轮闭环，但没有完成方法有效性证明。最强证据是 A03 在两个固定 FTE head 上出现 23 次 H6 rescue、1 次反向结果；最强限制是 A04 的局部单动作监督标签只有 26 ties、2 个 CONTINUE-positive、2 个 REPLACE-positive 和 2 个 missing，两种 seed 的 validation 都没有超过 zero predictor，因而 A04 为 INCONCLUSIVE，A05–A07 关闭。

当前 A-CPR 只能被描述为“有必要的局部信号，机制尚未识别，完整计划价值和部署收益尚未证明”。不能把 A03 直接写成因果，不能把 A04 改写成 learned gate 成功，也不能在旧合同内补采直到出现正结果。

## 2. A 线长期目标

冻结基础策略权重，只改变执行器在固定 query opportunity 处的计划采纳决定：

- 继续执行仍然合法、时间对齐的旧动作尾部；或
- 采纳刚生成、同样合法且已经对齐的新动作计划。

核心区别不是“少查询”或“动态 chunk 长度”，而是在一次新计划已经产生且查询成本已经支付后，判断替换是否会破坏已有动作进程。输入必须只来自部署可用的 RGB、关节、已执行动作、计划年龄、剩余长度和新旧计划差异；不能使用物块真值、目标真值、成功标志、未来帧或 privileged state。

主科学估计量必须是完整序列价值，而不是一个孤立首动作的标签：同一保存状态下，完整合法新 prefix 与完整合法旧 tail 在同一后续 query clock 和 deadline 下的完整任务成功差异。

## 3. 当前证据的精确读法

### A03 描述性机制矩阵

A03 contract b5f666… 完成 288/288 units：24 个 physical roots、6101/6102 两个固定 head、H6/H1/TE/RDE/PACE/H6-shadow 六个 arm；95 success、181 valid policy failure、12 invalid initial、0 unknown/not-run。H6 为 6101: 13/23、6102: 11/23；H1 为 0/23、2/23。配对结果为 23 次 H6 rescue、1 次 H1-only loss、1 次 both-success、其余 both-failure/invalid。

所有 discordance 首次出现在 control 1，之前 input/integration 相同；H6-shadow 与 H6 对应轨迹相等。H6 rescue 的 motion summary 显示 target increment 与 H1 不同，TE/RDE/PACE 在 H6 rescue 子集上也有成功。但这仍然混合了 plan replacement、motion scale、chunk truncation、query schedule 和闭环累积，不能做独立二项显著性或唯一机制归因。

### A04 局部干预实验

A04 在 16 个 training roots、control 7 和 65 两个 cut 上保存相同状态，分别执行 CONTINUE 与 REPLACE 的第一步，然后在各分支自己的观察上继续使用共同 reference clock。32 个 slot 中 26 ties、2 个 CONTINUE-positive、2 个 REPLACE-positive、2 个因 parent success 提前发生而 missing。四个 non-tie 只覆盖三个 root，不能视为 n=4 独立样本。

两个 seed 各 1,000 updates。validation zero-predictor MSE 为 0.285714；seed1961 和 seed1962 分别为 0.290969、0.297972，paired validation gain 均为 0。A04_CLOSEOUT_001 的状态是 A04_INCONCLUSIVE_CLOSED_AT_THIS_VERSION；没有额外 collection、换 split、追加 seed 或 A05 evaluation 的授权。

A04 证明了 journal 可审计和局部结果可记录；没有证明完整 new prefix 对 old tail 的价值，也没有证明 repeated learned intervention。root09/root14/root16 的少数案例只能作 post-hoc diagnosis，不能成为主结果。

## 4. 推荐的下一步：换 estimand，不补采旧版本

### A0：证据锁定与新颖性复核（CPU/只读）

冻结 A03/A04 的原始 archive、journal、hash、失败成本和当前 interpretation；写入 claim ledger：

- 已成立：native 输入、restore、shadow、STOP/resume 工程资格；A03 的必要信号；A04 的局部 label 可审计。
- 未成立：A-CPR 方法收益、完整 prefix 价值、机制因果、跨策略/跨任务泛化。
- 已关闭：当前 A04 版本的 gate training、A05–A07、未资格的 BCP-FTE baseline。

完成 direct-prior matrix，至少记录 PACE、BCP、RDE、DEHP、TAS 的同一问题、输入、决策时刻、监督信号、query cost 和剩余差异。若先例已经覆盖 persistent plan selection + 同状态 paired supervision，候选降级为复现/边界研究。

### A1：新机制审计（零新训练，优先复用已接受 archive）

先对 A03/A04 journals 做 outcome-independent audit，按 root 分组输出：

- first divergence control；
- action magnitude、direction、angle、late-target range；
- query schedule、chunk truncation 和 plan age；
- envelope violation、forced choice、parent success；
- 部署可用视觉/本体特征与真值字段分开；
- 每个解释在 root cluster 上的可预测性和缺失比例。

control 7 和 65 必须作为不同 phase strata，不能把两者合并成单一 plan-age 结论。A04 的 four non-ties 只作机制案例，不回流模型选择。

### A2：full-prefix value pilot（新的合同和新的 roots）

只有 A1 写清变量和可验证预测后，才冻结新 contract。最小可辨识设计是同一 cut 的四分支：

1. complete old tail；
2. complete legal new prefix；
3. new plan 的 single first action；
4. no-op/previous-action control（只有在动作包络和原生接口允许时）。

四分支从同一 restored state 出发；后续使用相同绝对 query clock、相同 deadline、相同 success predicate 和相同 action envelope。任何 branch 的 invalid initial、parent success、timeout、envelope refusal 都保留为预注册 competing outcome。主终点是完整任务 success(new prefix) − success(old tail)，first-action 只作区分“首步效应”和“整段序列价值”的次终点。

cut 选择必须在看 outcome 前冻结；每个 root 只进入一个 phase 或显式按 phase 分层。主分析以 root 为 cluster，使用 paired randomization 或 cluster bootstrap；不能把多个 cut、多个 branch 或同一 root 的多个窗口当独立样本。先用历史 A03 分布做 power simulation 再决定新 roots 数量，不从 A04 的 16 roots 倒推出充足样本。

A2 只有在出现足够的 non-zero labels、root-level variation 和 held-out 可识别性时才允许进入 predictor；如果 new prefix 与 old tail 的差异仍接近全 ties，直接关闭当前 A-CPR mechanism claim。

### A3：held-out value predictor（条件执行）

如果 A2 通过，使用 root-level train/validation/held-out split 训练两个固定 seed 的轻量 predictor。输入只能是部署可用特征，标签是 A2 的完整序列价值。validation 必须超过 zero predictor；held-out 必须预注册，不可看结果后换 roots、cut、threshold 或模型。

训练预算、参数上限、loss、class/label weighting 和停止规则写入新 contract。不得把 A04 的 outcome-driven local labels 与新 full-prefix labels 混合。

### A4：开发基线与独立确认

通过 A3 才比较 H6、H1、TE、RDE、PACE 和 candidate。所有方法在相同 query opportunity 和总预算下比较，同时另报各自 native schedule 的成本曲线。候选至少满足：相对最强可比 baseline 的预注册实用增益、每个基础 head 无明显保持损失、query/latency 不超过预算。

确认集必须是新的物理 roots；至少三个 predictor seed，最好有两个独立基础 policy。只有两个固定 FTE head 时，结论只能写成固定端点结论，不能称 policy family generalization。第二任务只有在 PushT 上通过后再启动，并且必须先完成该任务自身 teacher/baseline qualification。

## 5. 论文 A 的证据结构

论文只有在 A3/A4 通过时才写正向方法主张：

1. 直接先例与 A-CPR 的最小差异；
2. full-prefix value estimand 与 state restore 合同；
3. 机制审计和四分支 pilot；
4. 同预算强基线与成本；
5. held-out root-level result；
6. action magnitude/direction/contact/visual-proprio ablation；
7. 失败、invalid、missing、unknown、envelope refusal；
8. 独立确认和第二策略/任务；
9. 复现包、hash、代码和许可。

若 A3/A4 不通过，论文 A 的可用题目范围是“Fixed-clock paired plan replacement exposes a measurable but non-identifiable local signal in native PushT”或等价的负/不确定性研究；不能写“我们的 gate 提升了闭环成功”。

## 6. 停止规则

- 新 full-prefix estimand 没有 non-zero variation 或 held-out predictor 不优于 zero predictor；
- gain 可由 query count、action scale、简单 smoothing、RDE 或 PACE 解释；
- 只能依赖真值字段或 outcome-derived selection；
- restore、observation alignment、action envelope 或 RNG 不可复现；
- 需要通过扩大 A04、换 seed、换 split、调 threshold 来挽救；
- BCP 仍无算法源码/资格却被当强 baseline；
- 新方法只在一个 root、一个 fixed head 或一个 query schedule 有效。

触发任何一项，保留完整证据并将 A 线收口为机制/负结果论文，不再追加同版本数据。

