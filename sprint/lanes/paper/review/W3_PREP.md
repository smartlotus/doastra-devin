# W3 前置：RT1 must-fix 修订草案与数字修复包

**角色声明**：本文件由 RT1 红队审稿人（PUB 线）起草，是**修订建议+数字修复备料**，不是终稿修订。统稿与定稿归 EVID 线（额度恢复后）或用户定夺——审稿人不该自己改自己审的稿子。每条给出可直接套用的替换文字/数据操作，统稿人逐条采纳或驳回。

对象：`sprint/lanes/paper/manuscript/main.tex`（W2 验收版 @ dd6f879 及后续）

---

## ① M1：宽/窄量程跨硬件因果归因 —— 措辞修订草案

**问题**（RT1 M1）：Table `pubmatched` 的 wide/matched 两行评测硬件异源（Limitations 已披露），但 Discussion "Why the range matters" 段作机制性因果断言。

**方案 A（推荐，零成本立即可做）——措辞降级+噪声地板定量化**：

Discussion 该段替换为（草案）：

> In the wide range, image-only shift harms home success, while in the matched range it is neutral. One reading is that the harm comes from large inconsistent translations rather than from inconsistency as such; the label-consistent arm likewise degrades in the wide range, where most training samples show displacements far outside the evaluation range. We note however that the wide- and matched-range conditions were evaluated on different hardware set-ups. The control agrees on 96.2\% of paired first-hit outcomes across the two set-ups, so drift of this size cannot account for the wide-range effects (a 36-point home cost and a 17.8-point follow gain), but the per-arm comparison across ranges is only suggestive, and we do not claim the mechanism causal.

要点：① 因果动词全降格（suggests/reading）；② 96.2% 噪声地板与效应量（36pp/17.8pp）并列，让读者自己判断——效应比噪声地板大一个量级，结论其实稳，但话必须这么说才无懈可击；③ 显式放弃机制因果 claim。

**方案 B（治本，需算力）**：同硬件重评 wide-range 行（P5 CTRL/EQ/INV 3 种子 × 13 格，Kaggle ~6 GPU·h 免费额度）。若冲刺时间允许建议做，做完后方案 A 的第二句起可删除，恢复因果语气。PUB 线可承接，等派遣。

## ② C-16/C-03 数字不符 —— 生成链根因与修复操作

**C-16 根因已定位**：不是数据过期，是**两个不同评测协议同源混用**——
- 表 `baseline_arm.tex` 由 **S5** `final_eval` 生成（eval seeds 61000-61049）：76/78/82%
- 正文宏 `\ArmHomeHomeFirstRng` 由 `s6_controlled_macros()` 从 **S6** cells 生成（S6 协议种子）：74/78/80%

两者都是合法评测，但同一段落里表与正文引用不同协议的数字，互相矛盾。

**修复操作**（二选一，建议 A）：
- **A. 全节统一到 S6 协议**：改 `tbl_baseline_arm()` 从 S6 cells 的 `ACT-ABS-HOME/home` 读取 per-seed first-hit（0.74/0.80/0.78），表注加"evaluated in the S6 protocol, seeds paired with the remedy comparison"。 S5 的 76-82 数字仅保留在 pilot 曲线叙述（S5 本来就是 pilot 语境）。这样全稿臂平台数字单一协议、与对策比较同种子配对——审稿人最挑不出刺的版本。
- B. 保留两数字但正文加脚注说明两协议差异。较弱，不推荐。

**C-03 根因与修复**：注册 claim"ACT 比 Diffusion 更常 stale"在 `tab:cls40` 方向相反（Diffusion(goal) 31.6% vs ACT(TE)(goal) 19.0%）。核查正文：prose 无此 comparative 表述（仅表格数据自身说话），故**无需改正文**，修复动作为：
- `claims.csv` C-03 改写为与实际数据一致的表述："Both historical checkpoints complete the task at the memorised home goal at substantial rates under goal shifts (stale 16-32% at 40mm); the ordering between policies is not consistent across conditions"——或若该 claim 无正文对应物，直接标记 `dropped`。
- Discussion "On the arm platform the dominant displaced failure is stale" 无需改（说的是受控基线，数据支持）。

## ③ M3：pilot 泄漏偏差方向分析（可直接入 Limitations 的文字+数据）

**分析结论**：泄漏存在但实际幅度小，方向为高估基线 home 绝对水平、不系统污染对比——依据有三：

1. **对比内部控制**：home 成本（−24pp）= 基线 home − varied-goal home，两臂同 40k 预算、同协议、同配对种子测量。预算选择（40k）虽有泄漏，但两臂共享，不进入差值。
2. **赢家诅咒检验为负**：泄漏最严重的应是首种子（pilot 模型本身，seed 101）——它在与 pilot 选型**相同的 50 个初态**上评测。实际 S6 协议下 seed 101 的 home first-hit 是三种子中**最低**的（0.74 vs 0.78/0.80）。若泄漏显著抬高，seed 101 应反常偏高；观测方向相反，说明泄露膨胀 ≤ 种子间噪声（±3pp）。
3. **预算敏感性**：pilot 曲线 20k=0.68 / 40k=0.78（first-hit），即使误选了预算，曲线未饱和段单调——varied-goal 判定（follow +25.1pp 门槛 20pp）不依赖 home 绝对水平的精确值，home 成本判据（≤5pp）在 ±3pp 泄漏噪声内方向不变。

**建议入文**（Limitations 末段替换/补充草案）：

> Its 40\,k-update budget was chosen from a pilot learning curve scored on the same 50 home-goal evaluation initial states used later, and its first training seed is the pilot model itself. This selection leaks into the baseline's absolute home performance but not into the remedy contrast, which uses the same budget, protocol and paired seeds for both arms; and the leaked seed is in fact the lowest-scoring of the three at home (0.74 vs 0.78/0.80 first-hit), bounding the inflation at the seed-noise scale.

## ④ S7b 槽位预留 + S6b 写入口

**S6b 状态**（截稿时 in-flight，ARM 线）：相对动作臂用修复后的包装器重评，判定门同 S6。稿件当前写"The EE-relative arm succeeds in only 0-2% even at home; we draw no conclusion"——**此句在 S6b 落地前保持不动是对的**（红线合规）。

**预留修订模板**（S6b 验收后统稿人填空）：
- 若 S6b 显示修复后 REL 臂 home 恢复：替换 §4.2 末句为"S6b re-evaluation with the repaired decoder restores home success to [X]\%; under the S6 gate the relative-action arm is [verdict] (follow [+Y]pp, home [Z]pp)"，并删除 Limitations 中"EE-relative arm failed even at home and remains undiagnosed"句。
- 若 S6b 确认真失败：现文字已正确，仅在 Limitations 补半句"re-evaluated with the repaired decoder in S6b"。

**S7b 状态**（in-flight）：Diffusion varied-goal 的对照臂（home-demo Diffusion 训练）。当前 §4.2 末段"no matched control — no conclusion"处理正确。**预留**：S7b 落地后，若对照齐全，补一句对照对比（follow/success 差值）；若不齐全维持原句。占位位置：§4.2 末段 DP varied-goal 句后。

## 附：P9 引用更新（RT1 S3 的执行细节）

"non-monotone — unexplained"句替换草案：

> The label-consistent arm's success is not monotone in amplitude --- highest at 32--48\,px (0.51--0.57 at 32\,px in a 16/32/64\,px follow-up sweep) and lower at both 12--24\,px and 64--72\,px. A pre-registered test of the perceptual-quantization explanation (sub-pixel displacements invisible in the 96-px observation) did not pass its criterion (2 of 3 seeds), although the direction of the effect is consistent with it.

数据来源：P8.summary.json + P9.analysis.json（均已验收入库）。

---

## 成本

案头工作，0 算力。M2 joint 补测（RT1 建议的实证缺口）已并行发车 Kaggle（免费额度），数据落地后另文交付。
