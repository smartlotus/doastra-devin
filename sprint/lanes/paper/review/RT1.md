# RT1 独立红队审稿：W2 稿件

审稿对象：`sprint/lanes/paper/manuscript/main.tex`（main @ dd6f879，W2 验收版）
审稿人：PUB 线独立红队（未参与 W2 写作）
方法：① 逐条核对 `claims.csv` 31 条注册 claim 与生成表格/宏的一致性；② 敌意视角攻击证据链、统计、claim-数据匹配、对照遗漏、可复现性。只读，未改稿。

---

## 第一部分：claims.csv 逐条核对

| claim | 核对结果 | 状态 |
|---|---|---|
| C-01 | home 80.5/82.3% ✓；object 40mm 代价 ACT −13.4pp / Diff −13.9pp ≈ 13-14pp ✓ | ✅ 一致 |
| C-02 | 40mm goal 双方 follow 均 11.4% ✓（"~11%"） | ✅ 一致 |
| C-03 | **不符**：tab:cls40 中 Diffusion(goal) stale 31.6% **高于** ACT(TE)(goal) 19.0%——"ACT 比 Diffusion 更常在记忆位置完成任务"与表中方向相反 | ❌ **数字对不上** |
| C-04 | 增益 ACT≈0 / Diff≈+0.2，与 fig:gain 一致（未独立重算斜率，依赖生成链） | ✅ 一致（生成链） |
| C-05 | 重叠占比行范围 53.8–77.7%，claim 写"58-78%"——ACT(chunks)(joint) 53.8% 低于引用下限（仍为多数，性质不变） | ⚠️ 区间微偏 |
| C-06 | 圆盘重叠 58.4/21.9/0% 与宏一致 ✓ | ✅ 一致 |
| C-07 | stale max 5.5%@12px、0%@72px 与宏一致 ✓ | ✅ 一致 |
| C-08 | home-first 20.4%（+40mm ACT）与"20-74%"下界一致；上界未独立抽查 | ✅ 基本一致 |
| C-09 | 依赖 evid 线 45 条文献核验记录，未逐条复核 | ➖ 依赖在案核验 |
| C-10..C-13 | 附录 pilot 数字，claims.csv 标注已经 E3 VERIFIED，未重复核验 | ➖ 依赖在案核验 |
| C-14 | 同时成功不可能（max 0.886@12px）、stale 可达（ft 0.1-0.3%@72px）与宏一致 ✓ | ✅ 一致 |
| C-15 | final 7-9% vs first 51-63% 与宏精确一致 ✓ | ✅ 一致 |
| C-16 | **不符**：claim/表格为 76-82%（seeds 76/78/82），但正文宏 `\ArmHomeHomeFirstRng` 展开为 **74.0–80.0**——同节内正文与表 1 数字互斥 | ❌ **数字对不上** |
| C-17 | endpoint 15.6 vs 82.7 ✓、hold 13.7% ✓、gain 0.98-1.03 ✓ | ✅ 一致 |
| C-18 | 图像-only：wide home −21.0 ✓、matched −1.3（中性）✓ | ✅ 一致 |
| C-19 | wide first-hit +17.8 ✓、hold10 +2.5（not effective）✓ | ✅ 一致 |
| C-20 | S500 仅描述性，正文已作同样声明 ✓ | ✅ 一致 |
| C-21 | home hold10 68-78 ✓、goal±40 3.5-5.5 ✓、stale 52.8-61.8 ✓、object 55.8-56.3 ✓、+25.1(22.1-28.1) ✓ | ✅ 一致 |
| C-23 | wide ±72img=±384env ✓（72×5.336=384.2） | ✅ 一致 |
| C-24 | matched ±14img=±74.7env ✓ | ✅ 一致 |
| C-25 | object 58.0-67.8 ✓、gain 0.79/0.60/0.27 ✓ | ✅ 一致 |
| C-26 | +35.3/−1.0、hold10 +16.6/−13.7 与宏精确一致 ✓ | ✅ 一致 |
| C-27 | 0.90 阈值 85.6/87.2/80.2、home 88、ctrl 0.4%@48、0/15900 mismatch ✓ | ✅ 一致 |
| C-28 | 43.1/40.8/52.6/35.3、gain 0.89-1.06、ctrl 10.2/1.3 ✓ | ✅ 一致 |
| C-29 | 11.6-22.6%@±40mm、home 28-34%、无对照无结论 ✓（红线合规） | ✅ 一致 |
| C-30 | REL 0-2% home、无结论 ✓（红线合规） | ✅ 一致 |
| C-31 | 2597/2700=96.2% ✓ | ✅ 一致 |
| C-32 | pilot 泄漏已在 Limitations 披露 ✓（但见 M3） | ✅ 一致 |

**核对结论：31 条中 2 条数字对不上（C-03 方向相反、C-16 正文宏与表互斥），1 条区间微偏（C-05），其余一致或依赖在案核验。**

---

## 第二部分：分级问题清单

### MUST-FIX（3+2=5 条）

**M1. 宽/窄量程跨评测硬件对比，Discussion 却作因果归因**（原 RT1 初审发现，仍然成立）
Limitations 自承 Table pubmatched 的 wide/matched 两行在不同评测硬件上跑出，但 Discussion "Why the range matters" 把表现差异归因于量程宽度（机制性断言）。96.2% 一致性仅刻画 control 单臂，remedy 臂跨硬件一致性无数据，3.8% 噪声地板未传播。
*建议*：① 同硬件重评 wide 行（最干净）；② 或 Discussion 降级为 suggestive 语气+定量噪声讨论；③ 表注 † 标明异源。

**M2. 动机场景 joint 位移在公开基准对策证据中缺失**
引言动机是 re-fixturing（块+目标同移），但 §4.1 对策评测与幅度扫描全部 goal-only。论文主诉场景在最强对策证据（matched effective）上无覆盖。
*建议*：补 matched 臂 joint 72px 评测（12 格，Kaggle ~2h，\$0，PUB 线可承接）；或 Limitations 显式承认并论证 goal-only 与 joint 的关系。

**M3. pilot 泄漏的偏差方向未分析**
40k 预算在与正式评测相同的 50 初态上选出、首种子即 pilot 模型——披露✓但无免责分析。偏差方向：高估基线 home → 高估对策 home 代价（−24pp 是 varied-goal partially-effective 判定的关键输入）。
*建议*：加偏差方向与敏感性分析（预算 20/30k 结论是否翻转）。

**M4.（新，claims 核对发现）C-16：正文宏与表 1 数字互斥**
§4.1 正文"at home it succeeds in 74.0–80.0%"（宏展开）vs 同节 Table 1 "76/78/82%（range 76-82）"。审稿人对照表格与正文立刻发现。宏或表必有一个过期。
*建议*：查明 build 链哪一环用了旧数据，重生成统一。

**M5.（新，claims 核对发现）C-03 与表 3 方向相反**
注册 claim"ACT 比 Diffusion 更常在记忆位置完成任务（stale）"，而 tab:cls40 显示 Diffusion(goal) stale 31.6% > ACT(TE)(goal) 19.0%。若正文或摘要有此 comparative 表述即为事实错误；若 claim 仅存在于登记表，则登记表本身误导后续写作。
*建议*：查清该 claim 来源（或许非终止重评 tab:arm 的方向不同？），统一口径；若表 3 为准，修正 claims.csv 并检查 Discussion "stale 为主导失效"的措辞是否仅限受控基线。

### SHOULD-FIX（6 条）

**S1. Wilson 区间池化独立性**——跨种子池化的 rollout 非独立，区间反保守。建议图注注明或 per-seed 呈现。
**S2. 判定阈值敏感性未展示**——余量其实很大（follow +35.3 vs 20pp 门槛、home −1.0 vs 5pp 上限），写出来是加分项。建议补三行敏感性说明。
**S3. 非单调幅度"unexplained"已可更新**——P9（已验收）16/32/64px 数据显示 32px 为全扫描最高点（0.51-0.57）、64px 回落；亚像素假说严格判据未过但方向性支持。建议引用 P9 改写该句，比"unexplained"更诚实。
**S4. 架构类方法边界未划清**——引了 transporter/equidiff 但不解释为何不对比。建议 Discussion 加 2-3 句：数据层与架构层正交可组合、本文界定零架构改动场景。
**S5. 专家演示丢弃率未报告**——若丢弃率随目标位置变化，"等预算"对比被污染。建议报告各臂丢弃率。
**S6. 评测种子集不可复现**——"100 paired initial states"未给种子编号（实际 3000-3383）；arm 50 初态来源未述。一句话可修。

### NIT（5 条）

**N1.** abstract "fail at both locations" 偏强（12px 有 0.79 追踪增益）——建议"complete the task at neither location at a usable rate"。
**N2.** Colab 控制臂 GPU 型号未写（另两种硬件具体、此种模糊，不一致）。
**N3.** abstract "effective" 的 +35.3pp 是 72px（训练量程边缘）数字，建议标注幅度。
**N4.** abstract "merely rare" 口语化且逻辑跳跃，建议重写。
**N5.** Data availability 等声明全占位——建议现在起草仓库+归档 DOI 预案，投稿前必被首先检查。

---

## 总评

披露纪律整体好（pilot 泄漏、硬件异源、post hoc 均自曝），主要火力集中在**披露后的处理**（M1/M3）与**生成链一致性**（M4/M5——正文宏与表互斥、注册 claim 与表方向相反，这类错误审稿人 5 分钟就能抓到，且最伤可信度）。最大实证缺口 M2 可 \$0 补齐。无致命伤，全部可在冲刺内修复。
