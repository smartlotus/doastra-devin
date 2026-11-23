# W2a：基于现有结果的完整成稿（elsarticle / Robotics and Autonomous Systems）

## 问题
按 WORKORDERS「2026-11-23 稿件安排」：仅依据已验收结果（W1、P5、P6 及更早
包）出一份独立完整的英文稿件，作者信息留空；先改正现稿 8 处错误，再补齐
§5 公开基准部分、讨论、局限、附录；仅 CPU；claims.csv 只含
generated / verified-in-repo / pending-S6 / pending-S3b 四种状态。

## 运行内容
- 新分支 `sprint/paper-w2a`（自 `sprint/paper-w2` @ `b60364f` 继续）。
- `build/pub_overlap_geometry.py`（新增，CPU ~3 min）：复用 P6 的
  CoverageOracle 对公开基准逐幅度网格搜索，证明旧/新目标 0.95 覆盖区在
  12/24/48/72 px **任何幅度都不可能重叠**（最优 0.886 @12px），输出
  `build/pub_overlap.json` 入库——正文表格不依赖 gym_pusht 重建。
- `build/build_all.py` 扩展：`tbl_platforms`（双平台对照：观测/动作/判据/
  步数/位移单位与幅度/重叠几何）；`tbl_pub_main`（P5 每臂三种子均值+范围：
  原位三判据、位移格四分类 × first/hold10、跟踪增益、P6 终点距离中位
  数）；`tbl_baseline_arm`（S5 三种子 + 门限）；`fig_home_gain_scatter`
  （每种子原位成功率 vs 增益）；`fig_criteria`（同一批回放跑三判据、两平
  台分开）；`fig_s5_curve`（S5 学习曲线）；复制 P6 两张图
  （endpoint CDF、EQ hold-after-first）；全部内部代号映射为读者可读名
  （fine-tune only / image-shift / label-consistent shift / …(500 steps)）；
  新增 ~20 个正文宏（增益范围、终点中位数、EQ 首达率与保持率、原位代价、
  P4 eq_check、协议常数）。
- `manuscript/main.tex` 全面重写：判据按平台分开（pub 为覆盖率 ≥0.95 含朝
  向，非 15mm/5°）；新增判据敏感性小节（§4.5）；§5 重写为基线（S5）+ 公
  开基准（P5/P6 全规格）+ 扩展评测占位；新增 Discussion；Limitations 补
  齐全部偏差项；先验证据移至附录 A 并加 caveats；相关工作改 4 段并对三篇
  最近工作写明差异；摘要 ≤250 词；新增 Declarations 占位。

## 结果
- 8 处错误全部改正：(1) 平台对照表+分平台判据；(2) 单位 arm mm / pub px；
  (3) 分平台主判据+降级规则成文（pub 降级 first-hit 已写入 §3.4 与 §5.2）；
  (4) 贡献与实做实验一致，结构消融移入 future work；(5) 「记忆原位」仅限
  arm——pub 的 stale=0 经几何证明结构性不可能，两平台不同失败形态写成正
  面发现，**标题已改**；(6) ≥3 seeds 只用于自训臂，开箱权重注明单模型；
  (7) 全文 grep 无 CTRL/INV/EQ/_S500/diffusion_pusht/ACT-ABS-HOME；(8) 去
  掉「registered gate returns」句式，改为正常叙述，数字仍宏生成。
- §5 公开基准按规格写全：方法（三臂数据处理差异 + P4 一致性检查数值 +
  20k 步/3 种子/100 paired inits ×4 dirs/72px/DDPM-100 默认采样）、双主表、
  三图、有界结论（EQ 增益 0.98–1.03 vs 对照 0.20–0.33；终点中位 15.6 vs
  82.7 px；首达 15–21% 其中 13.7% 保持；原位 −36pp；INV 不跟随且 −21pp）、
  S500 仅描述、「到位不能保持」写明为假设。
- 编译：`pdflatex`×2 + `bibtex` 全链零错误、零未定义引用；main.pdf 21 页。
- 自检 `accept.py --package W2a --tree .`：见随附输出。

## 能说与不能说
- 能说：诊断两平台成立但形态不同（arm=stale 记忆原位，pub=other 双失；
  后者由几何决定）；label-consistent shift 在公开基准恢复可测的目标跟随
  并暴露「跟随—精度」取舍（不写「已解决」）；image-only shift 有害；
  arm 基线 3 种子 76–82% 未饱和。
- 不能说：arm 侧对策结论（S6 在途，唯一 \Pending）；扩展评测（S3b 在途，
  唯一 \Pending）；P3b/S7 按架构师 11-23 调整 deferred，全文不含其数字；
  「reaches but can't hold」机制仅为假设（无逐步轨迹）。
- **三个候选标题**（fix #5 要求）：
  1. Do Visuomotor Imitation Policies Follow a Moved Goal? Outcome
     Decomposition of Displaced-Goal Failures on Two Platforms（现稿用此）
  2. Follow the Goal or the Memory? A Two-Platform Diagnosis of
     Displaced-Goal Failures in Imitation Policies
  3. Seeing the Moved Goal: Outcome Decomposition and the Follow–Precision
     Trade-off in Low-Cost Remedies

## 偏离与问题
- 分支名 `sprint/paper-w2a`（按派发）；PR 标题 `[sprint/paper-w2a] W2a …`。
- S500 臂按 PUB 规则仅作描述性记录，在表中单独分组。
- pub_overlap.json 为入库的生成产物：CoverageOracle 需 gym_pusht，干净检
  出无此依赖时 build_all.py 直接读已提交的结果文件，不重算。
- claims.csv 的 C-14（重叠几何）标 verified-in-repo：数据文件在库内且
  可经 `pub_overlap_geometry.py` 重算复核。

## 成本与下一步
- 成本：Colab 0 CU，GPU 0 h，全程 CPU；几何重算 ~3 min。
- 下一步：W2a 验收合入 → S6/S3b 落地后交 W2（依赖改为 W2a、S6、S3b）→
  RT1 → W3。
