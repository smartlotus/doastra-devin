# FTE 第一篇国际会议论文：V1 科学修订 → ACT 公平对照 → V2 投稿
## 可交给本地 AI / Codex 执行的分步计划书（2026-10-17）

> **用途**：把上传的《AI 对 FTE 论文的审议意见》（416 行）转化为具有先后依赖、可核查输入、明确产物和停止条件的任务清单。  
> **短期唯一目标**：在不推倒现有 FTE 研究、不被长期 L1 空间泛化研究拖住的前提下，尽快产出一篇有真实实验和清楚贡献边界的正规国际会议论文。  
> **当前权限**：本文件是**规划交付**，不是启动新训练、正式测试、投稿或发布的授权。  
> **工作区**：已通过 doforastra `workspace_info` 读到 `doastraforgpt`；本轮针对性核对了相关源代码、实验数据结构、归档与稿件记录，但**没有声称遍历整个项目的所有文件**。  
> **文档存放建议**：在项目中另存为 `plans/20261017_fte_first_paper_act_baseline/EXECUTION_PLAN.md`。本轮 doforastra 提供的是读取和检索接口，不能据此声称已直接写入 Windows 工作区。

---

## 0. 先看结论：应该按什么顺序做？

**绝对优先顺序**：

1. **先救出可信的 V1 基础稿**：核对科学主张，修改现有稿件中的错误分母、统计口径、机制过度解释、计时/显存混用等；暂时不增加任何实验。这样即使 ACT 失败，也有可继续准备投稿的论文。
2. **只新增一组有挑战性的 ACT 对照**：相同的 24 条动作头适配轨迹、4 条诊断验证轨迹、100 个原有保留评测初态；两个独立训练种子，计划新增 200 条闭环结果。前提是代码接口、数据来源和训练预算真正对齐，**不是直接拿历史 N9 ACT 结果填表**。
3. **用结果决定 V2 的真实论文定位**：成功率 + 配对不确定性 + 参数/训练/推理/显存/失败边界一起报告；无论 ACT 胜负都如实讨论。
4. **完成写作、复现包及会议筛选/投稿准备**：确保作者能够解释数据、接口和贡献，然后核实具体会议官方征稿、实际截止、注册费用和 EI 检索情况。
5. **SmolVLA 是条件性扩展，不是第一篇论文的出稿门槛**；长期空间泛化、恢复学习、新读出/关系头等其他研究与本次短期投稿线分开。

### 任务依赖路线

```text
P0 项目身份与证据冻结
     |
     v
A1 复算旧数据 -> A2 构建可编辑稿 -> A3/A4/A5 修正科学表述/引用/部署
     |                                                    |
     +----------------> A6 V1-BASIC 合格基础稿 <------------+
                            |
                            v
B1 冻结 ACT 比较合同 -> B2 数据适配 -> B3 动作/视觉接口验证
                            |                   |
                            +----------> B4 资源/闭环开发冒烟
                                            |
                                            v
                                      B5 两种子训练
                                            |
                                            v
                                      B6 冻结端点
                                            |
                                            v
                                      B7 原有100初态×2正式评测
                                            |
                                            v
                                      B8 配对统计与成本复核
                                            |
                                            v
C1 V2 重写结果与讨论 -> C2 图表/复现 -> C3 阅读/作者理解
                                            |
                                            v
                                C4 会议核实 -> C5 投稿前检查
```

**并行原则**：A 阶段的修稿可与 B 阶段的“只读准备/接口预研”部分并行，但必须先锁定 ACT 合同、训练数据和评测身份，才能做正式训练/正式评测。论文阅读贯穿全程，不作为全部执行的前置阻塞。

---

## 1. 已核对的真实项目状态（后续 AI 必须继承）

### 1.1 当前论文不是“已经修好、只剩排版”

| 内容 | 已核对的状态 | 依据 |
|---|---|---|
| 用户选定稿件 | `papers/20261017_optimized_ieee_standalone/manuscript_optimized_ieee_standalone_revision_20261017.pdf`，共 **10 页** | `reports/readout_endpoint_eval_rebuild_20261017/PAPER_INVENTORY.json` |
| 10 页的构成 | 原优化版 8 页**文字和渲染未变**，额外附上 2 页独立部署测量补充 | `papers/20261017_optimized_ieee_standalone/BUILD_RECEIPT.json` |
| 最紧迫的问题 | 原 8 页中的不精确或过强科学表述仍在；追加 2 页不是自动修正正文 | `reports/paper_editorial_20261015/COMPARISON.md`，本次审议文本 |
| 编辑源 | 当前选定优化版的**同版可编辑 TeX 尚未找到**；仓库内另有更早、经过核验的 `papers/20261013_stage_one_encoder_study/manuscript.tex` | `reports/standalone_fte_20261017/RESULT_REPORT.md` |
| 统计可复算 | 13 个策略实例 × 100 个相同初态 = **1,300 条 outcome 记录**；15 个配对比较；11 组成本记录 | `papers/20261013_stage_one_encoder_study/review_data/reproduce_statistics.py` |
| 多重检验 | 原有 **4 个 Holm 家族共 13 个比较**；另 **2 个比较未校正**；不得写成“15 个全部归入 4 家族” | 同上脚本中的 `add(...)` 和 `families` 逻辑 |
| 研究定位 | 单一自定义 SO100 MuJoCo T 形物块推动任务，固定端点、任务视觉权重重用、能力/成本取舍 | `papers/20261013_stage_one_encoder_study/SCIENTIFIC_ASSESSMENT.md` |

**稿件身份必须保持明确**：优先在一个全新目录中修订“用户选定的 2026-10-17 版”，不是悄悄以 10 月 13 日、10 月 15 日的另一稿件替代它。可以借用已有可信 TeX、数字表和插图重建可编辑来源，但必须做逐项内容对照并记录差异。

### 1.2 FTE 主实验的可信起点

- 任务：自定义 MuJoCo SO100 双相机视觉 T 形物块推动；成功要求**位置误差 ≤15 mm 且朝向误差 ≤5°**，上限 **1,000 个控制步**。
- FTE 输入：两帧历史 × 顶视/侧视两路 RGB，加每帧 5 维关节状态；输出 **6 个未来绝对 XY 控制目标**，形状 `(6,2)`。**不是**关节角，也不是简单动作增量。
- 教师数据：记录的教师尝试 **40** 次、合格成功轨迹 **28** 条，划为 **24 训练 + 4 诊断验证**；FTE 使用 **945 训练动作窗口、223 验证动作窗口**。轨迹数、窗口数、评测运行数不得混淆。
- 主任务成功数（均为固定实例、每实例 100 个初态）：

| 现有策略 | 成功数 | 对本计划的含义 |
|---|---:|---|
| FTE seed 6101 / 6102 | **50/100、41/100** | 我们的方法 |
| 冻结 ImageNet BC，两个种子 | 19/100、10/100 | 既有配方对照 |
| 微调 ImageNet BC，两个种子 | 16/100、15/100 | 既有配方对照 |
| 当前 R3M 配方，两个种子 | 3/100、5/100 | 只证明当前配方弱，不否定 R3M 一般有效性 |
| 同构随机视觉模块，两个种子 | 4/100、10/100 | 支持“已经训练的视觉权重有贡献”的**有限归因** |
| Diffusion DDPM-100 / DDIM-25 | 71/100、74/100 | 教师/加速采样参照 |

- FTE 参数约 **11.34M**，教师约 **266.55M**，参数压缩约 **95.75%**；主协议 warm 策略调用 FTE p50 约 **4.68–4.95 ms**，DDIM-25 约 **411.24 ms**。此计时不是相机采集 + 仿真 + 控制端到端时延。
- 已完成独立导出测试：PyTorch **峰值 allocated** 由约 **1,021.73 MiB** 降到 **110.87 MiB**，保存的输入上验证等价；不同进程时延波动很大，**不能主张独立导出又稳定加速，也不能说“整卡仅需111MB”**。
- 教师的**历史预训练数据与总成本尚不完整**；24 条只能描述 FTE 头适配阶段的新增成功示范，不能写“全方法只用24条从零训练”。
- 当前测试初态已经历多轮查看，给 ACT 增加的比较应叫**后续保留池比较（retained-set follow-up）**，不能冒称完全未见过的 confirmatory test。

### 1.3 现成 ACT 代码可以复用，但不能直接得到公平结果

本轮实际读取了：

- `src/spatial/student_train.py`：确实包含 LeRobot `ACTPolicy` 的训练、检查点和验证逻辑；现有默认训练配方为 **5,000 updates**、`microbatch=4`、`accumulate=4`、`warmup=500`（只是历史代码默认值，**不是**新实验已锁定预算）；当前配置将 `n_action_steps=6`、`temporal_ensemble_coeff=None`。
- `src/spatial/student_data.py`：**默认**指向 `runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json`，并使用单时间点图像、未来 16 步动作标签；它**不是** FTE 的 `runs/fte_bridge_20261007/FTE_SPLIT.json` 所定义的 24/4 轨迹材料。
- `src/spatial/student_eval.py`、`src/spatial/backend.py`：有显式 checkpoint、MuJoCo/LeRobot 闭环执行、真值位置角度判定与时延记录代码；但旧学生评测任务配置并不自动等于本论文 100 个初态协议。
- FTE 已有的特征与动作语义源：`research/skill_recovery/teacher_feature_bridge.py`，历史训练划分：`runs/fte_bridge_20261007/FTE_SPLIT.json`，动作统计：`runs/fte_bridge_20261007/ACTION_STATS.json`。

因此，**B 阶段最容易做错的事情**是：直接运行旧 ACT 训练/评测、拿以前的 checkpoint 或单帧/16 步差异较大的结果填入论文，声称与 FTE 完全同数据同协议。必须做专用 adapter 和合同核验。

---

## 2. 整体执行约束（所有阶段持续有效）

1. **冻结历史**：不覆盖已有 FTE、ACT、教师 checkpoint、原始 CSV、脚本、论文 PDF。新增目录记录结果；保留每份旧稿与原始统计。
2. **不把长期科研分支带入此投稿任务**：不启动新的空间泛化扫描、恢复 RL、新残差学习、新读出架构或抓方块支线。主线可以独立继续，但不能成为这篇短期论文的验收项。
3. **先选模型再碰正式评测池**：ACT 的配方、训练种子、checkpoint 选择规则和统计计划应在正式100初态 rollout 前写入合同并冻结；正式评测后不基于测试成绩反复改训练再重测。
4. **可信基线优先于“赢”**：ACT 更好也需要如实报告；ACT 很差先排查接线、归一化、训练不足，不能借此宣传 FTE 普遍优越。
5. **同训练轨迹 ≠ 同全部历史训练成本**：FTE 继承任务教师权重；ACT 可能使用 ImageNet 初始化；SmolVLA 带更广预训练。必须逐项披露。
6. **历史分母单独保存**：800 份既有原始 NPZ 的历史审计范围、1,300 条 outcome 数值归档、52 条纠正标签、20 个开发初态、120 条残差评测，不可以合并为一个“全量原始轨迹实验”。
7. **科学有效性底线**：维度/动作物理语义、训练数据泄漏、模型身份和结果复算属于必须验证事项；不要让无限的工程审计、流程治理替代论文产出。

---

## 3. 分步执行任务（按依赖顺序完成）

以下每步都给出 **做什么 → 输出什么 → 怎么判定完成**。标有 `[必做]` 的项目组成最短投稿路线；`[条件]` 只在规定条件下执行。

### P0：准备与证据定位（不训练、不评测）

#### P0-01 `[必做]` 建立“短期论文”独立工作目录

- **做什么**：建议创建 `plans/20261017_fte_first_paper_act_baseline/`、`papers/20261017_fte_paper_v1_repaired/`、`reports/fte_paper_act_baseline_20261017/`；先检查是否已有同名任务，避免冲突。
- **读取**：`papers/20261017_optimized_ieee_standalone/`、`papers/20261013_stage_one_encoder_study/`、`reports/paper_editorial_20261015/`。
- **输出**：`BASELINE_IDENTITY.json`（稿件路径/哈希/10页/原8+补2）；`WORK_SCOPE.md`（短期论文和长期研究严格区分）。
- **完成条件**：原稿、既有代码、历史实验未被覆盖；新目录有来源标识。

#### P0-02 `[必做]` 验证数据身份与最关键数字

- **做什么**：读取 `runs/fte_bridge_20261007/FTE_SPLIT.json` 与 `papers/20261013_stage_one_encoder_study/review_data/`；列出 24/4 条轨迹 ID、数据哈希、945/223 窗口定义、原 100 个 reset ID、模型列表。用既有脚本复算数值，**不是重新跑环境**。
- **现成命令示例**（在已安装依赖的项目 Python 环境中）：

```bash
python papers/20261013_stage_one_encoder_study/review_data/reproduce_statistics.py
python papers/20261013_stage_one_encoder_study/review_data/reproduce_development.py
python papers/20261013_stage_one_encoder_study/review_data/reproduce_fresh.py
python papers/20261013_stage_one_encoder_study/review_data/reproduce_shared_cut.py
```

- **输出**：`V1_EVIDENCE_LOCK.md`、`V1_RECALC_RECEIPT.json`、`V1_CLAIM_TO_EVIDENCE.csv`。
- **完成条件**：对上 1,300 outcomes、13 实例、15 contrasts、4 Holm 家族、11 timing 记录；无任何训练/验证/正式评测数据混用。若数字不一致先停止改稿中的对应结论。

### A：先完成可信的 V1 论文（不以 ACT 的成败为条件）

#### A-01 `[必做]` 恢复可编辑论文源并记录变更

- **做什么**：把用户选定的 10 页 PDF 作为目标版身份；对照其原 8 页与仓库中已核验的 `papers/20261013_stage_one_encoder_study/manuscript.tex`、10月15日编辑版源，建立一份**不混用不同稿件证据**的可编辑草稿。无法逐字自动还原的排版或句子标记为需人工核对。
- **输出**：独立目录下的 `manuscript.tex` / `references.bib` / 图片以及 `EDITORIAL_DIFF.md`（每处改动与原稿身份）。
- **完成条件**：能从源重建全文；实验表格及数据来源不因源文件重建而悄悄变化；10月17日所选稿为修订基准，不以较旧稿冒名顶替。

#### A-02 `[必做]` 精确修正摘要、实验范围和数据口径

- **做什么**：
  - 区分教师 **40 次尝试/28 成功**、FTE **24训练/4诊断验证**、**945/223动作窗口**、**1,300条模型—初态结果记录**；
  - 把历史 **800份原始NPZ轨迹审计**和 1,300 条结果记录归档分开；不要称全部 outcome 都有可重演的原始轨迹；
  - 把纠正性微调的 **52 标签、20 开发初态**与**三残差变体×两头×20初态=120次评测**分开；
  - “同100初态”限定主能力比较和相关保留池补充，不扩展到所有开发/恢复实验；
  - 明示初态池已被使用过、验证集按条件覆盖不均（两个目标位移条件没有诊断验证轨迹）。
- **输出**：`CLAIM_CORRECTIONS.md`，按摘要、数据集、实验设置、结果附录四处列“原表述→证据→改写”。
- **完成条件**：全文没有把 episode、window、run、NPZ、pair 和训练示范当同一个单位。

#### A-03 `[必做]` 修正统计推断和科学机制边界

- **做什么**：
  - 对 15 个配对比较披露：**13 个进入4个Holm校正家族，另2个未校正**；注明配对方法、固定端点、条件于100初态的不确定性与多重比较限制；
  - DDIM-25 相比 DDPM-100 观察到 +3 个百分点，**不等于**已证明“不损失成功率”或非劣；
  - 同构随机视觉编码器的对照支持“固定实现下已学习权重有用”，**不能**证明具体视觉层/任务预训练来源单独产生了全部优势；
  - R3M 只讨论当下固定配方，不推广为“机器人预训练视觉无效”；
  - 旋转/恢复失败可能与确定性动作平均、策略访问分布等有关，但未经独立隔离，不写成确认的唯一因果机制。
- **输出**：`STATISTICAL_AND_CAUSAL_CLAIMS.md`；论文 Discussion/Conclusion 的成对修订。
- **完成条件**：每项强结论都能指向已有可复算对照；不能由当前证据识别的机制被明确称为假设。

#### A-04 `[必做]` 把独立部署补充写入正确的性能口径

- **做什么**：
  - 主实验时延（warm 策略生成调用）、独立导出测量（新进程、PyTorch allocated/reserved）**分两张表或分协议说明**；
  - 支持表述：“移除 U-Net 实例化/部署依赖，检查的保存输入输出等价，峰值 allocated 1021.73→110.87 MiB”；
  - 不支持表述：“GPU总显存111MB”“稳定再次提速”“真实机器人端到端实时性已证实”“等价意味着闭环成功无损”；
  - 说明独立导出包仍依赖 Python/LeRobot/PyTorch，并非无依赖编译部署。
- **读取**：`reports/standalone_fte_20261017/RESULT_REPORT.md`、`SUMMARY.json`、`EQUIVALENCE.json`、`EXPORT.json`。
- **输出**：`DEPLOYMENT_METRIC_BOUNDARIES.md`；更新正文和附录。
- **完成条件**：参数量、磁盘 bundle、PyTorch allocated、reserved、warm p50/p95、load/cold、策略调用与端到端时延不会相互替代。

#### A-05 `[必做]` 补齐相关工作、引用和 AI 协助披露

- **做什么**：保留并核对 Diffusion Policy、R3M、ACT、Spatial Softmax、GroupNorm、OneDP、Robot-DIFT、SmolVLA 等的出处与本论文真正使用的比较范围；文献要在正文支撑主张，不能只增加数量。
- **已有证据**：`reports/paper_editorial_20261015/REFERENCE_SUPPORT_AUDIT_20261015.md`、`COMPARISON.md`，可复用但本轮未重新独立全文审查所有外文文献。
- **特别事项**：引用按首次出现顺序检查；如果 AI 参与实质写作或实验解释，准备符合目标出版方当期规则的真实披露，不能虚构为“仅润色语法”。
- **输出**：`REFERENCE_AND_AI_DISCLOSURE_CHECK.md`、可编辑 BibTeX/引用更新。
- **完成条件**：无明显错引、无法定位的论断或虚假学术披露；无需在此阶段写成新算法贡献。

#### A-06 `[必做]` 编译并固定 `V1-BASIC` 基础稿

- **做什么**：编译 PDF，检查表格、方程、图注、参考文献、匿名信息、页面限制；重跑数值附件脚本核对表中的结果没有漂移；人工通读摘要、Results 和结论。
- **输出**：`V1_BASIC_manuscript.pdf`、`V1_BASIC_SOURCE.zip`、`V1_BASIC_READINESS.md`、`REMAINING_HUMAN_FIELDS.md`。
- **完成条件**：V1 仍清晰承认**单任务、教师预训练成本未知、固定端点、FTE低于教师**；即使 ACT 没做完，V1 也能继续针对合适会议评估投稿，而非被无限实验绑住。
- **停机规则**：若现有实证某项数字无法核实，先删除或弱化那项主张；不要自动开启新的实验来“修补漂亮的数字”。

### B：最小 ACT 家族对照（唯一默认新增的大项）

#### B-01 `[必做]` 先写并冻结实验合同，禁止测试集调参

- **做什么**：建立 `ACT_BASELINE_CONTRACT.json`，写明：
  - 科学问题：合理训练的 ACT 配方与 FTE 在**同一自定义 SO100 任务、相同新增训练轨迹、同100初态**下的成功率/成本取舍；
  - 对照性质：**方法/系统配方比较**，不是网络结构单因素因果比较；
  - 训练轨迹：FTE 的同 24 个 **episode ID**；诊断验证只用同 4 个 episode ID；
  - 评测：从既有 `review_data/outcomes.csv` **提取并锁定恰好100个唯一 reset ID**；两个 ACT 训练种子，共 200 条正式闭环记录；
  - 模态：顶视与侧视两路 RGB、5 维 proprioception；不得使用 privileged state、目标真值或额外非部署可用信息；
  - 成功判据：位置≤15mm且朝向≤5°，最多1000控制步；同 MuJoCo 场景、相机、物理和控制周期；
  - 固定随机种子、训练预算、checkpoint 选择规则、统计对比、成本口径和停止条件；
  - ACT 若使用单帧、FTE 使用两帧，必须明说“自然配方差异”；若为 ACT 引入两帧，需确认其实现可训练而不是非标准拼接。
- **输出**：`ACT_BASELINE_CONTRACT.json`、`ACT_BASELINE_DESIGN.md`。
- **完成条件**：所有可能依结果而被改动的选择在正式评测之前固定；合同的研究口径比“谁赢”更重要。
- **本轮授权范围**：只制定合同；正式训练和评测等待本地执行者/用户明确发车。

#### B-02 `[必做]` 为 ACT 制作 FTE 同源示范数据适配器

- **做什么**：
  1. 从 `runs/fte_bridge_20261007/FTE_SPLIT.json` 的 24/4 列表追溯教师 material，确认每个 episode 的 `cam_top`、`cam_side`、`joint_state`、已执行 `action_xy`；
  2. 按 ACT 需要创建数据集窗口和 padding mask，动作保持**物理绝对 XY**，不能误写为相对坐标或关节控制；
  3. 使用**训练集**统计计算状态/动作归一化，验证/测试不得反推统计；
  4. 保存每个 episode、窗口、掩码、源文件哈希和分割身份；
  5. FTE 的945个窗口是固定重规划边界，ACT 可因原生序列配方产生不同窗口数，但必须披露“同24条轨迹 ≠ 同945个监督样本”。
- **严禁**：直接调用 `src/spatial/student_data.py` 默认 `DATASET` 然后声称其就是 FTE24条；也不能把 FTE 缓存的 z_T 当 ACT 原始视觉输入。
- **输出**：`ACT_DATA_MANIFEST.json`、`ACT_TRAIN_VAL_IDS.json`、专用 adapter 源码和数据完整性测试。
- **完成条件**：数据 episode ID 与 FTE 分割完全一致，0 交叉泄漏；动作、图片、关节维数逐项校验。

#### B-03 `[必做]` 对齐动作、时序、归一化和执行协议

- **做什么**：读 `src/spatial/student_train.py`、`src/spatial/student_eval.py`、`src/spatial/backend.py` 与 LeRobot 当前实际 ACTConfig/config 文件；检查相机顺序/颜色通道、5维状态、动作2维、动作是否是绝对XY、postprocessor反归一化。
- **需明确做决定的差异**：
  - 历史 ACT 代码在 `CachedDataset.batch()` 中用未来 **16** 步标签；运行时可一次执行 **6** 步 (`n_action_steps=6`)；必须在合同中说明 chunk 训练长度与实际执行块长度；
  - 历史 ACT 默认 `temporal_ensemble_coeff=None`；若改变成每步查询+时间集成，必须作为另一配方另行授权，不可暗改；
  - 历史 ACT 原生单帧、FTE 两帧：可以允许各自合理原生配方，但不能把系统级性能差归咎于单一结构因素；
  - 旧 `RealBackend` 可能含历史数据 metadata 与预处理接口；必须对照此篇论文的 SO100 source 与 FTE 物理任务身份，不是假设可直接替换模型就完成对齐。
- **输出**：`OBS_ACTION_CONTRACT.md`、`ACT_RUNTIME_CONFIG.json`、`PROTOCOL_DELTA_TO_FTE.md`。
- **完成条件**：用若干有标注输入检查 `(2,)` 一步实际动作是否在物理坐标系合理；队列重置、动作块执行、时序和成功谓词核验通过。

#### B-04 `[必做]` 做有限 CPU 单测及 GPU 资源冒烟（尚未正式训练）

- **做什么**：
  - CPU/小样本：shape、类型、归一化/逆归一化、padding mask、随机种子、episode 划分、动作上下界/单位和无数据泄漏；
  - GPU：真实配置下前向、反向、一次 optimizer step，检查训练损失有限、参数确实变化、显存 peak 和实际吞吐；
  - 少量**非正式开发初态**闭环冒烟：检查 reset、动作帧间一致、成功阈值、超时记录和推理队列行为，不看正式100初态成绩。
- **输出**：`ACT_ADAPTER_TESTS.json`、`ACT_GPU_RESOURCE_SMOKE.json`、`ACT_DEV_ROLLOUT_SMOKE.json`。
- **完成条件**：技术失败先修好；显存容不下则减少 microbatch/采用累积并说明有效 batch 不变；不要为了赶论文让有明显错误的基线直接上正式测试。

#### B-05 `[必做]` 确定训练预算和端点规则

- **做什么**：按 ACT 方法本身合理设置训练，而非强迫其等于 FTE 仅训练动作头的 3,000 次更新。可以从历史实现的 **5,000 updates、微批4×梯度累积4、每1,000步存档**作为**建议起点**，但必须结合上述显存冒烟和有限诊断验证**在正式测试前冻结**；若有预先规定的一次延长预算/平台期条件，也在合同中写明。
- **重要**：4条诊断验证轨迹很小且条件覆盖不均，验证损失只能辅助端点选择；报告其偏差风险。不能使用正式100初态成功率挑 checkpoint 或反复重调。
- **输出**：`ACT_TRAIN_RECIPE_FROZEN.json`、`CHECKPOINT_SELECTION_RULE.md`。
- **完成条件**：选择规则和预处理 hash 固定；正式成功率数据对训练预算和端点选择无反馈。

#### B-06 `[必做]` 训练两个真实 ACT 种子并完整留痕

- **做什么**：沿同一合同训练 **2 个独立优化器随机种子**（建议另取不与历史模型混淆的 ID，例如 7101/7102；只是建议，合同冻结者决定），训练时分别保存 checkpoint、优化器状态、验证曲线、训练墙钟时间、GPU 资源信息。
- **输出**：`runs/.../act_seed_<id>/`（以实际项目命名为准）、`ACT_TRAINING_SUMMARY.json`、`ACT_CHECKPOINT_LOCK.json`。
- **完成条件**：两个种子都有合法最终或合同规定的最佳验证端点；端点选择**先于**正式100初态；不能把训练损失下降当成闭环性能已得到证明。
- **停止条件**：OOM、loss非有限、checkpoint身份漂移、动作协议失败、资源预算超限；不要自动开展无边界的配方搜索。

#### B-07 `[必做]` 执行正式 2×100 保留初态闭环评测

- **前提**：A 阶段已有可靠基础稿；B-01 至 B-06 通过；训练端点和100初态身份冻结。
- **做什么**：每个 ACT 种子跑与既有 FTE 结果一模一样的 **100 个 reset ID**；严格同场景、动作解释、物理步长、1000步上限和成功判据；每回合记录成功、控制步数、终局位置/角度误差、有效性、失败原因、调用时延及可重演身份。
- **注意**：不要仅调用旧 `student_eval.evaluate()` 的默认 modes/catalog 就假设获得此论文100初态。需单独映射并复核 job manifest。
- **输出**：`ACT_OUTCOMES.csv`（应为200条无重复且全部有效、或明确列出无效及补救规则）、`ACT_EVAL_MANIFEST.json`、原始结果/校验报告。
- **完成条件**：每个种子各100条，与既有100个 reset ID 严格集合相等；不存在拿另一个窗口或额外开发回合作分母。
- **科学标签**：这是在已检查过的 retained pool 上的后续比较，不是全新盲测。

#### B-08 `[必做]` 配对统计与“效果—成本”量化

- **做什么**：
  - 从真实 `ACT_OUTCOMES.csv` 与原 `outcomes.csv` **按 reset ID 配对**，比较 ACT 与每个 FTE 种子及 DDIM-25；明确固定端点与两训练种子，训练种子之间不是100次独立重复；
  - 报告成功率、差值（百分点）、95%配对区间、胜/负翻转数、检验值；给 ACT 新增比较单独规划多重比较家族，不偷偷重写旧四个 Holm 家族；
  - 参数：总部署参数/可训练参数；训练：数据量、模型初始化和训练/缓存墙钟；推理：相同硬件/输入/同步/范围下 p50+p95，ACT 每次网络查询与每控制步均摊时间要注明；内存区分 allocated、reserved 与进程总显存；
  - 至少描述100初态上的位置与朝向残差、是否为位置近但角度不合格，避免将“未进30mm邻域”写成“零物理进展”。
- **输出**：`ACT_PAIRED_STATISTICS.json`、`CAPABILITY_COST_TABLE.csv`、`ACT_FAILURES.md`、绘图脚本。
- **完成条件**：表中每个数字均能追溯 model/checkpoint/seed/reset/测量范围；不存在拿历史 ACT 在别的数据和评测窗口的数字作为论文主结果。

#### B-09 `[必做]` 用 ACT 的真实结果决定结论

| ACT 结果情况 | 应当怎么处理 |
|---|---|
| ACT 成功率更高，但参数/成本也较大 | 讨论 FTE 的能力—资源 Pareto 取舍；不要声称 FTE 最准确 |
| ACT 和 FTE 点估计接近 | 给出置信区间；“没有显著差异”**不是**“证明等效/非劣” |
| ACT 同时明显更好、实际成本也可接受 | 收缩 FTE 的性能卖点；强调任务视觉复用、权重控制和明确部署条件，不隐去不利结果 |
| ACT 远弱于 FTE | 先核对 B-02 到 B-06 数据/优化/时序/执行问题；只有公平训练且协议正确才作为有效结果 |
| 训练/资源条件不能支撑合理 ACT | 不拿残缺基线装作完成；暂停 B，保留 A 的论文并如实记录不能比较的原因 |

- **输出**：`ACT_INTERPRETATION_DECISION.md`，只做一次清晰的科学定位决定。
- **完成条件**：论文定位由证据驱动，而不是先想好 FTE 必须赢。

### C：论文 V2、投稿与自己的理解

#### C-01 `[必做]` 形成 V2 的三个核心贡献

按结果对措辞作调整，但优先尝试保留以下**有限、可核查**的贡献结构：

1. **任务训练视觉表征复用的实证**：冻结教师已学习视觉编码器、训练紧凑动作头，获得一部分同任务闭环技能；该配方的收益有同构随机权重对照支持。
2. **同任务系统配方的成功率—成本取舍**：对照原 Diffusion、加速 DDIM、基础 BC/R3M，以及新 ACT；不把更广预训练模型或不同时间窗配方说成严格架构单因素比较。
3. **独立部署与失败边界**：可移除推理时大型去噪器实例化；区分有证据的显存/参数下降与未证实的真实端到端时延、泛化/纠正机制。

**不允许新增的虚假贡献**：从零只需24条完成技能、已证明普遍空间泛化、已证明动作平均化是唯一失败原因、已验证物理机械臂部署、已超过所有小型 VLA。

#### C-02 `[必做]` 改表、改图、改标题摘要并编译 V2

- **做什么**：将 ACT 新行加入合理位置；新增成功率与 paired CI 图、能力—推理成本散点或表、失败分布图（仅凭有存档证据的指标）；重写 Abstract、Introduction 研究问题、Methods 的公平性、Results、Discussion 的边界。
- **输出**：`V2_manuscript.tex`、`V2_manuscript.pdf`、`V2_CHANGES_FROM_V1.md`、所有绘图数据脚本。
- **完成条件**：同一实验在正文、图表、补充材料中的分母/单位/模型身份一致，论文没有“只加一行 ACT”而无协议交代。

#### C-03 `[必做，与 A/B 并行]` 读六篇关键文献，转化为作者自己的能力

推荐阅读顺序与任务：

1. [ACT (RSS 2023)](https://roboticsproceedings.org/rss19/p016.html)：动作 chunk、预测步数与时间集成、推理队列；
2. [Diffusion Policy](https://arxiv.org/html/2303.04137)：教师为何通过迭代去噪生成动作、成本为何高；
3. [R3M](https://proceedings.mlr.press/v205/nair23a.html)：冻结视觉表征并训练下游策略的前例；
4. [OneDP (ICML 2025)](https://proceedings.mlr.press/v267/wang25ba.html)：一步生成与参数/表征复用的区别；
5. [SmolVLA](https://arxiv.org/html/2506.01844v1)：大规模预训练的轻量 VLA 与当前 FTE 不是同一“小”；
6. [Robot-DIFT v2](https://arxiv.org/html/2602.11934v2)：从扩散模型获得可复用视觉特征的近邻工作。

**每篇输出** `READING_NOTE_<paper>.md`，自己先回答五个问题：输入？输出？哪些参数训练/监督信号？最关键实验？与 FTE 的本质差异？再用 AI 检查概念和引用。

**作者必须会解释**：24/945/1300分别是什么；为什么继承教师视觉而非从零学习；11.34M总参数和约0.138M可训练头参数的差异；绝对XY动作；为什么位置接近仍可失败；随机编码器消除了什么解释；ACT 哪种真实结果会改变对 FTE 的判断。

#### C-04 `[必做]` 整理可复核材料和不足项

- **做什么**：准备匿名版数据索引、训练/评测配置、关键原始结果 CSV、复算脚本、有限部署测量协议、数据/模型取得条件、教师预训练资源未知清单、局限性说明。
- **输出**：`REPRODUCIBILITY_MANIFEST.json`、`ANONYMOUS_NUMERICAL_PACKAGE.zip`、`LIMITATIONS.md`、`AUTHOR_VERIFICATION.md`。
- **完成条件**：明确“数值可复算”与“全部训练/仿真/原始图像可完整再现”之间的界限；没有过度承诺开源或泄露不可发布材料。

#### C-05 `[必做]` 按现实贡献选择会议（不要提前捏造截稿与检索）

- **做什么**：从官方 CFP 和出版/索引来源逐一核对：具体会议名称、举办届次、主题、真实论文截止时区、全文页数/双盲、审稿类型、是否进入 IEEE Xplore 或其他正规论文集、**EI Compendex 是否有往届可查证记录**及本届是否只是“拟送检”、录用后注册费、学生作者资格、报销渠道。
- **优先级**：主题契合、正规可核验、费用可负担、下一轮截止足够现实；不把“IEEE 主办/收录 Xplore”自动等于“保证 EI 检索”。
- **输出**：`VENUE_SHORTLIST.md`（3–5 个官方证据明确的候选）与 `SUBMISSION_REQUIREMENTS.md`。
- **完成条件**：给出1个首选及1个备选并解释取舍；没有虚构 2026/2027 的真实截稿日期、收费或检索承诺。需要新联网核实时再单独查询。

#### C-06 `[必做]` 投稿前最终核验（人类作者必须参与）

- **做什么**：逐页视觉检查 PDF；作者/单位/通信作者/致谢/资助/利益冲突/伦理/代码许可/AI 协助披露；确保与目标会模板、匿名规则、页面和附录限制一致；核对署名贡献与结果责任；准备 cover letter（若要求）。
- **输出**：`SUBMISSION_GATE.md`，列 `PASS/FAIL/UNKNOWN`，以及目标会议要求的 PDF、source、补充材料。
- **完成条件**：由作者本人确认所有真实信息、所有数值、声明和投稿去向；**提交动作应另行获得确认，不由本计划自动执行**。

### D：条件性扩展（默认不启动）

#### D-01 `[条件]` 评估 SmolVLA 是否值得补充

仅在 **V1-BASIC 已交付、ACT 的比较已经形成可靠结果、论文截止与硬件余量允许**时进行一个很小的可行性判定：

- 先核对官方版本/配置的输入图像、语言/状态条件、输出动作、控制频率、预处理和 8 GB 显存下的真实前向/反向/优化器性能；
- 不能把预训练的 SmolVLA “只训练同24条”描述成与 FTE/ACT 拥有相同历史知识；
- 不能只取 VLA 输出“前两维”就声称它等于 SO100 的绝对XY命令；
- 若真实适配、数据和成本不可控，就**明确放弃本篇**，列入后续研究。

#### D-02 `[条件]` 何时另设新测试初态

若后续论文需要**真正未经触碰的确认性泛化结论**，另行预注册新初态并独立实施；**不能**把本次100保留初态结果重新命名成独立确认。为尽快提交第一篇有限实证论文，这一扩展**不自动列为门槛**。

---

## 4. 新 ACT 对照最小合同（需要本地执行者填齐并冻结）

以下是**待填/待核准的规范草案**，不是已经存在或已经获授权的运行合同：

```yaml
study: FTE_V2_ACT_RETAINED_POOL_FOLLOWUP
scientific_claim: recipe-level capability-cost comparison; not architecture-only causality
task: custom_MuJoCo_SO100_T_block_push
training_source: runs/fte_bridge_20261007/FTE_SPLIT.json
train_episode_ids: EXACT_24_FROM_FTE_SPLIT
diagnostic_validation_episode_ids: EXACT_4_FROM_FTE_SPLIT
train_input: dual_camera_RGB_and_5D_joint_state
fte_history: 2_observation_steps
act_history: TO_FREEZE_AND_DISCLOSE
action_semantics: absolute_XY_target_meters
action_dim: 2
act_training_chunk_size: TO_FREEZE_AND_DISCLOSE
act_executed_chunk_size: TO_FREEZE_AND_DISCLOSE  # historical n_action_steps=6
temporal_ensembling: TO_FREEZE_AND_DISCLOSE      # historical None
train_normalization: train_split_only
optimizer_updates: TO_FREEZE_BEFORE_TEST
effective_batch_size: TO_FREEZE_BEFORE_TEST
model_init_and_pretraining: TO_FREEZE_AND_DISCLOSE
checkpoint_selection: validation_only_or_predeclared_fixed_endpoint
act_train_seeds: TWO_DISTINCT_SEEDS_TO_FREEZE
evaluation_reset_ids: EXACT_100_UNIQUE_IDS_FROM_EXISTING_OUTCOMES_CSV
evaluation_rows_expected: 2 * 100
max_control_steps: 1000
success: both(position_error_m <= 0.015, abs(yaw_error_deg) <= 5)
timing_scopes:
  - pure_policy_query
  - amortized_per_control_step_if_chunked
  - model_load_and_first_call_separately
  - peak_torch_allocated_and_reserved
statistics:
  - paired_success_difference_pp_with_95pct_interval
  - exact_discordant_counts_and_mcnemar_where_applicable
  - new_ACT_multiple_comparison_family_predeclared
  - descriptive_across_two_training_seeds
test_pool_use: one_frozen_formal_comparison; existing_retained_pool_not_fresh_confirmation
forbidden:
  - test_set_checkpoint_selection
  - historical_ACT_score_substitution
  - privileged_pose_input
  - silent_relative_action_substitution
  - claiming_equivalent_pretraining_resources
  - repeated_test_driven_hyperparameter_search
```

### 按来源可复用的实际代码，及其应承担的职责

| 文件 | 可复用内容 | **不能**直接假设 |
|---|---|---|
| `src/spatial/student_train.py` | LeRobot ACT 初始化、训练、存档、验证思路 | 原默认5,000步就是已批准的公平预算 |
| `src/spatial/student_data.py` | 图像/关节/动作张量打包、padding 和 stats 实现可参考 | 默认 `DATASET` 恰好是 FTE 的24/4 |
| `src/spatial/student_eval.py` | checkpoint 身份、rollout job、结果验证结构 | 默认 catalog/modes 对应论文100个 reset |
| `src/spatial/backend.py` | MuJoCo闭环、真值判定、每步动作/时延记录 | 旧 policy metadata、时序和预处理自动与 FTE 等价 |
| `research/skill_recovery/teacher_feature_bridge.py` | FTE 教师视觉编码、冻结头、动作统计和真实部署输出 | 它就是 ACT 可直接输入的数据 |
| `runs/fte_bridge_20261007/FTE_SPLIT.json` | FTE train/validation 轨迹ID划分 | 4条诊断验证足以证明大范围泛化 |
| `papers/20261013_stage_one_encoder_study/review_data/outcomes.csv` | 原主实验13实例×100相同 reset 的数值结果和 ID | 有1300份对应完整原始物理轨迹 |
| `papers/20261013_stage_one_encoder_study/review_data/reproduce_statistics.py` | 旧15对比、配对统计与原四家族 | 能不改计划就自动涵盖 ACT 新比较 |
| `reports/standalone_fte_20261017/RESULT_REPORT.md` | 独立导出和 PyTorch显存核算 | 存在可泛化的独立加速倍数 |

---

## 5. 验收矩阵：每一阶段完成后必须看到什么

| 阶段 | 必须存在的产物 | 继续下一阶段的判断 |
|---|---|---|
| P0 | `BASELINE_IDENTITY.json` + `V1_EVIDENCE_LOCK.md` | 稿件/数据/对照身份真实、可复算 |
| A | **修正后的** `V1_BASIC_manuscript.pdf` + 可编辑源 + 修订记录 | 证据错误已修正，不依赖 ACT 可单独成稿 |
| B 前置 | `ACT_BASELINE_CONTRACT.json` + data adapter/tests + GPU smoke | 同轨迹、动作含义、无泄漏、资源可行 |
| B 训练 | 两种子训练日志与**先锁定**的端点 | 没有先看测试池再选模型 |
| B 评测 | `ACT_OUTCOMES.csv` **200合法记录** + 配对/成本报告 | reset ID 与原100完全一致，报告不造假 |
| C | `V2_manuscript.pdf` + source + 匿名数值包 + 投稿清单 | 用户本人能解释主要论证和限制 |
| 投稿 | 会议官方证据、真实作者声明、人工最终确认 | 另行授权正式投稿 |

### 必须接受的三个现实分支

**分支 1（最好）**：A 修好 + B 成功完成 + C 投稿 V2。  
**分支 2（最实用的备份）**：A 修好，但 B 因硬件、数据或适配不可行受阻；直接评估 V1 是否适合范围明确的正规实证会议，不无限等待 SmolVLA。  
**分支 3（需要承认的负结果）**：B 有效但 ACT 显著优于 FTE；继续完成真实的 V2 trade-off 分析，必要时缩小主张或调整会议，而不是删除对照、修改测试集或自动扩张实验矩阵。

---

## 6. 推荐按批次交给 Codex 的任务包

不要把整个计划一次性丢给本地 Agent 并允许它不经检查地从论文修改一路训练、评测、投稿。按下面 **5 个小批次** 交接：

**批次 1：P0 + A-01 至 A-03（只读/改稿，不训练）**  
产物：数据锁定、可编辑源、摘要与统计/归因修订 diff。人工确认“论文研究对象/分母没有变”。

**批次 2：A-04 至 A-06（基础稿交付）**  
产物：V1-BASIC PDF、TeX、统计复算和引用/部署说明。优先让第一篇稿件有一个不依赖新实验的可用版本。

**批次 3：B-01 至 B-04（只做合同、适配、单测与有限冒烟）**  
产物：锁定 ACT 正式设计前的接口/资源报告；由作者审议训练预算、时序和比较性质。**停止在训练发车点**。

**批次 4：B-05 至 B-09（需另行明确启动正式训练与评测）**  
产物：两个训练种子、200 结果、配对统计、计算成本、失败分析、科学定位结论。不得用“测试不好”循环无限试配方。

**批次 5：C-01 至 C-06（提交准备；实际投稿另行确认）**  
产物：V2 源文件/PDF、复现材料、阅读笔记、官方会议表、投稿前最终检查。

### 可直接复制给本地 AI 的第一条任务指令

> **任务：FTE 第一篇论文短期线，执行 P0 + A-01 至 A-03。**  
> 先验证工作区是 `doastraforgpt`，读取本计划第 1 节和第 4 节所列项目源文件及数据，不要假装曾读取没有看到的文件。只在新目录里写产物，禁止覆盖历史稿件/实验。对当前用户选定的 2026-10-17 十页 PDF（前8页原稿+后2页独立部署）建立身份记录，借助已有已核验的 TeX 恢复可编辑源，但必须逐项对照与当前选定 PDF 的差异。复算 1300 outcomes/15 contrasts/11 cost records，核对4个Holm家族的13个比较及另2个未校正比较；按照审议意见修正摘要分母、统计、权重归因和因果过度解释。输出精确的文件路径、差异、复算结果和未解决问题。**不得训练、跑正式仿真、启动新基线或提交论文。** 完成后停止并等待下一批任务。

---

## 7. 本轮使用的证据与尚未声称完成的事情

### 来源

- **原始 AI 审议文本**：用户上传的《粘贴的文本 (1)(4).txt》，416 行，是“第一版必须修正 + ACT优先 + SmolVLA有条件”这一方向的直接来源。
- **工作区已读**：`reports/readout_endpoint_eval_rebuild_20261017/PAPER_INVENTORY.json`、`papers/20261017_optimized_ieee_standalone/BUILD_RECEIPT.json`、`reports/standalone_fte_20261017/RESULT_REPORT.md`、`reports/paper_editorial_20261015/COMPARISON.md`、`REFERENCE_SUPPORT_AUDIT_20261015.md`、`papers/20261013_stage_one_encoder_study/SCIENTIFIC_ASSESSMENT.md`、`FINAL_VERIFICATION.json`、`review_data/reproduce_statistics.py`、`review_data/MANIFEST.json`、`runs/fte_bridge_20261007/FTE_SPLIT.json`、`BRIDGE_CONFIG.json`、`src/spatial/student_train.py`、`student_data.py`、`student_eval.py`、`backend.py`、`research/skill_recovery/teacher_feature_bridge.py` 的相关部分。
- **原始深入审议定位**：[FTE 首篇论文短期审议｜V1 投稿判断、ACT/SmolVLA 对照与 V2 方案](https://app.notion.com/p/3fc864cd38aa819bb45ed81824a5a43b?pvs=204)。本轮根据上传文本和工作区材料制定计划，**未额外声称完整重读这份 Notion 页面**。

### 本轮没有完成/没有授权

- 没有实际修改用户 Windows 工作区中的论文或代码；
- 没有重新运行旧数值脚本或启动 ACT 训练、MuJoCo 正式评测、SmolVLA；
- 没有新建已冻结且获批准的 ACT 合同；
- 没有验证某个未来国际会议的真实截止日期、当届EI收录或费用；
- 没有投稿、公开发布或写入已连接工作区的文件。

**最重要的当前第一步**：不要立刻“跑 ACT”。先把 **P0 + A** 做到 `V1-BASIC` 可交付；同时将 ACT 合同/数据适配准备好。这样投入最短路径始终围绕第一篇论文，而不是再次分散成一个没有止境的科研工程项目。
