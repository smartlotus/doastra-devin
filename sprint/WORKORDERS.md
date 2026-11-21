# 工作单：每个工作包的目标、交付物与验收标准

本文件是各执行对话连续推进的依据，与任务书（`lanes/<线>/BRIEF.md`）配合使用；两者冲突时以本文件为准。架构师维护。

## 通用规则

1. **连续推进**：一个包被验收（PR 上出现 `[COORDINATOR] ACCEPT`）后，直接做本线的下一个包，不等进一步指示。只在本文件写明的“停下”条件出现时停下。
2. **交付**：一个包一个 PR，标题 `[sprint/<线>] <包号>: <一句话>`。交付前自检 `python3 -B sprint/tools/accept.py --package <包号> --tree .` 必须为 `ACCEPT`。开 PR 后自动验收会运行；10 分钟内没有 `[COORDINATOR]` 评论，就在一份干净的 `origin/main` 检出里运行 `python3 -B sprint/tools/coordinate.py --pr <PR号>`。
3. **每个包必交**：`reports/<包号>.md`（协议规定的六段）与 `reports/<包号>.json`（含 `cost.colab_units_used`、`deviations`）。下文“交付物”是在此之外的要求；标 ★ 的由验收工具强制检查。
4. **停下并上报**的通用条件：估算成本超过本包上限；同一工程问题卡住超过两小时；需要任务书之外的权限或数据。做法：在控制 PR #10 评论 `[LANE <线>] <包号> BLOCKED: <原因与可选方案>`，然后结束本轮。
5. 判定门不通过时工具会自动开人工事项，本线停下等待，不要自行改设计或门槛。

## PUB 线（公开 PushT 基准）

| 包 | 目标 | 交付物 | 验收标准 | 上限 |
|---|---|---|---|---:|
| P3 | 两个公开权重在三种位移下是否跟随目标 | ★`rows/P3.*.jsonl.gz`、★`reports/P3.summary.json`。VQ-BeT 全格；Diffusion 9 格；10 步 DDIM 资格测试的回合 `arm` 记为 `PUBLIC_DDIM10` | 自动：字段、配对、每格有效 ≥80、摘要与重算一致、判定门 G1（只看 `arm=PUBLIC` 的 `diffusion_pusht`）。报告须含三种判据的成功率表、四分类表、跟随增益及区间；JSON 须含 `ddim10_qualified`（原位成功率与默认采样相差 ≤10 个百分点为真） | 20 |
| P4 | 从公开 Diffusion 权重微调出 `CTRL`、`INV`、`EQ` 各 3 个种子 | ★`reports/P4.checkpoints.json`：9 个模型的臂、种子、步数、Drive 路径、字节数、SHA-256 | 三臂只在训练数据处理上不同（报告里列出逐项对照）；步数由 `CTRL` 单种子小试确定后三臂统一；`EQ` 对称性数值检查的最大偏差写入 JSON 的 `eq_symmetry_max_abs_px` 且 ≤0.5；训练中不出现只移动目标的样本 | 10 |
| P5 | 9 个微调模型的目标跟随评测 | ★`rows/P5.*.jsonl.gz`、★`reports/P5.summary.json`。条件：原位；目标单独平移与同移的最大幅度 × 四个方向；每格 100 个固定种子 | 自动：同 P3，判定门 G3（有效、部分有效、未见效都放行）。报告须含每臂每种子的 `follow` 比例与原位成功率、相对 `CTRL` 的差值 | 13 |
| RT1 | 独立红队审稿（W2 验收后派发） | ★`review/RT1.md`（写在 `sprint/lanes/paper/`） | 逐条核对 `claims.csv` 并标出对不上的数字；必须修改项与建议修改项各不超过 10 条且有依据；JSON 含 `must_fix` 条数。只读，不改稿 | 0 |

PUB 专用规则：
- P4 额度不够时减少微调步数，不减种子数（少于 3 个种子判定门无法给出结论）。
- `ddim10_qualified` 为假时，P5 开工前停下上报。
- P5 所有臂使用同一种采样设置。

## ARM 线（SO100 MuJoCo 机械臂）

| 包 | 目标 | 交付物 | 验收标准 | 上限 |
|---|---|---|---|---:|
| S3 | 提速，并用不提前终止的回合重评历史权重 | 回合记录 `rows/S3.*.jsonl.gz`（可选但建议）。JSON 须含 `cost_per_rollout_units`、`render_backend`、`parity_home_successes`、`s5_cost_estimate`、`s6_cost_estimate` | 按任务书 S3 一节的裁决：先分解耗时并提速，再按优先级评测。报告须回答预检结论在三种判据下是否成立 | 7 |
| S4 | 生成 `HOME` 与 `DIV` 两个示范集，各 100 条合格示范 | ★`reports/S4.datasets.json`：每个数据集的条数、尝试次数、合格率、种子范围、目标偏移的最小值、最大值与均值、Drive 路径、字节数、SHA-256 | 各 100 条合格；`DIV` 的目标偏移半径 ≤40 mm；示范种子与评测种子 61000–61049 不相交；两个数据集的物体初始分布相同 | 10 |
| S5 | 训练 `ACT-ABS-HOME` 基线并达到合格能力 | ★`rows/S5.*.jsonl.gz`（3 个最终模型 × 原位 × 评测种子 61000–61049；`policy_id` 为 `ACT`）、★`reports/S5.summary.json`、★`reports/S5.checkpoints.json` | 自动：判定门 G2（平均 ≥70%，每个种子 ≥60%，首次达标判据）。使用修复后的训练路径并附归一化断言测试；取最后一个检查点；学习曲线小试的数字写入报告 | 35 |
| S6 | 对策对比：`ACT-ABS-DIV`、`ACT-REL-HOME` 相对基线 | ★`rows/S6.*.jsonl.gz`、★`reports/S6.summary.json`，含 `ACT-ABS-HOME` 在全部评测条件上的回合 | 自动：判定门 G3。每臂 3 个种子，训练量与 S5 相同；评测种子同 S5；必须包含目标单独平移 ±40 mm（x） | 50 |

ARM 专用规则：
- S5 学习曲线小试的最高点低于 60%：不训练 3 个种子，按通用规则第 4 条上报后停下。
- S6 的评测范围不需要再请示，按下面的规则自定：若 S3 证明评测可以在自己的 VM 上用 CPU 跑，则跑任务书 S6 的全部条件；否则可用评测额度 = 50 − 新训练模型的训练额度，每格 50 个初态，按任务书的保留顺序取能放下的最长前缀。最少必须放下“原位、目标单独平移 +40 与 −40 mm（x）”三格 × 全部 9 个模型，放不下就上报。
- 同一个包内所有模型与条件使用同一种渲染后端。

## 稿件（写入 `sprint/lanes/paper/`，每个包从最新 `main` 新开分支 `sprint/paper-<包号>`）

| 包 | 执行 | 依赖 | 交付物 | 验收标准 |
|---|---|---|---|---|
| W1 | EVID | E4、P3、S3 | ★`manuscript/main.tex`、★`manuscript/main.pdf`、★`build/build_all.py`、★`claims.csv` | 第 1–4 节写完，第 5 节留标题；`build_all.py` 从 `main` 上的数据重建第 4 节全部图表和正文数字，JSON 里 `build_ok` 为真；`claims.csv` 每条论断一行并指向数据文件；不含内部代号；只引用 E4 核实过的文献 |
| W2 | EVID | W1、P5、S6 | 同 W1 四个文件 | 补齐第 5–7 节与摘要；对策结论与判定门结果一致（有效、部分有效、未见效照实写）；局限一节完整；缺某个平台的结果时只写已有平台并说明 |
| W3 | EVID | RT1 | ★`manuscript/main.pdf`、★`review/RESPONSE.md`、★`REPRODUCE.md`、★`HUMAN_TODO.md` | RT1 的必须修改项逐条回应；`REPRODUCE.md` 给出从干净检出重建全部图表的步骤和各实验的重跑入口；`HUMAN_TODO.md` 列出留给用户的事项（作者信息、期刊、AI 使用声明、是否做实机验收） |

稿件规则：依赖的包验收之前可以提前搭骨架，但不开 PR，稿件里不得出现尚未产生的数字。W3 验收即为冲刺交付完成，工具会自动开人工事项通知用户。
