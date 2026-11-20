# 下一 Agent 交接提示

你现在接手的是 **G05 准入之后的执行**，不是重新研究整个项目。

## 先读

1. `AGENTS.md`（读取要求）→ `.agents/skills/doastra-research/SKILL.md`（完整正文）→ 按任务读其 references。
2. `plans/20261003_lightweight_strategy/00_EXECUTIVE_SUMMARY.md`、`01_HUMAN_LONG_TERM_RESEARCH_PLAN.md`、`02_AGENT_G05_EXECUTION_PLAN.md`、`05_ACCEPTANCE_PROTOCOL_AND_TEMPLATES.md`。
3. `reports/deployment_direction_20261002/rev_003/LATENCY_QUALITY_SIZE.md`、`rev_005/G04_COMPLETION.md`。
4. `reports/deployment_direction_20261003/G05_PROTOCOL.json`、`G05_STRUCTURE_PROBE.json`、`G05_ADMISSION_REPORT.json`。

## 当前事实（核对后再动手）

- `G05_PROTOCOL.json` 的 digest 就是运行身份。**任何在源闭包里的文件被改动都会改变 digest**，必须重建协议、重做闭包检查、重新铸造 authorization；不要用旧 run 目录续跑新代码。
- 已经完成：G05-A（证据冻结）、G05-B（11 个模块 + 4 个测试文件，93 项全绿）、G05-C（结构探测：18.75M / 75.0 MB / p95 18.49 ms / 峰值显存 122.7 MiB，四项轻量预算全过）、BC_ONLY 100-update 工程前缀。
- **尚未执行**：teacher target cache、DISTILLED 工程前缀、pilot、四实例 5000-update 训练、G05-F 评测。
- **不存在**任何 compact student 的闭环成功率。探测用的是随机初始化模型。

## 下一步（按协议阶段）

1. **G05-C′ teacher target cache**：
   ```powershell
   & $PY -B research/deployment_efficiency/g05_teacher_cache.py --protocol reports/deployment_direction_20261003/G05_PROTOCOL.json --dry-run
   ```
   dry-run 通过后，去掉 `--dry-run` **仅在有绑定 digest 的 authorization 时才允许**。注意：本仓库注册拆分下可用窗口是 3,378，不是报告书写的 10,000；这一步会如实记录 `cap_binding = available_material`。
2. **DISTILLED 工程前缀**（同 seed 5101，100 updates）：验证缓存读取、`L_KD` 分支、`verify_alignment`、checkpoint 与恢复。用同一 `train` 子命令，`--arm DISTILLED`。
3. 两个 arm 的 1000-update pilot（G05-D）；只有当存在可解释学习信号时才解锁第二 seed。
4. 四实例 5000 updates（G05-E）→ `g05_eval.py latency` → `quality --include-students` → `report`。
5. 报告写了 `G05_DEV_GATE_PASS` 才谈 G06；`G05_DEV_GATE_MISS` 按协议里的预注册决策矩阵收口，**不改门**。

## 不要做

- 不要热改冻结代码；不要在结果出现后调 `α`、门限、种子或 reset 窗口。
- 不要追加第三种子；不要只评"最好的学生"；不要跨 reset 轮次与教师配对。
- 不要跳过 GPU 准入；不要在 8 GB 上偷减必要对照来换取运行成功。
- 不要把 development 结果写成确认结论，不要把 fixed-target distillation 写成 OneDP 复现。
- 不要启动实机运动。
