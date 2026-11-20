# G05 执行摘要（2026-10-04 更新）

本项目的当前主目标重新冻结为：获得一个在 PushT 空间扰动下仍保持可靠任务能力、同时具备低推理延迟与显著较小模型体量的 visuomotor policy。空间泛化是质量约束；蒸馏不是最终目标，而是在高质量 Diffusion teacher 无法直接轻量部署时使用的条件性工具。

截至 2026-10-03，G03 已确定现成 Diffusion 的空间质量明显高于 historical ACT，但其推理约为 1.65 s/chunk、参数量约 266.6M；G04 已完成 DDIM-10/25 少步对照，两个配置均未通过冻结的 ≤5pp 质量损失门（`FEWSTEP_GATE_MISS`）。G05 的协议、结构测量与准入报告已完成，并已产出**第一个完整训练的 compact student**。

本文件是本工作包的入口；机器可读事实源是
`reports/deployment_direction_20261003/`（协议、结构探测、准入报告、开发报告）与
`reports/deployment_direction_20261003/DELIVERY_NOTE.md`（交付边界与范围偏离）。

**当前协议 digest：`492576c5d6f8b37a43ac0766f133d2c874ba59bab85026ce9afbcbf322c66cb3`**

## 目标

- 质量约束：home + joint x/y ±20mm 全部有结果，shifted macro 与最差单条件不得被 home 平均值掩盖。
- 轻量约束：参数 ≤60M、部署权重 ≤256 MiB、full-chunk p95 ≤50 ms、推理峰值显存 ≤1 GiB。
- 科学问题：**同架构** compact student 上，`BC_ONLY` 与 `DISTILLED` 的严格配对比较——蒸馏必须自己证明必要性。

## 当前阶段

| 阶段 | 状态 | 证据 |
|---|---|---|
| G00–G02 工程/证据/协议修复 | 已完成 | `reports/deployment_direction_20261002/rev_001..rev_002/` |
| G03 ACT vs Diffusion 实测 | 已完成，选型 `DIFFUSION_QUALIFIED_TEACHER_CANDIDATE` | `rev_003/` |
| G04 不重训少步加速 | 已完成，两候选 `FEWSTEP_GATE_MISS` | `rev_005/G04_COMPLETION.md` |
| **G05-A 冻结工作树与证据** | **已完成** | `reports/deployment_direction_20261003/rev_000/` |
| **G05-B 实现 + CPU 测试** | **已完成（107 项全绿）** | `research/deployment_efficiency/g05_*.py`、`tests/deployment_efficiency/test_g05_*.py` |
| **G05-C 结构测量（prefix）** | **已完成，四项预算全过** | `reports/deployment_direction_20261003/G05_STRUCTURE_PROBE.json` |
| **G05-B' 训练工程前缀（100 update）** | **已完成（技术验证，非科学结果）** | `runs/g05_bc_only_seed5101_8cce0b2ac1ac/` |
| **BC_ONLY seed5101 正式 5000 updates** | **已完成 `COMPLETE`** | `runs/g05_bc_only_seed5101_fc1090cb8463/RESULT.json` |
| BC_ONLY seed5102 | **未执行**（作业被用户取消，未产生产物） | — |
| G05-C' teacher target cache | **未执行** | dry-run 可用；实测需 ≈1.55 GPU h，原登记上限 1.0 h 不足 |
| G05-D 1000-update 双臂 pilot | **未执行**（见下方「阶段偏离」） | — |
| G05-DISTILLED 两臂 | **未执行**，依赖 teacher cache | — |
| G05-F 开发评测（625 单元） | **未执行** | `g05_eval plan` 可打印 |

### 阶段偏离（如实记录）

计划书的阶段化纪律要求**先跑 1000-update 双臂 pilot**，确认蒸馏有学习信号后再解锁第二 seed 与正式四实例。
实际执行中，`BC_ONLY seed5101` 直接跑满了 5000 updates，**跳过了 pilot**。原因链：

1. 2026-10-03 用户指令「先跑 BC_ONLY 两个种子，不建 teacher cache」；
2. BC_ONLY 不需要教师缓存；
3. 但它仍应先经 pilot，而本轮直接进入了正式量。

该 run 的性质仍需严格区分：**5000/5000 `COMPLETE`，训练损失 0.0192 → 0.0001，固定诊断子集验证损失最优 0.000200（step 4000）**——
这是**专家动作上的拟合损失**，既不是 held-out 闭环成功率，也不是任务成功率。**不得**据此声称学生已学会任务或 BC 已达标。

## 关键数字（实测，非估计）

| 对象 | 参数量 | 部署权重 | p95 延迟 | 峰值显存 | 质量 |
|---|---:|---:|---:|---:|---|
| Historical ACT A0 | 51.55M | 196.6 MiB | 30.1 ms | 0.241 GiB | home 72% / shifted 39% / 最差 8% |
| Historical Diffusion DDPM-100 | 266.55M | 1016.8 MiB | 1668.5 ms | 1.224 GiB | home 76% / shifted 68% / 最差 64% |
| DDIM-25（同权重） | 266.55M | ≈1016.8 MiB | — | 同量级 | home 84% / shifted 56%（−6pp，未过门） |
| **CompactACT-2F（结构探测，随机权重）** | **18.75M** | **71.5 MiB** | **p50 8.93 / p95 14.11 ms** | **98.0 MiB** | 未测（无正式评测） |

CompactACT-2F 的四个轻量预算全部在门内；**这不是质量结论**——该模型是随机初始化，闭环成功率不存在。

## 已完成的工程验证（本轮实测）

- **无损失恢复**：两个全新解释器进程加载同一 checkpoint、同一 seed、走同一步更新，权重 / Adam 动量 / 调度器学习率 / 采样游标 / 消费窗口全部**逐位一致**（`resume_probe_verdict.json` → `IDENTICAL`）。
- **训练循环可跑**：BC_ONLY 100-update 工程前缀，损失 0.0192 → 0.0017，验证损失 0.0598 → 0.00128，无 OOM/NaN。
- **checkpoint 完整且可提交**：每个 checkpoint 214.8 MiB（4 个模型分片 + 7 个优化器分片，最大分片 22.9 MiB），
  不含 pickle，收据逐文件 sha256。
- **吞吐**：2.85 updates/s → 5000 updates 约 0.49 GPU 小时/实例；四个实例约 2 小时，远低于 G05-E 的 16 小时提案上限。
  （这是实测外推，真实 cap 仍要在 prefix 后按实测重新冻结。）
- **归一化一致性**：学生输入与教师预处理器逐元素最大绝对差 **0.0**（两相机 + state）。
- **协议 digest 可复现**：三个独立进程从相同输入重建协议，产出**逐位相同**的 digest。此前
  `evaluation.conditions` 由 `frozenset` 生成，顺序随 `PYTHONHASHSEED` 变化，会让独立审计者
  无法重建身份；已改为注册顺序元组并加回归测试。
- **完整 5000-update 训练**：BC_ONLY seed5101 30.1 分钟跑完，实耗 28.2 分钟（cap 1.0 h 内），
  2.85 updates/s。

## 本轮新增文件

`research/deployment_efficiency/`：`g05_protocol.py`、`g05_contract.py`、`g05_data.py`、`g05_student.py`、
`g05_teacher_cache.py`、`g05_train.py`、`g05_resume_probe.py`、`g05_probe.py`、`g05_rollout.py`、
`g05_eval.py`、`g05_report.py`、`g05_accept.py`、`g05_freeze.py`、`g05_docs.py`
（+ 三个只读证据探针 `_g05_*`）。

`tests/deployment_efficiency/`：`test_g05_protocol.py`、`test_g05_distillation.py`、
`test_g05_resume.py`、`test_g05_acceptance.py`（共 107 项）。

冻结产物：`reports/deployment_direction_20261003/rev_000/`（G05-A closure）、
`G05_PROTOCOL.json`、`G05_STRUCTURE_PROBE.json`、`G05_ADMISSION_REPORT.json`、`DELIVERY_NOTE.md`。

## 运行入口

以下命令均可按路径直接运行，脚本自行 bootstrap `sys.path`，**不需要设 `PYTHONPATH`**。

```powershell
$PY = "C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe"
cd C:\Users\28389\Desktop\doastraforgpt

# 结构测量
& $PY -B research/deployment_efficiency/g05_probe.py --device cuda `
  --out reports/deployment_direction_20261003/G05_STRUCTURE_PROBE.json

# 缓存计划（只读，计划书原始接口）
& $PY -B research/deployment_efficiency/g05_teacher_cache.py `
  --protocol reports/deployment_direction_20261003/G05_PROTOCOL.json `
  --max-windows 10000 --dry-run

# 评测计划（625 单元）
& $PY -B -m research.deployment_efficiency.g05_eval plan

# 训练：无 authorization 时按计划书接口调用也会拒绝发车
& $PY -B research/deployment_efficiency/g05_train.py --arm BC_ONLY --seed 5101
```

暂停 = 在 run 目录写 `STOP`；恢复 = 删除 `STOP` 后重跑同一条 `train` 命令。
**`STOP` 只需删除该 run 目录里的那一个文件，不要手动改 checkpoint 或 identity。**

## 为什么是 G05

`reports/deployment_direction_20261002/rev_005/G04_COMPLETION.md` 与
`research/deployment_efficiency/continue_pipeline.py` 都明确规定：G04 miss 时自动链必须停下，蒸馏分支需要自己的准入合同，不能自动发车。同时 G03 已给出一个合格 teacher、一个明显的轻量端点、一个已验证的延迟问题和一个强少步基线——这正是做条件性蒸馏的科学条件。

## 什么暂时不做

CubePlace、旧 RC1（consistency/weighting）、视觉位移旧候选、N9 之后的空间支线退出当前 critical path；它们保留为论文/未来验证资产，不阻塞 PushT 轻量策略交付。`ACCELERATION_ONLY`（OneDP-D 类）只在 compact 蒸馏明确失败后才考虑，且只能叫 `DELIVERED_ACCELERATED_POLICY`。

## 最终完成定义

只有同时通过**质量 + 速度 + 大小**三重门的单一候选才能叫 `DELIVERED_COMPACT_POLICY`；否则按预注册决策矩阵收口为 `DEV_RESULT_NOT_PRODUCT_QUALIFIED`、`CLOSED_NEGATIVE_RESULT` 或 `BLOCKED_WITH_PRESERVED_EVIDENCE`。G05 本身永远是 development，确认需要 G06 的新 reset 与事先功效设计。
