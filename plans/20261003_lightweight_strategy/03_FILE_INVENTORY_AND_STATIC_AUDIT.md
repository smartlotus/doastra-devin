# G05-A 文件清单与静态审计

本审计以 `rev_002/SEMANTIC_FILE_INDEX.jsonl` 为全仓基准（上一阶段生成），并以本轮新做的 G05-A closure 覆盖 G03/G04 delta。G03/G04 是那次全仓索引之后产生的增量，因此另列直接审阅清单，不把旧全仓快照冒充 2026-10-03 的重新扫描结果。

## 1. G05-A 证据冻结（本轮实测）

- 生成时间：`2026-10-03T13:05:05Z`
- 冻结根：`reports/deployment_direction_20261002/rev_003`, `reports/deployment_direction_20261002/rev_004`, `reports/deployment_direction_20261002/rev_005`, `research/deployment_efficiency`, `runs/g03_peval_v2_92059f43fbd0`, `runs/g04_fewstep_0ac82c69f90a`, `runs/g04_fewstep_1d6736e98973`, `runs/g04_fewstep_9efc1be07c05`
- 文件数：**1084**；总字节：**3394731** （3.24 MiB）
- 缺失根或文件：无
- 代码身份：branch `codex/research-skill-plugin-20261003`、HEAD `ba4613009fb7cad0c00ad8bb6da4f7a300b8c575`、remote `https://github.com/smartlotus/doastraforgpt.git`、dirty 路径 914
- 每文件 `path / bytes / mtime_utc / sha256` 均在 `rev_000/EVIDENCE_CLOSURE.json`；**历史证据只被哈希，从未被重写**。

### 决策关键文件的哈希（本轮复算）

| 路径 | sha256（前 16） |
|---|---|
| `configs/student.json` | `a016c876b191c3e2` |
| `docs/HANDOFF_ENVIRONMENT.md` | `e73598555202debb` |
| `reports/deployment_direction_20261002/rev_003/LATENCY_QUALITY_SIZE.md` | `3d4a2a7d341ce2cb` |
| `reports/deployment_direction_20261002/rev_003/TEACHER_SELECTION.json` | `1f110dfc0485ac82` |
| `reports/deployment_direction_20261002/rev_004/G04_FEWSTEP_V1.json` | `2f66335869c931d0` |
| `reports/deployment_direction_20261002/rev_004/G04_FEWSTEP_V2.json` | `85e15aeedb302baa` |
| `reports/deployment_direction_20261002/rev_005/G04_COMPLETION.md` | `f08f253ad1e1e3da` |
| `reports/deployment_direction_20261002/rev_005/G04_GATE_REPORT.json` | `35faf799865e0d95` |
| `research/deployment_efficiency/continue_pipeline.py` | `633b63b09668687d` |
| `research/deployment_efficiency/execution.py` | `88c2209e0f2f0804` |
| `research/deployment_efficiency/fixed_policy_eval.py` | `b3f3c1380e716185` |
| `research/deployment_efficiency/g04_runner.py` | `686b3672f71e417d` |
| `research/deployment_efficiency/protocol.py` | `60166bd24afa2797` |
| `src/spatial/backend.py` | `a9d7d9ee586ec6ca` |
| `src/spatial/core.py` | `ea1ef564059d2648` |
| `src/spatial/student_data.py` | `6135236c09e977ad` |
| `src/spatial/student_train.py` | `3990e28b3eae8091` |

## 2. G05 源闭包（协议内绑定）

`G05_PROTOCOL.json` 绑定 25 个文件字节：

| 文件 | sha256（前 16） |
|---|---|
| `research/deployment_efficiency/__init__.py` | `35242e6ffdd3d1fa` |
| `research/deployment_efficiency/_g05_backbone_hash.py` | `62eb500b50c0837d` |
| `research/deployment_efficiency/_g05_cache_shape_audit.py` | `7a09ed9c39ae4a35` |
| `research/deployment_efficiency/_g05_norm_parity_probe.py` | `8e91731f65cbc3e7` |
| `research/deployment_efficiency/analysis.py` | `0ba365ae67d7a213` |
| `research/deployment_efficiency/execution.py` | `88c2209e0f2f0804` |
| `research/deployment_efficiency/fixed_policy_eval.py` | `b3f3c1380e716185` |
| `research/deployment_efficiency/g03_runner.py` | `50dc9c44f75333f0` |
| `research/deployment_efficiency/g05_accept.py` | `64821183f9068a6e` |
| `research/deployment_efficiency/g05_contract.py` | `08e391f3611c641d` |
| `research/deployment_efficiency/g05_data.py` | `9559219a100e7717` |
| `research/deployment_efficiency/g05_eval.py` | `ae5127b3e952ff27` |
| `research/deployment_efficiency/g05_probe.py` | `e11c56d7f6051503` |
| `research/deployment_efficiency/g05_protocol.py` | `10e17a3bc0885034` |
| `research/deployment_efficiency/g05_report.py` | `080847928f0ea582` |
| `research/deployment_efficiency/g05_resume_probe.py` | `e67620a5da49891e` |
| `research/deployment_efficiency/g05_rollout.py` | `88449b3145ae5436` |
| `research/deployment_efficiency/g05_student.py` | `816708740a44e807` |
| `research/deployment_efficiency/g05_teacher_cache.py` | `a17556bb14b89c6d` |
| `research/deployment_efficiency/g05_train.py` | `6076068b6c1d9682` |
| `research/deployment_efficiency/latency_benchmark.py` | `13e8696a769f8e59` |
| `research/deployment_efficiency/protocol.py` | `60166bd24afa2797` |
| `src/spatial/backend.py` | `a9d7d9ee586ec6ca` |
| `src/spatial/core.py` | `ea1ef564059d2648` |
| `src/spatial/student_data.py` | `6135236c09e977ad` |

> G02–G04 的源闭包保留在 `P_EVAL_V2.json` / `G04_FEWSTEP_*.json` 内并未被改写：那些文档仍然可以对着它们当年绑定的模块字节验证。G05 绑定自己的一组。

## 3. G05 实现清单（新增文件）

| 文件 | 职责 |
|---|---|
| `research/deployment_efficiency/g05_protocol.py` | G05 协议 schema、严格校验、digest、源闭包、构造器 |
| `research/deployment_efficiency/g05_contract.py` | 教师预处理器归一化合同 + 教师文件/数值/逐元素一致性核验 |
| `research/deployment_efficiency/g05_data.py` | 冻结 bundle、两帧窗口目录、分层抽样、批次构造、可恢复采样流 |
| `research/deployment_efficiency/g05_student.py` | CompactACT-2F 结构、mask 损失、RNG 编码、原子 checkpoint |
| `research/deployment_efficiency/g05_teacher_cache.py` | 固定目标教师缓存（计划、dry-run、确定性、收据） |
| `research/deployment_efficiency/g05_train.py` | BC_ONLY/DISTILLED 共用训练、恢复、预算、STOP、GPU 准入 |
| `research/deployment_efficiency/g05_probe.py` | 结构探测：参数量/权重/p50/p95/峰值显存 + 预算判定 |
| `research/deployment_efficiency/g05_rollout.py` | 闭环 rollout 与两帧历史缓冲、学生延迟测量 |
| `research/deployment_efficiency/g05_eval.py` | G05-F 评测计划、教师基线与四个候选的 role-gated 派发 |
| `research/deployment_efficiency/g05_report.py` | 速率/覆盖/泄漏统计与**只从协议读取门限**的自动验收 |
| `research/deployment_efficiency/g05_freeze.py` | G05-A 证据 closure 与 G05_ADMISSION_REPORT 生成 |
| `research/deployment_efficiency/g05_eval_plan` | （子命令）打印 625 单元评测计划 |

测试：`tests/deployment_efficiency/test_g05_protocol.py`、`test_g05_distillation.py`、`test_g05_resume.py`、`test_g05_acceptance.py`（共 90 项，全部通过；见 05 文档）。

## 4. 结构探测读数（本轮实测，非估计）

- 设备：`cuda`、torch `2.10.0+cu128`、GPU `NVIDIA GeForce RTX 5060 Laptop GPU`、CUDA `12.8`
- 参数量：**18,753,602**；权重字节：**75,014,408** （71.5 MiB）
- batch=1 full-chunk 延迟：p50 **8.93 ms** / p95 **14.11 ms** / max 21.69 ms （300 次测量，3 轮）
- 推理峰值显存：**102,720,000 B** （98.0 MiB 已分配、118.0 MiB 已预留）
- 预算判定：{"parameter_count_within_budget": true, "weights_bytes_within_budget": true, "latency_p95_within_budget": true, "peak_vram_within_budget": true} → `passed=True`
- **该模型是随机初始化**：这里只有结构测量，没有任何闭环质量结论。

## 5. 训练材料（冻结拆分，本轮实测）

- 数据集：`runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json`（sha256 `786e7c7503210df1`）
- G05 bundle：`runs/g05_data_bundle/bundle.json`
- 注册细胞：['home', 'target_x_m020', 'target_x_p020', 'target_y_m020', 'target_y_p020']
- train episodes：**40**；train frames：**3458**
- 可用两帧窗口：**3378**（每窗口至少 2 条真实动作通道）
- 教师缓存计划：registered `cache.max_windows = 10000`，本次实际受材料约束 → `cap_binding = available_material`。**报告书写的 10,000 窗口在本仓库的注册拆分下不可达**，这一点必须在任何缓存/训练授权前明确，不能被读成“已缓存 10,000”。

## 6. 全仓索引摘要（rev_002，2026-10-02 快照）

| 类型 | 数量 |
|---|---:|

解析状态：

## 7. 未覆盖 / 不可访问项（诚实边界）

1. rev_002 的 218,813 文件全仓索引是 **2026-10-02** 的快照；G03/G04/G05 的增量由本文件第 1 节的 closure 覆盖，但没有重新执行一次“截至此刻的全仓重扫”。
2. Torch pickle checkpoint 不反序列化；safetensors/NPY/NPZ 只用安全头部/形状/哈希。124,844 个非文本文件不存在“逐字语义阅读”这一概念。
3. 历史 ACT / Diffusion 的原始训练 split 与完整 recipe 不在本仓库中，所以 G03 是“现成系统选型”，不是架构家族的普遍因果结论。
4. 生产 LeRobot / MuJoCo 环境与教师、学生 checkpoint 位于仓库之外：`C:/Users/28389/Desktop/lerobot/so101-workspace`。本仓库不是完全自包含复现包。
5. 本轮 G05-F 评测、teacher target cache、pilot、四实例训练**均未执行**：没有闭环成功率、没有蒸馏效果结论。

