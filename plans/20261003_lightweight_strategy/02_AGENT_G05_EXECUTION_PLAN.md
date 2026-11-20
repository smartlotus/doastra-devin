# G05 Agent 执行计划

本任务只执行 `G05-LIGHTWEIGHT-PARAM-COMPRESSION-V1`。不得启动 CubePlace、旧 RC1、视觉位移旧候选或新的开放式调参。先完成 source/evidence freeze 和 compact-student CPU implementation；只有 protocol digest、authorization、prefix budget 与自动验收均存在时才能启动 GPU。第一正式比较固定为同一 compact architecture 上 BC_ONLY vs DISTILLED，各两个预注册训练种子；不得追加第三种子救结果。

## 0. 身份

| 项 | 值 |
|---|---|
| 协议 | `reports/deployment_direction_20261003/G05_PROTOCOL.json` |
| protocol_id | `G05-LIGHTWEIGHT-PARAM-COMPRESSION-V1` |
| 运行解释器 | `C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe`（3.10.20 / torch 2.10.0+cu128 / lerobot 0.4.4） |
| 项目根 | `C:\Users\28389\Desktop\doastraforgpt`（所有命令 `cwd` 于此，`-B`） |
| 运行目录 | `runs/g05_<arm>_seed<seed>_<digest12>/`、`runs/g05_teacher_cache_<digest12>/`、`runs/g05_eval_<digest12>/` |

`digest12` 必须取自**当前** `G05_PROTOCOL.json` 的 digest；改任何在源闭包里的文件都会改变 digest，因此**改代码后必须重建协议并重做闭包检查**。

## 1. 阶段

| 阶段 | 内容 | GPU 上限 | 入口 | 结束条件 |
|---|---|---:|---|---|
| G05-A | 冻结工作树与证据 | 5 h | `python -B research/deployment_efficiency/g05_freeze.py` | `rev_000/EVIDENCE_CLOSURE.json` 无 missing |
| G05-B | 实现 + CPU 测试 | 5 h | `pytest tests/deployment_efficiency/test_g05_*.py` | 全绿 |
| G05-C | 结构测量（prefix 探测） | ≈0.02 h | `g05_probe.py --device cuda --out reports/.../G05_STRUCTURE_PROBE.json` | 四项轻量预算全过，否则改架构版本 |
| G05-B' | 训练工程前缀 | 6 h | `g05_train.py --arm BC_ONLY --seed 5101 --updates 100` | 无 OOM/NaN，checkpoint + resume probe 通过 |
| G05-C' | teacher target cache | 6 h | `g05_teacher_cache.py --max-windows 10000 --dry-run` 后去掉 `--dry-run` | 缓存 hash/覆盖完整 + 位一致性检查通过 |
| G05-D | 1000-update 双臂 pilot | 9 h | 两个 arm 同 seed 各 `--updates 1000` | 有可解释学习信号才解锁第二 seed |
| G05-E | 四实例正式 5000 updates | 21 h | 四个 run 各跑满 | 四实例全部有 RESULT.json |
| G05-F | 开发评测 | 11 h | `g05_eval.py quality --include-students` + `report` + `g05_accept.py` | 自动门裁决 |

阶段上限为 2026-10-03 用户授权的「每阶段 +5 GPU h」之后的值，原值记在协议
`budget.revision_2026_10_03.previous_phase_caps`。**不一次性授权全部。** Phase caps 在协议
`budget.phases` 里，每个阶段需要自己的、绑定 digest 的 authorization。

## 2. 命令（生产解释器，`-B`，cwd=项目根）

以下命令均可按路径直接运行，脚本自行 bootstrap `sys.path`，**不依赖 `PYTHONPATH`**。

```powershell
$PY = "C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe"
cd C:\Users\28389\Desktop\doastraforgpt

# 结构探测（不训练）
& $PY -B research/deployment_efficiency/g05_probe.py --device cuda `
  --out reports/deployment_direction_20261003/G05_STRUCTURE_PROBE.json

# 生成/查看缓存计划（只读）——计划书 G05-D 的原始接口
& $PY -B research/deployment_efficiency/g05_teacher_cache.py `
  --protocol reports/deployment_direction_20261003/G05_PROTOCOL.json `
  --max-windows 10000 --dry-run

# 训练（必须先由运行所有者在 run 目录铸造 authorization，否则拒绝发车）
& $PY -B research/deployment_efficiency/g05_train.py authorize `
  --arm BC_ONLY --seed 5101 --cap-hours 1.0 --user-note "<用户指令原文>"
& $PY -B research/deployment_efficiency/g05_train.py `
  --arm BC_ONLY --seed 5101 --updates 100

# 评测计划与派发
& $PY -B -m research.deployment_efficiency.g05_eval plan
& $PY -B -m research.deployment_efficiency.g05_eval latency
& $PY -B -m research.deployment_efficiency.g05_eval quality --include-students
& $PY -B -m research.deployment_efficiency.g05_eval report

# 自动验收（退出码 0=PASS / 4=GATE_MISS / 5=BLOCKED），阈值只从冻结协议读
& $PY -B research/deployment_efficiency/g05_accept.py <report.json> `
  --protocol reports/deployment_direction_20261003/G05_PROTOCOL.json
```

## 3. 输入 / 输出文件

| 文件 | 写者 | 说明 |
|---|---|---|
| `reports/deployment_direction_20261003/G05_PROTOCOL.json` | 协议构造器 | 冻结门限 + 源闭包 + digest |
| `reports/deployment_direction_20261003/G05_STRUCTURE_PROBE.json` | `g05_probe.py` | 参数量/权重/p50/p95/峰值显存 + 预算判定 |
| `reports/deployment_direction_20261003/G05_ADMISSION_REPORT.json` | `g05_freeze.py admission` | 准入报告（聚合结构探测 + 工程前缀 + 测试） |
| `reports/deployment_direction_20261003/G05_DEVELOPMENT_REPORT.json` | `g05_eval.py report` | 125×5 单元速率 + 自动门裁决 |
| `reports/deployment_direction_20261003/DELIVERY_NOTE.md` | 手工 | 交付边界、范围偏离、未覆盖能力 |
| `runs/g05_data_bundle/bundle.json` | `g05_data.build_bundle` | 冻结 train/validation 拆分 |
| `runs/g05_teacher_cache_<digest>/` | `g05_teacher_cache.py` | `TARGETS.npy` + `WINDOW_IDS.txt` + `MANIFEST.json` + `RECEIPT.json`；`WINDOW_INPUTS.npz` 仅在 `--with-pixels` 审计模式下生成 |
| `runs/g05_<arm>_seed<seed>_<digest>/` | `g05_train.py` | `authorization.json` / `identity.json` / `checkpoints/` / `logs/` / `RESULT.json` |
| `runs/g05_eval_<digest>/` | `g05_eval.py` | `receipts/`（每单元一张）/ `LATENCY_REPORT.json` / `RESETS_MATERIALIZED.json` / `heartbeat.json` |

缓存只存教师目标和 `window_id` 绑定，不复制专家像素：训练输入从已哈希校验的专家材料经
`WindowDataset` 读取，复制一份约 1.9 GiB 既无人读取，也可能与来源静默漂移。`--limit` 产生的
残缺缓存带 `complete: false`，`read_cache` 会拒绝它进入训练。

## 4. 退出码

| 码 | 含义 |
|---:|---|
| 0 | 阶段完成（`g05_accept.py` 表示 `G05_DEV_GATE_PASS`） |
| 2 | 用法或输入错误 |
| 4 | 阶段被拒绝/未过门（`G05_DEV_GATE_MISS`；派发被 STOP/授权拒绝） |
| 5 | `G05_ADMISSION_BLOCKED`：完整性或源闭包漂移阻断验收 |

## 5. STOP / PAUSE / RESUME

- **暂停**：在目标 run 目录放 `STOP` 文件 → 训练循环在下一个 update 边界停止并保存完整 checkpoint 后退出；评测循环在下一个 episode 边界停止。
- **恢复**：删掉该 run 目录的 `STOP`，重跑同一 `train` 命令；`train_state.json` 指向的 checkpoint 会被校验（identity hash、每文件 sha256），然后继续同一条 5000-update 计划。**不要**新建 run 目录来"恢复"。
- **不可恢复**：identity drift、checkpoint 校验失败、位一致性 probe 失败 → 保留现场，按新的 run/版本处理，不改 hash 使它通过。
- 预算账本跨暂停保留；暂停或修复不会重置累计用时。

## 6. 禁止事项

- 不得在正式运行期间热改 `src/`、`research/`、`configs/` 中参与源闭包的文件。
- 不得改冻结门限、删 gate、删锁、改 hash、扩大预算来让失败通过。
- 不得在结果出现后调整 `α`、阈值、种子或评测窗口。
- 不得追加第三种子；不得只评"最好的学生"。
- 不得跨 reset 轮次配对（教师必须在**同一批** G05 reset 上跑）。
- 不得把 development 结果写成确认结论。
- 不得把 fixed-target distillation 写成 OneDP 复现。
- 不得启动实机运动；不得自动下载模型权重（`HF_HUB_OFFLINE=1`，backbone 用项目内 pin 的缓存文件）。
- 不得跳过 GPU 准入检查；桌面 QQ 等轻量占用不构成冲突，但真实高负载必须等待。
