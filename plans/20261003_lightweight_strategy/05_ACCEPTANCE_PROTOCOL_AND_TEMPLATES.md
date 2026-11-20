# G05/G06 验收协议（唯一真相源）

本文件是 G05/G06 的验收真相源索引。任何质量、延迟、参数量、显存、数据覆盖、missing-unit 与 source identity 判据都必须在学生正式闭环结果出现之前写入 protocol 并由 digest 绑定。报告代码只读取该 protocol，**不得在分析器中复制第二套硬编码阈值**。

冻结文档：`reports/deployment_direction_20261003/G05_PROTOCOL.json`；protocol_id `G05-LIGHTWEIGHT-PARAM-COMPRESSION-V1`；digest `492576c5d6f8b37a43ac0766f133d2c874ba59bab85026ce9afbcbf322c66cb3`。

## 1. 目标门（任何学生闭环结果之前冻结）

| 指标 | 冻结值 | 来源 |
|---|---:|---|
| home success | ≥75% | 报告书 Lightweight-v1 |
| shifted macro | ≥65% | 同上 |
| 最差单条件 | ≥50% | 同上 |
| 相对同轮教师 home 损失 | ≤5 pp | 同上 |
| 相对教师 shifted macro 损失 | ≤5 pp | 同上 |
| 参数量 | ≤60,000,000 | 同上 |
| 部署权重 | ≤268,435,456 B （256 MiB） | 同上 |
| full-chunk latency p95 | ≤50 ms | 同上 |
| inference peak VRAM | ≤1,073,741,824 B | 同上 |

`freshness.gates_frozen_utc` = `2026-10-04T09:10:00Z`；`first_closed_loop_result_binds_gates = true`——门只能在这份文档里、在第一个闭环结果出现之前改动一次（新 protocol version），结果出现后**不得**改门。

协议校验器另外强制：任何 version 都不许把自己的质量门抬到注册上限之上、不许把损失 allowance 放宽到 5pp 之上、不许把尺寸门放宽到 60M/256MiB/50ms/1GiB 之上。改门只能作为新版本被记录，不能悄悄放宽。

## 2. 开发门 vs 确认门

- **开发门（G05）**：上面这一组绝对门 + 相对教师 margin。G05 的 reset 窗口是注册的新窗口，但结果只算 development。
- **确认门（G06）**：单一获胜策略、完全新的 reset 窗口、教师同时跑、结果出现前完成 power/sample-size freeze、至少报告 condition-level interval、不用平均值掩盖失败方向。训练方法的可重复性主张需要 fresh student seed；只验证 checkpoint 则不必重新训练。

## 3. 统计单位与 missing handling

- 统计单位：每个 (模型, 条件, reset) 一个 episode；25 个共享 reset × 5 条件 × 5 个模型 = 625 单元。
- `attempts = one_attempt_per_reset_per_model`：不允许 retry-until-success。
- 初始即满足成功谓词的 episode 记 `valid=false`，从速率里剔除；但若某模型全部 episode 都无效，该模型仍然保留在报告里并以 null 速率**失败关闭**。
- missing unit 一律具名列出；覆盖率不完整时自动判定为 `G05_ADMISSION_BLOCKED`，绝不因“差不多跑完”而 PASS。
- 最差单条件是独立门：不允许用 home 平均掩盖空间方向性崩溃。

## 4. 教师/学生信息合同

- 两帧观测、两台 RGB 相机、state 维度 5、horizon 16、executed chunk 6。
- 学生**不得**比教师少用信息；1 帧学生与 2 帧教师比较后的性能下降不许归因于“模型压缩”。
- 教师输入不得出现 object/target ground truth；教师权重 `requires_grad=false`，缓存里只有固定目标张量。
- 归一化：直接复用教师预处理器算术（MEAN_STD 视觉 / MIN_MAX 状态与动作，eps=1e-8），并且**只应用一次**。逐元素一致性实测最大绝对差 0.0。

## 5. 资源账本（阶段化，不一次性授权）

| 阶段 | GPU 上限（协议提案） | 结束条件 |
|---|---:|---|
| G05-A | 5.0 h | `static-implementation-and-cpu-tests` |
| G05-B | 6.0 h | `structure-probe-and-engineering-prefix` |
| G05-C | 6.0 h | `teacher-target-cache` |
| G05-D | 9.0 h | `1000-update-paired-pilot` |
| G05-E | 21.0 h | `four-instance-5000-update-training` |
| G05-F | 11.0 h | `development-evaluation-625-episodes` |

规则：每个阶段需要**自己的**、绑定本 protocol digest 的 authorization；实际测得的 prefix 才是冻结下一阶段真实 cap 的依据；预算账本跨暂停保留，不因暂停或修复而重置。

## 6. 自动验收 schema

`g05_report.evaluate_acceptance(protocol, report)` 读取 protocol 门限并返回：

```json
{
  "verdict": "G05_DEV_GATE_PASS | G05_DEV_GATE_MISS | G05_ADMISSION_BLOCKED",
  "blocking": [
    "coverage incomplete",
    "source closure drift",
    "..."
  ],
  "candidates": {
    "<arm>_seed<seed>": {
      "checks": {},
      "passed": true
    }
  },
  "selected_candidate": "<arm>_seed<seed> | null",
  "qualifying_candidates": [
    "..."
  ]
}
```

`checks` 覆盖：三个绝对速率、三个尺寸/延迟门、覆盖率、源闭包、leakage，以及相对教师的两个 pp margin。任何一个布尔项为 false → 该候选不通过；覆盖率/源闭包/leakage/教师身份任一失败 → 整轮 BLOCKED。

## 7. MODEL_CARD schema（G07 交付时使用）

```json
{
  "schema": "g05-model-card-v1",
  "candidate": "<arm>_seed<seed>",
  "protocol_digest": "492576c5d6f8b37a43ac0766f133d2c874ba59bab85026ce9afbcbf322c66cb3",
  "checkpoint": {
    "path": "...",
    "receipt_sha256": "...",
    "step": 5000,
    "model_digest": "..."
  },
  "training_identity_hash": "...",
  "student": {
    "architecture": "CompactACT-2F",
    "parameter_count": 0,
    "weights_bytes": 0
  },
  "serving": {
    "batch_size": 1,
    "nfe_per_chunk": 1,
    "latency_p50_ms": 0.0,
    "latency_p95_ms": 0.0,
    "peak_vram_bytes": 0
  },
  "quality": {
    "home_rate": 0.0,
    "shifted_macro_rate": 0.0,
    "min_condition_rate": 0.0,
    "per_condition": {}
  },
  "teacher_reference": {
    "model_id": "teacher_ddpm100",
    "home_rate": 0.0,
    "shifted_macro_rate": 0.0,
    "same_resets": true
  },
  "verdict": "DELIVERED_COMPACT_POLICY | DEV_RESULT_NOT_PRODUCT_QUALIFIED | ...",
  "limitations": [
    "simulator-only",
    "development round, not confirmation"
  ]
}
```

只有同时通过质量 + 速度 + 大小的单一候选才能写 `DELIVERED_COMPACT_POLICY`；否则按预注册决策矩阵收口。

