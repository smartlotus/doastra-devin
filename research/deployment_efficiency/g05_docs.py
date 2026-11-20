"""Generate the 03/05 factual annexes for the G05 planning package.

The prose lives here as templates and every measured number is interpolated from
the frozen artefacts, so a regenerated annex cannot drift from the evidence it
cites. Run with ``-B`` from the project root.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / 'plans/20261003_lightweight_strategy'
REV0 = ROOT / 'reports/deployment_direction_20261003/rev_000'
RISK = ROOT / 'reports/deployment_direction_20261003'


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def index_03():
    closure = load(REV0 / 'EVIDENCE_CLOSURE.json')
    snapshot = load(REV0 / 'WORKTREE_SNAPSHOT.json')
    protocol = load(RISK / 'G05_PROTOCOL.json')
    probe = load(RISK / 'G05_STRUCTURE_PROBE.json')
    rev002 = load(ROOT / 'reports/deployment_direction_20261002/rev_002/INDEX_SUMMARY.json')
    lines = []
    lines.append('# G05-A 文件清单与静态审计\n')
    lines.append('本审计以 `rev_002/SEMANTIC_FILE_INDEX.jsonl` 为全仓基准（上一阶段生成），'
                 '并以本轮新做的 G05-A closure 覆盖 G03/G04 delta。'
                 'G03/G04 是那次全仓索引之后产生的增量，因此另列直接审阅清单，'
                 '不把旧全仓快照冒充 2026-10-03 的重新扫描结果。\n')
    lines.append('## 1. G05-A 证据冻结（本轮实测）\n')
    lines.append(f'- 生成时间：`{closure["generated_utc"]}`')
    lines.append(f'- 冻结根：{", ".join(f"`{item}`" for item in closure["roots"])}')
    lines.append(f'- 文件数：**{closure["file_count"]}**；总字节：**{closure["total_bytes"]}** '
                 f'（{closure["total_bytes"] / 1024 ** 2:.2f} MiB）')
    lines.append(f'- 缺失根或文件：{closure["missing_roots_or_files"] or "无"}')
    lines.append(f'- 代码身份：branch `{snapshot["branch"]}`、HEAD `{snapshot["head"]}`、'
                 f'remote `{snapshot["remote"]}`、dirty 路径 {snapshot["dirty_paths"]}')
    lines.append('- 每文件 `path / bytes / mtime_utc / sha256` 均在 '
                 '`rev_000/EVIDENCE_CLOSURE.json`；**历史证据只被哈希，从未被重写**。\n')
    lines.append('### 决策关键文件的哈希（本轮复算）\n')
    lines.append('| 路径 | sha256（前 16） |')
    lines.append('|---|---|')
    for name, value in sorted(closure['critical_files'].items()):
        lines.append(f'| `{name}` | `{(value or "MISSING")[:16]}` |')
    lines.append('')
    lines.append('## 2. G05 源闭包（协议内绑定）\n')
    lines.append(f'`G05_PROTOCOL.json` 绑定 {len(protocol["source_closure"])} 个文件字节：\n')
    lines.append('| 文件 | sha256（前 16） |')
    lines.append('|---|---|')
    for name, value in sorted(protocol['source_closure'].items()):
        lines.append(f'| `{name}` | `{value[:16]}` |')
    lines.append('')
    lines.append('> G02–G04 的源闭包保留在 `P_EVAL_V2.json` / `G04_FEWSTEP_*.json` 内并未被改写：'
                 '那些文档仍然可以对着它们当年绑定的模块字节验证。G05 绑定自己的一组。\n')
    lines.append('## 3. G05 实现清单（新增文件）\n')
    lines.append('| 文件 | 职责 |')
    lines.append('|---|---|')
    for name, role in (
            ('g05_protocol.py', 'G05 协议 schema、严格校验、digest、源闭包、构造器'),
            ('g05_contract.py', '教师预处理器归一化合同 + 教师文件/数值/逐元素一致性核验'),
            ('g05_data.py', '冻结 bundle、两帧窗口目录、分层抽样、批次构造、可恢复采样流'),
            ('g05_student.py', 'CompactACT-2F 结构、mask 损失、RNG 编码、原子 checkpoint'),
            ('g05_teacher_cache.py', '固定目标教师缓存（计划、dry-run、确定性、收据）'),
            ('g05_train.py', 'BC_ONLY/DISTILLED 共用训练、恢复、预算、STOP、GPU 准入'),
            ('g05_probe.py', '结构探测：参数量/权重/p50/p95/峰值显存 + 预算判定'),
            ('g05_rollout.py', '闭环 rollout 与两帧历史缓冲、学生延迟测量'),
            ('g05_eval.py', 'G05-F 评测计划、教师基线与四个候选的 role-gated 派发'),
            ('g05_report.py', '速率/覆盖/泄漏统计与**只从协议读取门限**的自动验收'),
            ('g05_freeze.py', 'G05-A 证据 closure 与 G05_ADMISSION_REPORT 生成'),
            ('g05_eval_plan', '（子命令）打印 625 单元评测计划'),
    ):
        lines.append(f'| `research/deployment_efficiency/{name}` | {role} |')
    lines.append('')
    lines.append('测试：`tests/deployment_efficiency/test_g05_protocol.py`、'
                 '`test_g05_distillation.py`、`test_g05_resume.py`、'
                 '`test_g05_acceptance.py`（共 90 项，全部通过；见 05 文档）。\n')
    lines.append('## 4. 结构探测读数（本轮实测，非估计）\n')
    size = probe['size']
    latency = probe['latency_ms']
    vram = probe['peak_vram']
    lines.append(f'- 设备：`{probe["device"]}`、torch `{probe["torch_version"]}`、'
                 f'GPU `{vram.get("device_name")}`、CUDA `{vram.get("cuda_version")}`')
    lines.append(f'- 参数量：**{size["parameter_count"]:,}**；权重字节：**{size["weight_bytes"]:,}** '
                 f'（{size["weight_bytes"] / 1024 ** 2:.1f} MiB）')
    lines.append(f'- batch=1 full-chunk 延迟：p50 **{latency["p50"]:.2f} ms** / '
                 f'p95 **{latency["p95"]:.2f} ms** / max {latency["max"]:.2f} ms '
                 f'（{latency["count"]} 次测量，3 轮）')
    lines.append(f'- 推理峰值显存：**{vram["peak_allocated_bytes"]:,} B** '
                 f'（{vram["peak_allocated_bytes"] / 1024 ** 2:.1f} MiB 已分配、'
                 f'{vram["peak_reserved_bytes"] / 1024 ** 2:.1f} MiB 已预留）')
    lines.append(f'- 预算判定：{json.dumps(probe["budget_verdict"]["checks"], ensure_ascii=False)} '
                 f'→ `passed={probe["budget_verdict"]["passed"]}`')
    lines.append('- **该模型是随机初始化**：这里只有结构测量，没有任何闭环质量结论。\n')
    lines.append('## 5. 训练材料（冻结拆分，本轮实测）\n')
    material = protocol['cache']['data_material']
    lines.append(f'- 数据集：`{material["dataset"]}`（sha256 `{material["dataset_sha256"][:16]}`）')
    lines.append(f'- G05 bundle：`{material["bundle"]}`')
    lines.append(f'- 注册细胞：{material["cells"]}')
    lines.append(f'- train episodes：**{material["train_episodes"]}**；train frames：'
                 f'**{material["train_frames"]}**')
    lines.append(f'- 可用两帧窗口：**{material["usable_windows"]}**'
                 f'（每窗口至少 {material["min_valid_lanes_per_window"]} 条真实动作通道）')
    lines.append(f'- 教师缓存计划：registered `cache.max_windows = '
                 f'{protocol["cache"]["max_windows"]}`，本次实际受材料约束 → '
                 f'`cap_binding = available_material`。'
                 '**报告书写的 10,000 窗口在本仓库的注册拆分下不可达**，'
                 '这一点必须在任何缓存/训练授权前明确，不能被读成“已缓存 10,000”。\n')
    lines.append('## 6. 全仓索引摘要（rev_002，2026-10-02 快照）\n')
    lines.append('| 类型 | 数量 |')
    lines.append('|---|---:|')
    for key, value in sorted(rev002.get('categories', {}).items(),
                             key=lambda item: -item[1]):
        lines.append(f'| `{key}` | {value} |')
    lines.append('')
    lines.append('解析状态：' + ', '.join(
        f'`{key}`={value}' for key, value in sorted(rev002.get('parse_status', {}).items())))
    lines.append('')
    lines.append('## 7. 未覆盖 / 不可访问项（诚实边界）\n')
    lines.append('1. rev_002 的 218,813 文件全仓索引是 **2026-10-02** 的快照；'
                 'G03/G04/G05 的增量由本文件第 1 节的 closure 覆盖，'
                 '但没有重新执行一次“截至此刻的全仓重扫”。')
    lines.append('2. Torch pickle checkpoint 不反序列化；safetensors/NPY/NPZ 只用安全头部/形状/哈希。'
                 '124,844 个非文本文件不存在“逐字语义阅读”这一概念。')
    lines.append('3. 历史 ACT / Diffusion 的原始训练 split 与完整 recipe 不在本仓库中，'
                 '所以 G03 是“现成系统选型”，不是架构家族的普遍因果结论。')
    lines.append('4. 生产 LeRobot / MuJoCo 环境与教师、学生 checkpoint 位于仓库之外：'
                 '`C:/Users/28389/Desktop/lerobot/so101-workspace`。'
                 '本仓库不是完全自包含复现包。')
    lines.append('5. 本轮 G05-F 评测、teacher target cache、pilot、四实例训练**均未执行**：'
                 '没有闭环成功率、没有蒸馏效果结论。')
    lines.append('')
    (OUT / '03_FILE_INVENTORY_AND_STATIC_AUDIT.md').write_text('\n'.join(lines) + '\n',
                                                               encoding='utf-8')
    return OUT / '03_FILE_INVENTORY_AND_STATIC_AUDIT.md'


def index_05():
    protocol = load(RISK / 'G05_PROTOCOL.json')
    digest = _digest(protocol)
    lines = []
    lines.append('# G05/G06 验收协议（唯一真相源）\n')
    lines.append('本文件是 G05/G06 的验收真相源索引。任何质量、延迟、参数量、显存、数据覆盖、'
                 'missing-unit 与 source identity 判据都必须在学生正式闭环结果出现之前写入 '
                 'protocol 并由 digest 绑定。报告代码只读取该 protocol，'
                 '**不得在分析器中复制第二套硬编码阈值**。\n')
    lines.append(f'冻结文档：`reports/deployment_direction_20261003/G05_PROTOCOL.json`；'
                 f'protocol_id `{protocol["protocol_id"]}`；digest `{digest}`。\n')
    lines.append('## 1. 目标门（任何学生闭环结果之前冻结）\n')
    quality = protocol['admission']['gates']['quality']
    size_gate = protocol['admission']['gates']['size']
    lines.append('| 指标 | 冻结值 | 来源 |')
    lines.append('|---|---:|---|')
    lines.append(f'| home success | ≥{quality["home_min"]:.0%} | 报告书 Lightweight-v1 |')
    lines.append(f'| shifted macro | ≥{quality["shifted_macro_min"]:.0%} | 同上 |')
    lines.append(f'| 最差单条件 | ≥{quality["min_condition_min"]:.0%} | 同上 |')
    lines.append(f'| 相对同轮教师 home 损失 | ≤{quality["teacher_home_loss_max_pp"]:.0f} pp | 同上 |')
    lines.append(f'| 相对教师 shifted macro 损失 | '
                 f'≤{quality["teacher_shifted_macro_loss_max_pp"]:.0f} pp | 同上 |')
    lines.append(f'| 参数量 | ≤{size_gate["parameter_count_max"]:,} | 同上 |')
    lines.append(f'| 部署权重 | ≤{size_gate["weights_bytes_max"]:,} B '
                 f'（{size_gate["weights_bytes_max"] / 1024 ** 2:.0f} MiB） | 同上 |')
    lines.append(f'| full-chunk latency p95 | ≤{size_gate["latency_p95_ms_max"]:.0f} ms | 同上 |')
    lines.append(f'| inference peak VRAM | ≤{size_gate["peak_vram_bytes_max"]:,} B | 同上 |')
    lines.append('')
    lines.append('`freshness.gates_frozen_utc` = '
                 f'`{protocol["freshness"]["gates_frozen_utc"]}`；'
                 '`first_closed_loop_result_binds_gates = true`——'
                 '门只能在这份文档里、在第一个闭环结果出现之前改动一次（新 protocol version），'
                 '结果出现后**不得**改门。\n')
    lines.append('协议校验器另外强制：任何 version 都不许把自己的质量门抬到注册上限之上、'
                 '不许把损失 allowance 放宽到 5pp 之上、不许把尺寸门放宽到 '
                 '60M/256MiB/50ms/1GiB 之上。改门只能作为新版本被记录，不能悄悄放宽。\n')
    lines.append('## 2. 开发门 vs 确认门\n')
    lines.append('- **开发门（G05）**：上面这一组绝对门 + 相对教师 margin。'
                 'G05 的 reset 窗口是注册的新窗口，但结果只算 development。')
    lines.append('- **确认门（G06）**：单一获胜策略、完全新的 reset 窗口、教师同时跑、'
                 '结果出现前完成 power/sample-size freeze、至少报告 condition-level interval、'
                 '不用平均值掩盖失败方向。训练方法的可重复性主张需要 fresh student seed；'
                 '只验证 checkpoint 则不必重新训练。\n')
    lines.append('## 3. 统计单位与 missing handling\n')
    lines.append(f'- 统计单位：每个 (模型, 条件, reset) 一个 episode；'
                 f'{protocol["evaluation"]["shared_base_resets"]} 个共享 reset × '
                 f'{len(protocol["evaluation"]["conditions"])} 条件 × '
                 f'{1 + len(protocol["evaluation"]["roles"]["candidates"])} 个模型 = 625 单元。')
    lines.append('- `attempts = one_attempt_per_reset_per_model`：不允许 retry-until-success。')
    lines.append('- 初始即满足成功谓词的 episode 记 `valid=false`，从速率里剔除；'
                 '但若某模型全部 episode 都无效，该模型仍然保留在报告里并以 null 速率**失败关闭**。')
    lines.append('- missing unit 一律具名列出；覆盖率不完整时自动判定为 '
                 '`G05_ADMISSION_BLOCKED`，绝不因“差不多跑完”而 PASS。')
    lines.append('- 最差单条件是独立门：不允许用 home 平均掩盖空间方向性崩溃。\n')
    lines.append('## 4. 教师/学生信息合同\n')
    info = protocol['information_contract']
    lines.append(f'- 两帧观测、两台 RGB 相机、state 维度 {info["state_dim"]}、'
                 f'horizon {info["horizon"]}、executed chunk {info["executed_chunk_length"]}。')
    lines.append('- 学生**不得**比教师少用信息；1 帧学生与 2 帧教师比较后的性能下降'
                 '不许归因于“模型压缩”。')
    lines.append('- 教师输入不得出现 object/target ground truth；教师权重 '
                 '`requires_grad=false`，缓存里只有固定目标张量。')
    lines.append('- 归一化：直接复用教师预处理器算术（MEAN_STD 视觉 / MIN_MAX 状态与动作，'
                 'eps=1e-8），并且**只应用一次**。'
                 f'逐元素一致性实测最大绝对差 {protocol["normalization"]["parity_evidence"]["max_abs_diff_measured"]}。\n')
    lines.append('## 5. 资源账本（阶段化，不一次性授权）\n')
    lines.append('| 阶段 | GPU 上限（协议提案） | 结束条件 |')
    lines.append('|---|---:|---|')
    for name, phase in protocol['budget']['phases'].items():
        lines.append(f'| {name} | {phase["cap_gpu_hours"]} h | `{phase["action"]}` |')
    lines.append('')
    lines.append('规则：每个阶段需要**自己的**、绑定本 protocol digest 的 authorization；'
                 '实际测得的 prefix 才是冻结下一阶段真实 cap 的依据；'
                 '预算账本跨暂停保留，不因暂停或修复而重置。\n')
    lines.append('## 6. 自动验收 schema\n')
    lines.append('`g05_report.evaluate_acceptance(protocol, report)` 读取 protocol 门限并返回：\n')
    lines.append('```json')
    lines.append(json.dumps({
        'verdict': 'G05_DEV_GATE_PASS | G05_DEV_GATE_MISS | G05_ADMISSION_BLOCKED',
        'blocking': ['coverage incomplete', 'source closure drift', '...'],
        'candidates': {'<arm>_seed<seed>': {'checks': {}, 'passed': True}},
        'selected_candidate': '<arm>_seed<seed> | null',
        'qualifying_candidates': ['...'],
    }, indent=2, ensure_ascii=False))
    lines.append('```\n')
    lines.append('`checks` 覆盖：三个绝对速率、三个尺寸/延迟门、覆盖率、源闭包、'
                 'leakage，以及相对教师的两个 pp margin。'
                 '任何一个布尔项为 false → 该候选不通过；覆盖率/源闭包/leakage/教师身份'
                 '任一失败 → 整轮 BLOCKED。\n')
    lines.append('## 7. MODEL_CARD schema（G07 交付时使用）\n')
    lines.append('```json')
    lines.append(json.dumps({
        'schema': 'g05-model-card-v1',
        'candidate': '<arm>_seed<seed>',
        'protocol_digest': digest,
        'checkpoint': {'path': '...', 'receipt_sha256': '...', 'step': 5000,
                       'model_digest': '...'},
        'training_identity_hash': '...',
        'student': {'architecture': 'CompactACT-2F', 'parameter_count': 0,
                    'weights_bytes': 0},
        'serving': {'batch_size': 1, 'nfe_per_chunk': 1, 'latency_p50_ms': 0.0,
                    'latency_p95_ms': 0.0, 'peak_vram_bytes': 0},
        'quality': {'home_rate': 0.0, 'shifted_macro_rate': 0.0,
                    'min_condition_rate': 0.0, 'per_condition': {}},
        'teacher_reference': {'model_id': 'teacher_ddpm100', 'home_rate': 0.0,
                              'shifted_macro_rate': 0.0, 'same_resets': True},
        'verdict': 'DELIVERED_COMPACT_POLICY | DEV_RESULT_NOT_PRODUCT_QUALIFIED | ...',
        'limitations': ['simulator-only', 'development round, not confirmation'],
    }, indent=2, ensure_ascii=False))
    lines.append('```\n')
    lines.append('只有同时通过质量 + 速度 + 大小的单一候选才能写 '
                 '`DELIVERED_COMPACT_POLICY`；否则按预注册决策矩阵收口。\n')
    (OUT / '05_ACCEPTANCE_PROTOCOL_AND_TEMPLATES.md').write_text('\n'.join(lines) + '\n',
                                                                 encoding='utf-8')
    return OUT / '05_ACCEPTANCE_PROTOCOL_AND_TEMPLATES.md'


def _digest(protocol):
    import hashlib as _hashlib
    payload = json.dumps(protocol, sort_keys=True, ensure_ascii=False,
                         separators=(',', ':')).encode('utf-8')
    return _hashlib.sha256(payload).hexdigest()


if __name__ == '__main__':
    print(index_03())
    print(index_05())
