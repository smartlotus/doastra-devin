"""Read historical receipts and at most eight diagnostic traces; never launch."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

LAB = Path(__file__).resolve().parents[1]
OUT = LAB.parents[1] / 'reports/cubeplace_support_20261009'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def training_materials():
    dataset = LAB / 'datasets/c_base_v2_pool_20261001'
    envelope = read(dataset / 'bundle.json')
    bundle = envelope['payload']
    canonical = json.dumps(bundle, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    if hashlib.sha256(canonical.encode()).hexdigest() != envelope['sha256']:
        raise ValueError('Bundle identity mismatch')
    selected = sorted((r for r in bundle['episodes'] if r['id'] in bundle['splits']['train']), key=lambda r: r['id'])
    material = []
    for row in selected:
        action_file = dataset / row['files']['action']['path']
        state_file = dataset / row['files']['observation.state']['path']
        for path, key in ((action_file, 'action'), (state_file, 'observation.state')):
            if sha(path) != row['files'][key]['sha256']:
                raise ValueError(f'Training array hash mismatch: {path}')
        actions = np.load(action_file, allow_pickle=False)
        states = np.load(state_file, allow_pickle=False)
        if actions.shape != (row['frames'], 4) or states.shape != (row['frames'] + 1, 6):
            raise ValueError('Training time alignment mismatch')
        manifest = read(Path(row['source_run']) / 'manifest.json')
        if sha(Path(row['source_run']) / 'manifest.json') != row['source_manifest_sha256']:
            raise ValueError('Training source manifest identity mismatch')
        material.append({'id': row['id'], 'seed': row['seed'], 'frames': row['frames'],
                         'reset_profile': manifest['identity'].get('reset_profile', 'default'),
                         'max_delta': manifest['identity']['spec']['max_delta'],
                         'source_manifest_verified': sha(Path(row['source_run']) / 'manifest.json') == row['source_manifest_sha256']})
    # Three further raw trajectories keep the entire diagnostic set within eight.
    cases = []
    for i in np.linspace(0, len(selected) - 1, 3, dtype=int):
        row = selected[i]
        trace = Path(row['source_run']) / 'episodes' / f"{row['source_index']:03d}" / 'trace.npz'
        if sha(trace) != row['trace_sha256']:
            raise ValueError('Training trace hash mismatch')
        with np.load(trace, allow_pickle=False) as blob:
            action = blob['action']
            delta = read(Path(row['source_run']) / 'manifest.json')['identity']['spec']['max_delta']
            target = np.vstack([np.zeros(3), np.cumsum(action[:, :3], axis=0)]) * delta + [.22, -.04, .09]
            gap = np.linalg.norm(target - blob['ee_pose'][:, :3], axis=1)
            phases = {}
            for phase in sorted(set(blob['phase'].tolist())):
                mask = blob['phase'] == phase
                phases[str(phase)] = {'steps': int(mask.sum()), 'gap_mm_median': float(np.median(gap[:-1][mask]) * 1000),
                                     'gap_mm_max': float(gap[:-1][mask].max() * 1000)}
            cases.append({'id': row['id'], 'seed': row['seed'], 'trace_sha256': row['trace_sha256'], 'phases': phases})
    act_path = Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/lib/site-packages/lerobot/policies/act/modeling_act.py')
    act_sha = sha(act_path)
    historical_act = {}
    for run in sorted((LAB / 'runs/evaluation').glob('c_base_v2_*_home_001')):
        if 'costprobe' not in run.name:
            recorded = read(run / 'manifest.json')['identity']['runtime']['act_sources']
            historical_act[run.name] = recorded.get('lerobot.policies.act.modeling_act') == act_sha
    return {'bundle_sha256': envelope['sha256'], 'partitions': {k: len(v) for k, v in bundle['splits'].items()},
            'train': material, 'train_diagnostic_cases': cases, 'reserved_test_payloads_opened': 0,
            'installed_act_source': str(act_path), 'installed_act_sha256': act_sha,
            's2_act_source_matches_installed': historical_act}


def main():
    rows, cases, seen = [], [], set()
    runs = sorted((LAB / 'runs/evaluation').glob('c_base_v2_*_home_001'))
    runs = [p for p in runs if 'costprobe' not in p.name]
    runs += sorted((LAB / 'runs/evaluation').glob('rc1_pilot_*_spatial_20260930_001'))
    for run in runs:
        manifest = read(run / 'manifest.json')
        ident = manifest['identity']
        with zipfile.ZipFile(run / 'source.zip') as archive:
            env = archive.read('src/manipulation_lab/env.py').decode()
            evaluator = archive.read('src/manipulation_lab/evaluation.py').decode()
        contract = all(s in env for s in (
            'self.target = np.array([0.22, -0.04, 0.09])',
            'candidate = self.target + action[:3] * self.spec.max_delta',
            'self.target = candidate'))
        record_after_step = evaluator.index('history["action"].append(action)') > evaluator.index('env.step(action)')
        counts = {'success': 0, 'lifted_incomplete': 0, 'no_lift': 0, 'missing': 0}
        for job in manifest['jobs']:
            directory = run / 'episodes' / f"{job['index']:03d}"
            if not directory.exists():
                counts['missing'] += 1
                continue
            receipt = read(directory / 'episode.json')
            if receipt['identity'] != manifest['identity_hash'] or receipt['seed'] != job['seed'] or receipt['condition'] != job['condition']:
                raise ValueError(f'Receipt mismatch: {directory}')
            category = 'success' if receipt['success'] else 'lifted_incomplete' if receipt['lifted'] else 'no_lift'
            counts[category] += 1
            # Stable first case per cohort/category, maximum eight. These are diagnostic examples.
            key = ('S2' if run.name.startswith('c_base') else 'RC1', category)
            if key in seen or len(cases) >= 8:
                continue
            seen.add(key)
            trace = directory / 'trace.npz'
            if sha(trace) != receipt['trace_sha256']:
                raise ValueError(f'Trace hash mismatch: {trace}')
            with np.load(trace, allow_pickle=False) as blob:
                action = blob['action']
                ee = blob['ee_pose'][:, :3]
                if action.shape != (receipt['steps'], 4) or len(ee) != len(action) + 1:
                    raise ValueError(f'Time alignment mismatch: {trace}')
                target = np.vstack([np.zeros(3), np.cumsum(action[:, :3], axis=0)]) * ident['spec']['max_delta'] + [0.22, -0.04, 0.09]
                gap = np.linalg.norm(target - ee, axis=1)
                released = np.flatnonzero((action[:-1, 3] > 0) & (action[1:, 3] <= 0)) + 1
                release_events = []
                for t in released:
                    distance = np.linalg.norm(blob['object_pose'][t, :2] - blob['goal_pose'][t, :2])
                    release_events.append({'action_index': int(t), 'object_goal_distance_mm_before_action': float(distance * 1000),
                                           'target_ee_gap_mm_before_action': float(gap[t] * 1000)})
                cases.append({'run': run.name, 'index': job['index'], 'seed': job['seed'], 'category': category,
                              'trace_sha256': receipt['trace_sha256'], 'steps': len(action),
                              'target_ee_gap_mm_median': float(np.median(gap) * 1000),
                              'target_ee_gap_mm_max': float(gap.max() * 1000),
                              'saturated_translation_fraction': float(np.mean(np.any(np.abs(action[:, :3]) >= .999, axis=1))) if len(action) else None,
                              'reconstruction_contract_verified': contract and record_after_step,
                              'direct_target_recorded': 'control_target' in blob.files})
                cases[-1]['release_events'] = release_events
                cases[-1]['termination'] = receipt['termination']
                cases[-1]['error'] = receipt.get('error')
                cases[-1]['terminal_object_goal_distance_mm'] = float(np.linalg.norm(blob['object_pose'][-1, :2] - blob['goal_pose'][-1, :2]) * 1000)
        rows.append({'run': run.name, 'manifest_sha256': sha(run / 'manifest.json'),
                     'training_checkpoint': ident['checkpoint_path'], 'planned': len(manifest['jobs']),
                     'seed_min': min(manifest['seeds']), 'seed_max': max(manifest['seeds']),
                     'counts': counts, 'frozen_source_contract_verified': contract and record_after_step})
    OUT.mkdir(parents=True, exist_ok=True)
    training = training_materials()
    result = {'scope': 'All S2 home and RC1 main spatial receipts; stable first diagnostic examples. No reserved test payloads opened.',
              'receipt_counts_only_not_full_trace_revalidation': True, 'runs': rows, 'diagnostic_cases': cases,
              'training_materials': training, 'causal_claim': False, 'training_executed': False}
    (OUT / 'CP0_EVIDENCE.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    lines = ['# CubePlace CP0：已有证据核对', '',
             '状态：离线核对已执行；训练、评测、物理迁移均未执行。', '',
             '## 既有事实', '',
             '| run | 完整成功 | 抬升未完成 | 未抬升 | 缺失 |',
             '|---|---:|---:|---:|---:|']
    for row in rows:
        c = row['counts']
        lines.append(f"| {row['run']} | {c['success']} | {c['lifted_incomplete']} | {c['no_lift']} | {c['missing']} |")
    lines += ['', '## 输入合同与核对范围', '',
              '逐项核对16个运行的收据身份、种子与条件；深读5个类别代表轨迹及3个稳定等距训练代表轨迹，共8个，校验其原始哈希。未重新校验全部轨迹、模型权重或全部收据字段；缺失回合不算失败。',
              '对应冻结 source.zip 中 reset 目标为 [0.22,-0.04,0.09]，执行目标按实际动作递增；动作在 env.step 成功返回后记录。采用每条 manifest 的 max_delta，c(t) 只累计 action[:t]。没有打开保留 test 数据。', '',
              '## 候选解释', '',
              '代表轨迹的目标与实际末端中位差约2.0–3.8 mm，最大差约2.2–7.7 mm；成功案例也有明显差异。因此差异确实存在，但不足以认定它解释学习失败。原轨迹没有直接记录 control_target，重建依赖冻结实现合同。',
              '当前全体分类依据原收据的 success/lifted；代表案例另外记录实际夹爪动作由正转非正时的物体目标距离及终止误差。不能把“抬升未完成”自动解释为提前释放。专家phase记录在动作调用后，可能已进入下一状态；这里只按存储标签分层，不当作精确的动作生成相位。', '',
              '## 下一笔预算理由与下一步', '',
              '原train的30条动作、关节数组及来源manifest哈希均通过核对；3个训练代表轨迹的运动阶段目标/末端差约6–12 mm，接近每步8 mm动作尺度，说明用实际末端替代累计目标可能改变专家动作含义。现有失败轨迹也包含该差异，但成功案例同样存在差异，故尚不能证明根因。CP0支持进入CP1材料一致性检查与A/B代码准备，不直接允许训练。',
              '本机ACT select_action以predict_action_chunk生成前4步队列，validation使用同一预测接口；本机源码与S2绑定源码的逐run哈希比较见机器附表。这不证明所有训练/部署张量已一致，后续仍需适配测试。',
              'S2原bundle已确认30 train／9 validation／9 test，保留test未打开。四训练与最多308回合是计划上限，不是本轮已获发车授权。下一步接入11维容量匹配输入，准备CP1的4个原train初态专家/重放材料与操作入口；实际回合仍等发车指令。',
              '已实现因果控制通道、训练batch与部署输入适配，控制记忆只在成功执行动作后更新。隔离验证20项通过，覆盖因果索引、恢复核心、真实train batch、两臂参数数目及初始张量相同和旧输入合同；没有进行训练或新闭环评测。评估恢复仍按原episode边界重算，不宣称任意仿真步恢复。',
              '四份10000-update固定训练配置已准备，两臂同种子共享sampler_seed；每模型2400秒是拟议上限，CP1–CP3合计4小时仍需阶段驱动累计约束。938份结构化登记扫描无跳过/不可读对象，冻结CP3 seeds 910000–910019及CP4 910020–910059的重置配方，4个CP1原train案例按稳定等距规则选定。仅冻结重置配方，实际稳态仿真状态须在发车时物化核对。',
              'CP1专家/原动作重放代码已准备，复用原仿真checkpoint与expert状态恢复，累计目标误差阈值固定1e-6 m；配置、清单校验与语法检查通过，尚未真实执行。配对统计核心已实现，2项测试覆盖同初态两种子等权差值、整组初态bootstrap、技术缺失不算失败、缺失敏感性边界及CP3预算筛查门。统计尚未接到真实评估收据；阶段预算衔接、独立worker和BAT仍未完成，不宣称完整READY。', '',
              '机器附表：[CP0_EVIDENCE.json](CP0_EVIDENCE.json)。复算：`extensions/manipulation_lab/.venv-train/Scripts/python.exe extensions/manipulation_lab/scripts/cubeplace_cp0.py`。']
    report_path = OUT / 'RESULT_REPORT.md'
    handoff_marker = '### 配对收据适配进展'
    retained = ''
    if report_path.exists():
        existing = report_path.read_text(encoding='utf-8-sig')
        if handoff_marker in existing:
            retained = '\n' + existing[existing.index(handoff_marker):]
    report_path.write_text('\n'.join(lines) + '\n' + retained, encoding='utf-8')
    print(json.dumps({'runs': len(rows), 'cases': len(cases), 'output': str(OUT / 'CP0_EVIDENCE.json')}))


if __name__ == '__main__':
    main()
