"""Independent offline recomputation of the P1 paper's committed evidence.

Read-only for all experiment inputs. Outputs belong only to this revision.
This checks saved physical traces, not new simulation replay or RGB recovery.
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUN = ROOT / 'runs/p1_closeout_20261008'
NAMES = ['fte_6101', 'fte_6102', 'imagenet_frozen_6101',
         'imagenet_frozen_6102', 'imagenet_finetuned_6101',
         'imagenet_finetuned_6102', 'teacher', 'hold']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def wilson(k, n):
    z = 1.959963984540054
    center = (k/n + z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt((k/n)*(1-k/n)/n + z*z/(4*n*n))/(1+z*z/n)
    return [center-half, center+half]


def paired(control, candidate):
    seeds = sorted(control)
    require(seeds == sorted(candidate), 'unpaired reset sets')
    c = np.array([control[s]['success'] for s in seeds], dtype=int)
    t = np.array([candidate[s]['success'] for s in seeds], dtype=int)
    d = t-c
    wins, losses = int((d == 1).sum()), int((d == -1).sum())
    m = wins+losses
    p = min(1., 2*sum(math.comb(m, i) for i in range(min(wins, losses)+1))/2**m) if m else 1.
    rng = np.random.default_rng(7301)
    samples = d[rng.integers(0, len(seeds), (10000, len(seeds)))].mean(axis=1)*100
    return {'pairs': len(seeds), 'wins': wins, 'losses': losses,
            'difference_pp': float(d.mean()*100), 'mcnemar_p': p,
            'paired_bootstrap_95_pp': np.percentile(samples, [2.5, 97.5]).tolist(),
            'bootstrap_seed': 7301}


def audit():
    sources = {}
    def pin(path):
        path = Path(path)
        value = sha(path)
        sources[path.relative_to(ROOT).as_posix()] = value
        return value
    cfg_path = ROOT / 'plans/20261008_p1_closeout/CONTRACT.json'
    cfg = read(cfg_path); pin(cfg_path)
    teacher_config_path=Path(cfg['teacher_prior']['source'])/'config.json'
    teacher_config=read(teacher_config_path)
    require(sha(teacher_config_path)==cfg['inputs'][str(teacher_config_path)],'teacher observation configuration drift')
    for camera in ('cam_top','cam_side'):
        require(teacher_config['input_features']['observation.images.'+camera]['shape']==[3,224,224], 'teacher RGB shape differs')
    historical = read(RUN/'ANALYSIS.json'); pin(RUN/'ANALYSIS.json')
    state = read(RUN/'PIPELINE_STATE.json'); pin(RUN/'PIPELINE_STATE.json')
    require(state['status'] == 'COMPLETE', 'P1 is not terminal')
    for record in state['stages'].values():
        path = Path(record['run'])/'RESULT.json'
        require(record['status'] == 'COMPLETE' and pin(path) == record['sha256'], 'stage identity drift')
    all_rows, initial_hashes, summary = {}, {}, {}
    initial_arrays = {}
    trace_count, action_count, image_trace_count = 0, 0, 0
    records = []
    for name in NAMES:
        result_path = RUN/'evaluation'/name/'RESULT.json'
        result = read(result_path); pin(result_path)
        unit_dir = result_path.parent/'units/evaluation'
        rows = {}
        require(len(result['rows']) == 100, f'{name}: wrong denominator')
        require(len(list(unit_dir.glob('*.json'))) == 100, f'{name}: extra/missing committed units')
        for row in result['rows']:
            seed = row['reset_seed']
            require(seed not in rows and row['valid'] and not row['initial_success'], 'invalid/duplicate episode')
            key = f'{name}|home|{seed}'
            stem = hashlib.sha256(key.encode()).hexdigest()
            receipt_path = unit_dir/(stem+'.json')
            arrays_path = unit_dir/(stem+'.npz')
            receipt = read(receipt_path); pin(receipt_path)
            require(receipt['key'] == key and receipt['row'] == row, 'receipt row drift')
            require(pin(arrays_path) == receipt['arrays_sha256'], 'trace checksum mismatch')
            with np.load(arrays_path, allow_pickle=False) as raw:
                a = {k: raw[k] for k in raw.files}
            require(all(np.isfinite(v).all() for v in a.values()), 'nonfinite trace')
            if 'cam_top_subsampled' in a:
                require(a['cam_top_subsampled'].shape[1:]==(224,224,3), 'actual P1 RGB dimensions differ')
                image_trace_count+=1
            steps = row['steps']; action_count += steps
            require(a['action_xy'].shape == (steps, 2), 'action length mismatch')
            require(all(len(a[k]) == steps+1 for k in ('dxy', 'yaw_error_deg', 'block_xy', 'target_xy', 'joint_state', 'ee_xy')), 'physical trace length mismatch')
            dxy = np.linalg.norm(a['block_xy']-a['target_xy'], axis=1)
            require(np.allclose(dxy, a['dxy'], atol=1e-12, rtol=0), 'distance differs from physical XY')
            yaw = a['yaw_error_deg']
            require(np.allclose(np.abs(a['signed_yaw_error_deg']), yaw, atol=1e-12, rtol=0), 'signed yaw mismatch')
            successes = np.flatnonzero((dxy <= .015) & (yaw <= 5.))
            success = len(successes) > 0
            require(success == row['success'], 'success predicate drift')
            require(not success or int(successes[0]) == steps == row['first_success_step'], 'first attainment mismatch')
            require(success or steps == 1000, 'incomplete non-success episode')
            require(np.isclose(dxy[-1], row['final_dxy'], atol=1e-12, rtol=0), 'terminal distance drift')
            require(np.isclose(yaw[-1], row['final_yaw_error_deg'], atol=1e-12, rtol=0), 'terminal yaw drift')
            near = bool((dxy < .030).any()); closed = bool((yaw <= 5.).any())
            contact = bool(a['ee_block_contact'].any())
            stage = ('complete' if success else ('rotation_completion' if near and not closed else
                     'endgame' if near else 'approach_contact_no_progress' if contact else 'approach_no_contact'))
            require(stage == row['stage'], 'descriptive bucket drift')
            expected_replans = np.arange(0, steps, 6)
            require(np.array_equal(a['replan_steps'], expected_replans), 'H6 cadence mismatch')
            require(row['generations'] == len(expected_replans), 'generation count mismatch')
            if seed in initial_hashes:
                require(initial_hashes[seed] == row['initial_state_sha256'], 'reported initial pairing mismatch')
                for k in ('block_xy', 'target_xy', 'joint_state', 'ee_xy'):
                    require(np.array_equal(a[k][0], initial_arrays[seed][k]), f'actual initial {k} mismatch')
            else:
                initial_hashes[seed] = row['initial_state_sha256']
                initial_arrays[seed] = {k: a[k][0] for k in ('block_xy', 'target_xy', 'joint_state', 'ee_xy')}
            rows[seed] = row; trace_count += 1
            records.append({'model': name, 'reset_seed': seed, 'success': success,
                            'steps': steps, 'bucket': stage, 'min_distance_mm': float(dxy.min()*1000),
                            'final_distance_mm': float(dxy[-1]*1000), 'final_yaw_deg': float(yaw[-1]),
                            'trace_sha256': receipt['arrays_sha256']})
        all_rows[name] = rows
        k = sum(r['success'] for r in rows.values())
        buckets = dict(Counter(r['stage'] for r in rows.values() if not r['success']))
        summary[name] = {'n': 100, 'successes': k, 'wilson_95': wilson(k, 100), 'failure_buckets': buckets}
        require(k == historical['summary'][name]['successes'], 'summary arithmetic drift')
        require(np.allclose(summary[name]['wilson_95'], historical['summary'][name]['wilson_95'], atol=1e-12), 'Wilson recomputation mismatch')
        require(set(rows) == set(initial_hashes), 'reset-set mismatch')
    contrasts = {}
    for seed in (6101, 6102):
        for arm in ('imagenet_frozen', 'imagenet_finetuned', 'teacher', 'hold'):
            reference = arm if arm in ('teacher', 'hold') else f'{arm}_{seed}'
            key = f'fte_{seed}_vs_{reference}'
            v = paired(all_rows[reference], all_rows[f'fte_{seed}']); old = historical['paired'][key]
            require(v['wins'] == old['candidate_only_wins'] and v['losses'] == old['reference_only_wins'], 'discordant-count drift')
            require(np.isclose(v['mcnemar_p'], old['exact_two_sided_mcnemar_p'], atol=1e-14), 'McNemar recomputation mismatch')
            require(np.allclose(v['paired_bootstrap_95_pp'], old['paired_bootstrap_95_percent_interval_pp']), 'bootstrap recomputation mismatch')
            contrasts[key] = v
    primary = [k for k in contrasts if 'imagenet' in k]
    ranked = sorted(primary, key=lambda k: contrasts[k]['mcnemar_p'])
    previous = 0.
    for i, key in enumerate(ranked):
        previous = max(previous, min(1., (len(ranked)-i)*contrasts[key]['mcnemar_p']))
        contrasts[key]['holm_four_bc_p'] = previous
    costs = {}
    for name in NAMES:
        path = RUN/'cost'/name/'RESULT.json'; c = read(path); pin(path)
        require(c['status'] == 'COMPLETE' and c['hardware'] == 'NVIDIA GeForce RTX 5060 Laptop GPU', 'wrong cost hardware/status')
        require(c['torch'] == '2.10.0+cu128' and c['protocol'] == cfg['cost'], 'cost protocol drift')
        require(len(c['warm_raw_ms']) == 100 and np.isfinite(c['warm_raw_ms']).all(), 'cost sample mismatch')
        require(np.isclose(np.median(c['warm_raw_ms']), c['warm_ms_p50']), 'p50 arithmetic drift')
        require(np.isclose(np.percentile(c['warm_raw_ms'], 95), c['warm_ms_p95']), 'p95 arithmetic drift')
        costs[name] = {k: c[k] for k in ('parameters_total', 'warm_ms_p50', 'warm_ms_p95', 'model_load_ms', 'cold_first_call_ms', 'cuda_peak_allocated_bytes')}
    report = {'status': 'PASS', 'source_run': RUN.relative_to(ROOT).as_posix(),
              'contract_digest': historical['contract_digest'], 'committed_episodes': trace_count,
              'executed_actions': action_count, 'models': summary, 'contrasts': contrasts, 'costs': costs,
              'physical_initial_array_pairing': True, 'first_attainment_recomputed': True,
              'all_800_npz_checksums_verified': True,
              'observation_spec':{'raw_rgb_shape':[224,224,3],'teacher_declared_shape':[3,224,224],
                                  'saved_rgb_trajectory_units_checked':image_trace_count,
                                  'teacher_resize':teacher_config['resize_shape'],'teacher_crop':teacher_config['crop_shape'],
                                  'teacher_config_sha256':sha(teacher_config_path)},
              'scope_limits': ['Saved-trace audit, not new simulator replay.',
                  'No re-derivation of yaw from unavailable full object quaternions.',
                  'No complete RGB or predicted-chunk archive in these P1 units.',
                  'Two fixed trained models per student recipe; no training-population inference.',
                  'Original teacher pretraining provenance/cost remains unknown.'],
              'sources_sha256': sources}
    for path, digest in sources.items():
        require(sha(ROOT/path) == digest, 'source changed during audit')
    write(HERE/'EVIDENCE_AUDIT.json', report)
    with (HERE/'audited_episodes.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    write_tables(report)
    print(f'PASS: {trace_count} traces, {action_count} executed actions, eight cost records, paired statistics.')
    return report


def write_tables(report):
    names = {'fte_6101': 'FTE 6101', 'fte_6102': 'FTE 6102',
             'imagenet_frozen_6101': 'Frozen 6101', 'imagenet_frozen_6102': 'Frozen 6102',
             'imagenet_finetuned_6101': 'FT 6101', 'imagenet_finetuned_6102': 'FT 6102',
             'teacher': 'DDPM100', 'hold': 'Hold'}
    lines = []
    for name in NAMES:
        s, c = report['models'][name], report['costs'][name]
        lo, hi = s['wilson_95']
        timings = f"{c['warm_ms_p50']:.0f}/{c['warm_ms_p95']:.0f}" if name == 'teacher' else f"{c['warm_ms_p50']:.2f}/{c['warm_ms_p95']:.2f}"
        lines.append(f"{names[name]} & {s['successes']}/100 & {lo*100:.1f}--{hi*100:.1f} & {c['parameters_total']/1e6:.2f} & {timings} " + r'\\')
    (HERE/'table_results.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    lines = []
    for seed in (6101, 6102):
        for arm, label in [('imagenet_frozen', 'Frozen'), ('imagenet_finetuned', 'Fine-tuned')]:
            v = report['contrasts'][f'fte_{seed}_vs_{arm}_{seed}']; lo, hi = v['paired_bootstrap_95_pp']
            lines.append(f"{seed}, {label} & +{v['difference_pp']:.0f} & {lo:.0f}--{hi:.0f} & {v['wins']}/{v['losses']} & {v['holm_four_bc_p']:.2g} " + r'\\')
    (HERE/'table_paired.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    lines = []
    for name in NAMES[:-1]:
        c = report['costs'][name]
        lines.append(f"{names[name]} & {c['model_load_ms']:,.2f} & {c['cold_first_call_ms']:,.2f} & {c['cuda_peak_allocated_bytes']/2**20:,.1f} " + r'\\')
    (HERE/'table_loading.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    audit()
