"""G03 measurement report: teacher screening, portfolio table and selection.

Reads the run directory's committed receipts (never recomputes episodes),
the re-verified catalog and the prefix report, and produces the three G03
deliverables the plan names: PORTFOLIO_RESULTS.json, LATENCY_QUALITY_SIZE.md
and TEACHER_SELECTION.json.

Selection follows the plan's decision order, with the honest constraint that
no final product SLA (success rate, latency, size) has ever been registered by
the user: only the pre-registered research teacher screen (home >= 60%,
shifted macro >= 40%, every condition >= 20%) is evaluated, and the output is
labelled exploratory selection, never product qualification.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from research.deployment_efficiency import analysis, execution, fixed_policy_eval  # noqa: E402


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
                          encoding='utf-8')


def valid_only_rates(quality_bodies):
    """Per-model per-condition success rates over valid episodes only;
    invalid (initial-success) episodes are excluded and counted."""
    cells = {}
    invalid = {}
    for body in quality_bodies:
        model = body['model_id']
        if not body.get('valid', True):
            invalid[model] = invalid.get(model, 0) + 1
            continue
        cell = cells.setdefault((model, body['condition']), {'n': 0, 'successes': 0})
        cell['n'] += 1
        cell['successes'] += int(bool(body['success']))
    per_model = {}
    for model in sorted({m for m, _c in cells} | set(invalid)):
        conditions = {}
        for (m, condition), cell in cells.items():
            if m != model:
                continue
            conditions[condition] = {
                'n': cell['n'], 'successes': cell['successes'],
                'rate': round(cell['successes'] / cell['n'], 4) if cell['n'] else None}
        measured = [c['rate'] for c in conditions.values() if c['rate'] is not None]
        home = conditions.get('home', {}).get('rate')
        shifted = [c['rate'] for c_id, c in conditions.items() if c_id != 'home'
                   and c['rate'] is not None]
        per_model[model] = {
            'conditions': conditions,
            'home_rate': home,
            'shifted_macro_rate': round(sum(shifted) / len(shifted), 4) if shifted else None,
            'min_condition_rate': min(measured) if measured else None,
            'episodes_committed': sum(c['n'] for c in conditions.values()),
            'invalid_initial_success': invalid.get(model, 0),
            'coverage_complete': None,
        }
    return per_model


def teacher_screen(per_model, screens):
    """Apply the pre-registered research screen to each model. A model with no
    measured conditions cannot be screened (unmeasured, not failed)."""
    verdicts = {}
    for model, stats in per_model.items():
        if not stats['conditions']:
            verdicts[model] = {'verdict': 'UNMEASURED', 'home': None, 'shifted': None,
                               'min_condition': None}
            continue
        home = stats['home_rate']
        shifted = stats['shifted_macro_rate']
        minimum = stats['min_condition_rate']
        verdicts[model] = {
            'verdict': ('PASS' if home is not None and home >= screens['home_min']
                        and shifted is not None and shifted >= screens['shifted_macro_min']
                        and minimum is not None and minimum >= screens['min_condition_min']
                        else 'FAIL'),
            'home': home, 'shifted_macro': shifted, 'min_condition': minimum,
            'thresholds': screens,
            'coverage_complete': stats['coverage_complete'],
        }
    return verdicts


def select_teacher(verdicts, act_model='hist_act_a0', diff_model='hist_diffusion'):
    """Plan G03 decision order over screen verdicts. Diffusion-unmeasured is
    reported explicitly instead of being folded into a failure."""
    act = verdicts[act_model]['verdict']
    diff = verdicts[diff_model]['verdict']
    if act == 'PASS' and diff == 'PASS':
        decision = 'BOTH_QUALIFIED_PARETO_REPORTED'
        rationale = ('both candidates pass the pre-registered research screen; no '
                     'product SLA is registered, so selection is exploratory and '
                     'must be decided by pre-declared resource requirements')
    elif act == 'PASS' and diff == 'UNMEASURED':
        decision = 'ACT_QUALIFIED_TEACHER_CANDIDATE_DIFFUSION_UNMEASURED'
        rationale = ('ACT passes the research screen; diffusion quality could not '
                     'be measured inside the licensed budget, so no comparison '
                     'verdict is possible yet')
    elif act == 'PASS':
        decision = 'ACT_QUALIFIED_TEACHER_CANDIDATE'
        rationale = 'ACT passes the research screen and diffusion does not'
    elif diff == 'PASS':
        decision = 'DIFFUSION_QUALIFIED_TEACHER_CANDIDATE'
        rationale = 'diffusion passes the research screen and ACT does not'
    else:
        decision = 'NO_QUALIFIED_TEACHER_AT_CURRENT_SCOPE'
        rationale = ('neither candidate passes the pre-registered research screen; '
                     'only a separately proposed, evidence-backed PushT learning '
                     'repair is allowed next - no compression of an incapable model')
    return {'decision': decision, 'rationale': rationale,
            'exploratory': True,
            'product_sla_registered': False,
            'verdicts': {k: v['verdict'] for k, v in verdicts.items()}}


def paired_home_statistics(quality_bodies):
    """Paired win/loss on shared (condition, reset) pairs where both models
    committed; reported for every condition with overlap."""
    by_pair = {}
    for body in quality_bodies:
        key = (body['condition'], body['reset_seed'])
        by_pair.setdefault(key, {})[body['model_id']] = bool(body['success'])
    pairs, act_wins, diff_wins, ties = 0, 0, 0, 0
    for (_condition, _seed), outcomes in sorted(by_pair.items(), key=lambda kv: kv[0]):
        if len(outcomes) < 2:
            continue
        pairs += 1
        act = outcomes.get('hist_act_a0')
        diff = outcomes.get('hist_diffusion')
        if act and not diff:
            act_wins += 1
        elif diff and not act:
            diff_wins += 1
        else:
            ties += 1
    return {'pairs_with_both_models': pairs, 'act_wins': act_wins,
            'diffusion_wins': diff_wins, 'ties': ties}


def build_report(run_root, protocol_path):
    from research.deployment_efficiency import protocol as protocol_mod
    doc = protocol_mod.load_protocol(protocol_path)
    catalog = load_json(Path(protocol_path).parent / 'MODEL_CATALOG.json')
    prefix = load_json(Path(run_root) / 'PREFIX_REPORT.json')
    resets = load_json(Path(run_root) / 'RESETS_MATERIALIZED.json')
    units = fixed_policy_eval.build_quality_plan(doc, catalog)
    report = analysis.build_analysis(run_root, doc,
                                     expected_unit_ids=[u['unit_id'] for u in units])
    quality_bodies = []
    valid, _corrupt = analysis.collect_receipts(run_root)
    for name, body in valid.items():
        if body.get('kind') == 'quality':
            quality_bodies.append(body)
    per_model = valid_only_rates(quality_bodies)
    for model, stats in per_model.items():
        expected = sum(1 for u in units if u['model_id'] == model)
        stats['coverage_complete'] = stats['episodes_committed'] == expected
    screens = doc['screens']['teacher_screen']
    verdicts = teacher_screen(per_model, screens)
    selection = select_teacher(verdicts)
    paired = paired_home_statistics(quality_bodies)
    latency_receipts = {body['model_id']: body.get('summary') or {}
                        for body in valid.values() if body.get('kind') == 'latency'}
    latency = {}
    for model_id, entry in report['latency'].items():
        latency[model_id] = entry
    budget = load_json(Path(run_root) / 'budget_ledger.json')
    auth = load_json(Path(run_root) / 'authorization.json')
    projection_path = Path(run_root) / 'PROJECTION.json'
    projection = load_json(projection_path) if projection_path.is_file() else None
    portfolio = {
        'schema': 'g03-portfolio-results-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': doc['protocol_id'],
        'protocol_digest': protocol_mod.protocol_digest(doc),
        'run_root': str(run_root),
        'run_status': report['run_status'],
        'budget': {'cap_hours': auth.get('cap_hours'),
                   'cap_source': 'run authorization.json incl. AMENDMENT_001 (+10h '
                                 'user grant); the protocol document records the '
                                 'original 3h proposal only',
                   'spent_seconds': budget['spent_seconds'],
                   'spent_hours': round(budget['spent_seconds'] / 3600, 3)},
        'resets_materialized': resets,
        'candidates': [],
        'paired_win_loss': paired,
        'projection': projection,
        'teacher_screen_verdicts': verdicts,
        'teacher_selection': selection,
        'analysis_digest_note': 'rates recomputed from committed receipts; '
                                'success predicate quantities (final_dxy, '
                                'final_yaw_error_deg) are inside each receipt',
    }
    for model in doc['models']:
        entry = next(e for e in catalog['entries'] if e['model_id'] == model['model_id'])
        prefix_stats = prefix['models'][model['model_id']]
        summary = latency_receipts.get(model['model_id'], {})
        portfolio['candidates'].append({
            'model_id': model['model_id'],
            'policy_type': model['policy_type'],
            'quality': per_model.get(model['model_id']),
            'latency_batch1': {
                'chunk_decision_ms': summary.get('chunk_decision_ms'),
                'queue_pop_ms': summary.get('queue_pop_ms'),
                'cuda_event_chunk_ms': summary.get('cuda_event_chunk_ms'),
                'nfe_observed': summary.get('nfe_per_measurement_observed'),
                'over_100ms_fraction': summary.get('over_100ms_fraction'),
                'rounds': summary.get('rounds')},
            'size': {'parameter_count': entry['parameter_count'],
                     'inference_weights_bytes': entry['inference_weights_bytes'],
                     'peak_allocated_bytes_inference':
                         prefix_stats['peak_allocated_bytes']},
            'prefix': {'nfe_per_chunk_measured': prefix_stats['nfe_per_chunk_measured'],
                       'cold_load_s': prefix_stats['cold_load_s']},
        })
    return portfolio, report


def write_markdown(portfolio, path):
    lines = ['# LATENCY_QUALITY_SIZE（G03 实测，P-EVAL-V2）', '',
             f"生成：{portfolio['generated_utc']}；run：`{portfolio['run_root']}`；"
             f"预算 {portfolio['budget']['spent_hours']}h / {portfolio['budget']['cap_hours']}h。",
             '', '## 筛查与选型', '',
             f"- 教师筛查判定：`{portfolio['teacher_selection']['verdicts']}`",
             f"- 选型：**`{portfolio['teacher_selection']['decision']}`**（探索性选型；"
             "未注册任何产品 SLA）", '']
    lines += ['## 候选对照表', '',
              '| 指标 | hist_act_a0 (ACT) | hist_diffusion (Diffusion) |', '|---|---|---|']
    by_id = {c['model_id']: c for c in portfolio['candidates']}
    act, diff = by_id['hist_act_a0'], by_id['hist_diffusion']

    def fmt(v):
        if v is None:
            return '未测'
        if isinstance(v, dict):
            return f"p50 {v.get('p50')} / p95 {v.get('p95')} / max {v.get('max')}"
        return v
    act_lat = act['latency_batch1']
    diff_lat = diff['latency_batch1']
    rows = [
        ('参数量', act['size']['parameter_count'], diff['size']['parameter_count']),
        ('部署权重字节', act['size']['inference_weights_bytes'],
         diff['size']['inference_weights_bytes']),
        ('推理峰值显存 B', act['size']['peak_allocated_bytes_inference'],
         diff['size']['peak_allocated_bytes_inference']),
        ('实测 NFE/chunk', str(act['prefix']['nfe_per_chunk_measured'][0]),
         str(diff['prefix']['nfe_per_chunk_measured'][0])),
        ('cold load s', act['prefix']['cold_load_s'], diff['prefix']['cold_load_s']),
        ('chunk_decision_ms (host)', fmt(act_lat.get('chunk_decision_ms')),
         fmt(diff_lat.get('chunk_decision_ms'))),
        ('cuda_event_chunk_ms (device)', fmt(act_lat.get('cuda_event_chunk_ms')),
         fmt(diff_lat.get('cuda_event_chunk_ms'))),
        ('queue_pop_ms', fmt(act_lat.get('queue_pop_ms')),
         fmt(diff_lat.get('queue_pop_ms'))),
    ]
    for name, a, b in rows:
        lines.append(f'| {name} | {fmt(a)} | {fmt(b)} |')
    lines += ['', '## 质量读数（有效 episodes）', '']
    for model_id, candidate in (('ACT', act), ('Diffusion', diff)):
        quality = candidate['quality']
        if not quality or not quality['conditions']:
            lines.append(f'- {model_id}: 未测量（预算投影停止）')
            continue
        lines.append(f"- {model_id}: home {quality['home_rate']}；shifted macro "
                     f"{quality['shifted_macro_rate']}；最差条件 "
                     f"{quality['min_condition_rate']}；episodes "
                     f"{quality['episodes_committed']}/125"
                     f"（无效 initial-success {quality['invalid_initial_success']}）；"
                     f"覆盖完整={quality['coverage_complete']}")
        for c_id, cell in sorted(quality['conditions'].items()):
            lines.append(f'  - {c_id}: {cell["successes"]}/{cell["n"]} = {cell["rate"]}')
    lines += ['', '## 必须一起读的口径差异',
              '- 观察历史：ACT 1 帧 vs Diffusion 2 帧；归一化 MEAN_STD vs MIN_MAX（各自绑定，不混用）。',
              '- 每次生成本质不同：ACT 1 次前向/chunk；Diffusion 实测 100 NFE/chunk（G03 前缀实测）。',
              '- 闭环成功不等于 10Hz 实时可用；两者分开报告。',
              '- 首轮是"现成系统选型"，不是架构家族排名。', '']
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--protocol', default=str(Path(
        ROOT) / 'reports/deployment_direction_20261002/rev_002/P_EVAL_V2.json'))
    parser.add_argument('--out-dir', default=str(Path(
        ROOT) / 'reports/deployment_direction_20261002/rev_003'))
    args = parser.parse_args(argv)
    portfolio, analysis_doc = build_report(args.run, args.protocol)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'PORTFOLIO_RESULTS.json', portfolio)
    write_json(Path(args.run) / 'ANALYSIS.json',
               {'note': 'derived from receipts; see g03_report.build_report',
                'analysis': analysis_doc})
    write_markdown(portfolio, out / 'LATENCY_QUALITY_SIZE.md')
    write_json(out / 'TEACHER_SELECTION.json', {
        'schema': 'g03-teacher-selection-v1',
        'generated_utc': portfolio['generated_utc'],
        **portfolio['teacher_selection'],
        'teacher_screen_verdicts': portfolio['teacher_screen_verdicts'],
        'next_branch_hint': {
            'ACT_QUALIFIED_TEACHER_CANDIDATE_DIFFUSION_UNMEASURED':
                'options: (a) authorize additional budget to finish diffusion '
                'quality (projected in PROJECTION.json), or (b) proceed on ACT as '
                'the working teacher candidate with the diffusion branch closed '
                'as unmeasured-at-this-budget',
            'NO_QUALIFIED_TEACHER_AT_CURRENT_SCOPE':
                'only a separately proposed PushT learning repair; no compression',
        }.get(portfolio['teacher_selection']['decision'], 'per plan G04/G05 gating')})
    print(json.dumps({'decision': portfolio['teacher_selection']['decision'],
                      'verdicts': portfolio['teacher_screen_verdicts'],
                      'out_dir': str(out)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
