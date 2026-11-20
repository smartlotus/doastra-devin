"""P04 provenance census: who actually left the development workspace.

This is a measurement audit, not a success gate. It reads the newly committed per-attempt evidence and
classifies each captured rejection, then reports the arms against the recorded P03 numbers as a parity
check. Termination semantics, tolerances and the 18 mm success rule are unchanged here.
"""
import numpy as np

from .storage import inside, read_json, digest, file_hash, write_json, atomic_write
from .placement_results import _unit_evidence
from .attempt_capture import BOX_HIGH, BOX_LOW

PROVENANCE = 'doastra-cubeplace-action-attempt-v1'
BOX = (BOX_LOW, BOX_HIGH)


def _margin(target_before, action, max_delta, box):
    low, high = box
    target = np.asarray(target_before, dtype=float) + np.asarray(action, dtype=float)[:3] * float(max_delta)
    return float(np.minimum(target - low, high - target).min())


def classify_rejection(attempt, max_delta, box=BOX):
    """Say which command actually carried the control target out of the development workspace."""
    before = attempt['control_target_before_xyz_m']
    pre = _margin(before, attempt['post_clip_pre_feedback_action'], max_delta, box) * 1000.0
    post = _margin(before, attempt['env_step_candidate_action'], max_delta, box) * 1000.0
    return {'margin_pre_feedback_mm': round(pre, 4), 'margin_post_feedback_mm': round(post, 4),
            'assistant_produced': bool(pre >= 0 and post < 0), 'student_produced': bool(pre < 0)}


def analyze(plan):
    recipes = plan['initial_states']
    seeds = [r['seed'] for r in recipes]
    models = {f"{m['arm']}_{m['seed']}": m for m in plan['models']}
    spec = plan['task_spec']
    states, attempts, episodes = {}, [], []
    for u in plan['units']:
        run = inside(u['run'])
        ident = read_json(run / 'manifest.json')['identity']
        if ident.get('attempt_provenance') != PROVENANCE:
            raise ValueError('unit was executed without attempt capture; it cannot answer the registered question')
        if ident.get('placement_feedback') != u['feedback']:
            raise ValueError('unit feedback contract changed')
        rows = _unit_evidence(plan, u, models, seeds, recipes, states)
        for r in rows:
            trace = np.load(run / 'episodes' / f"{r['index']:03d}" / 'trace.npz', allow_pickle=False)
            if 'raw_policy_action' not in trace.files:
                raise ValueError('trace is missing the raw policy action array')
            if trace['raw_policy_action'].shape != trace['action'].shape:
                raise ValueError('raw and accepted actions are not index-aligned')
            row = {'unit': u['id'], 'seed': r['seed'], 'termination': r['termination'], 'success': bool(r['success']),
                   'accepted_steps': int(r['steps']), 'clipped_attempt_count': int(r['clipped_actions']),
                   'feedback_overrides': int(r.get('feedback_overrides', 0)),
                   'terminal_attempt_present': r.get('terminal_attempt') is not None,
                   'recorded_error': r.get('error')}
            attempt = r.get('terminal_attempt')
            if attempt is not None:
                raw = np.asarray(attempt['raw_model_action'], dtype=float)
                item = {'unit': u['id'], 'seed': r['seed'], 'step_index': attempt['attempt_step_index'],
                        'rejection_reason': attempt['rejection_reason'], 'raw_exceeds_unit_box': bool(attempt['raw_action_clipped']),
                        'raw_model_action': raw.tolist(), 'post_clip_pre_feedback_action': attempt['post_clip_pre_feedback_action'],
                        'env_step_candidate_action': attempt['env_step_candidate_action'],
                        'control_target_before_xyz_m': attempt['control_target_before_xyz_m']}
                item.update(classify_rejection(attempt, spec['max_delta']))
                attempts.append(item)
                row.update({k: item[k] for k in ('step_index', 'margin_pre_feedback_mm', 'margin_post_feedback_mm',
                                                 'assistant_produced', 'student_produced', 'raw_exceeds_unit_box')})
            episodes.append(row)
    by_unit = {}
    for e in episodes:
        bucket = by_unit.setdefault(e['unit'], {'episodes': 0, 'successes': 0, 'rejections_captured': 0,
                                                'assistant_produced': 0, 'student_produced': 0,
                                                'overridden_actions': 0, 'max_clipped_attempt_count': 0})
        bucket['episodes'] += 1
        bucket['successes'] += int(e['success'])
        bucket['rejections_captured'] += int(e['terminal_attempt_present'])
        bucket['assistant_produced'] += int(e.get('assistant_produced', False))
        bucket['student_produced'] += int(e.get('student_produced', False))
        bucket['overridden_actions'] += e['feedback_overrides']
        bucket['max_clipped_attempt_count'] = max(bucket['max_clipped_attempt_count'], e['clipped_attempt_count'])
    assistant = sum(a['assistant_produced'] for a in attempts)
    student = sum(a['student_produced'] for a in attempts)
    if not attempts:
        verdict = 'NO_REJECTION'
    elif assistant and student:
        verdict = 'BOTH_PRESENT'
    elif assistant:
        verdict = 'ASSISTANT_PRODUCED'
    else:
        verdict = 'STUDENT_PRODUCED'
    complete = all(e['accepted_steps'] >= 0 for e in episodes) and all(b['episodes'] == len(seeds) for b in by_unit.values())
    parity = []
    for u in plan['units']:
        reference = u['parity_reference']
        observed = by_unit[u['id']]['successes']
        parity.append({'unit': u['id'], 'compared_against': reference['p03_unit'], 'p03_successes': reference['p03_successes'],
                       'p04_successes': observed, 'equal': observed == reference['p03_successes'],
                       'p03_overridden_actions': reference['p03_overridden_actions'],
                       'p04_overridden_actions': by_unit[u['id']]['overridden_actions']})
    return {'protocol': plan['protocol'], 'complete': complete, 'verdict': verdict,
            'rejections_captured': len(attempts), 'assistant_produced_rejections': assistant,
            'student_produced_rejections': student, 'by_unit': by_unit, 'parity_with_p03': parity,
            'episodes': episodes, 'attempts': attempts, 'automatic_additional_budget': False,
            'new_episodes_after_this_analysis': 0,
            'claim_scope': 'Instrumented attribution of the rejected command inside one new development identity; '
                           'not a success gate, not learned-policy improvement, not independent confirmation'}


def write_results(output, plan, result):
    import csv, io, uuid
    output = inside(output)
    if output.exists():
        receipt = read_json(output / 'RESULTS_MANIFEST.json')
        if receipt['plan_sha256'] != digest(plan) or read_json(output / 'RESULTS.json') != result:
            raise ValueError('Committed P04 result changed')
        for name, sha in receipt['files'].items():
            if file_hash(output / name) != sha:
                raise ValueError('Committed P04 artifact changed')
        return receipt
    staging = output.parent / ('.pending-results-' + uuid.uuid4().hex[:8])
    staging.mkdir(parents=True)
    write_json(staging / 'RESULTS.json', result)
    write_json(staging / 'ATTEMPTS.json', {'protocol': plan['protocol'], 'attempts': result['attempts']})
    for name, rows, fields in (('EPISODES.csv', result['episodes'],
                                ['unit', 'seed', 'termination', 'success', 'accepted_steps', 'clipped_attempt_count',
                                 'feedback_overrides', 'terminal_attempt_present', 'recorded_error', 'step_index',
                                 'margin_pre_feedback_mm', 'margin_post_feedback_mm', 'assistant_produced', 'student_produced']),
                               ('ATTEMPTS.csv', result['attempts'],
                                ['unit', 'seed', 'step_index', 'rejection_reason', 'raw_exceeds_unit_box',
                                 'margin_pre_feedback_mm', 'margin_post_feedback_mm', 'assistant_produced', 'student_produced'])):
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
        atomic_write(staging / name, stream.getvalue().encode())
    lines = ['# P04 rejected-command provenance census', '',
             'Registered verdict: **' + result['verdict'] + '**; captured rejections: '
             + str(result['rejections_captured']) + ' (assistant-produced ' + str(result['assistant_produced_rejections'])
             + ', student-produced ' + str(result['student_produced_rejections']) + ').', '',
             '| unit | episodes | successes | rejections captured | assistant-produced | student-produced | max clipped attempts |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for unit, bucket in sorted(result['by_unit'].items()):
        lines.append('| %s | %d | %d | %d | %d | %d | %d |' % (unit, bucket['episodes'], bucket['successes'],
            bucket['rejections_captured'], bucket['assistant_produced'], bucket['student_produced'], bucket['max_clipped_attempt_count']))
    lines += ['', '## Parity against the recorded P03 arms', '']
    for row in result['parity_with_p03']:
        lines.append(f"- {row['unit']}: P03 {row['p03_successes']}/10 vs P04 {row['p04_successes']}/10 -> "
                     + ('identical' if row['equal'] else 'NOT identical; report as non-replication, never as improvement or regression'))
    lines += ['', '## Limits', '',
              'Success, termination and tolerance semantics are unchanged; policy_failure stays policy_failure.',
              'The ten states are the same development states reused from P02/P03, so nothing here is a fresh-state or confirmation claim.',
              'NO_REJECTION means the mechanism did not reproduce inside this identity and forbids any causal attribution.',
              'Assisted arms are student-plus-analytical helpers, not students that learned a new behaviour.',
              'No further budget is authorised or consumed by this analysis.']
    atomic_write(staging / 'REPORT.md', ('\n'.join(lines) + '\n').encode())
    receipt = {'protocol': plan['protocol'], 'plan_sha256': digest(plan), 'files': {p.name: file_hash(p) for p in sorted(staging.iterdir())}}
    write_json(staging / 'RESULTS_MANIFEST.json', receipt)
    staging.rename(output)
    return receipt
