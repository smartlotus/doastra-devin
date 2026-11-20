"""Audit N26 committed evidence, including incomplete budget-limited matrices."""
from pathlib import Path
import hashlib
import numpy as np
from research.skill_recovery import common
from research.banked_rotation import config
from research.rotation_reference.runner import arrays_digest, seed_for
from research.perception_lifecycle.probe import camera_stats
from research import lane_provenance
from research.g2_diagnostic.control import dispatch_alive

OUT = common.ROOT / 'reports/banked_rotation_20261012'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def physical(arrays, prefix):
    values = {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix)}
    require(bool(values), 'physical arrays absent')
    return arrays_digest(values)


def audit(output=None):
    cfg = config.load()
    config.validate(cfg)
    run = config.RUN
    state = common.read_json(run / 'PIPELINE_STATE.json')
    require(not common.owner_alive(run) and not common.owner_alive(run / 'evaluation') and not dispatch_alive(run), 'worker still active')
    require(state['contract_digest'] == cfg['digest'], 'pipeline contract mismatch')
    bank_result = common.read_json(run / 'bank/RESULT.json')
    require(common.sha256_file(run / 'bank/RESULT.json') == state['stages']['bank']['sha256'], 'bank result identity')
    require(bank_result['policy_queries'] == 0 and bank_result['teacher_action_queries'] == 0, 'bank policy query contamination')
    cells = {c['id']: c for c in cfg['cells']}
    require(len(bank_result['units']) == 4, 'bank incomplete')
    banks = {}
    for cell_id, cell in cells.items():
        row, data = common.episode_unit(run / 'bank', 'bank', cell_id)
        require(row in bank_result['units'] and row['cut_step'] == cell['cut_step'], 'bank receipt mismatch')
        require(physical(data, 'physical__') == row['physical_sha256'], 'bank full physics checksum')
        inputs = {k: data[k] for k in ('cam_top', 'cam_side', 'joint_state')}
        require(arrays_digest(inputs) == row['input_sha256'], 'bank input checksum')
        for i in range(2):
            for camera in ('cam_top', 'cam_side'):
                stats = camera_stats(data[camera][i], cfg['camera_health'])
                require(stats['healthy'] and stats['sha256'] == row['camera_sha256'][i][camera], 'bank pixel identity/health')
        banks[cell_id] = row, data
    endpoint_shas = {}
    for model, entry in cfg['endpoints'].items():
        pointer = common.read_json(Path(entry['run']) / 'CHECKPOINT.json')['current']
        require(pointer['sha256'] == entry['endpoint_sha256'], 'student endpoint pointer drift')
        endpoint_shas[model] = pointer['sha256']
    queries = {}
    attempts = {}
    for path in sorted((run / 'evaluation/attempts').glob('*.json')):
        value = common.read_json(path)
        require(path.stem == f"attempt_{value['attempt']:04d}", 'attempt filename identity')
        require(value['attempt'] not in attempts, 'duplicate attempted call')
        attempts[value['attempt']] = value
    ledger = common.read_json(run / 'evaluation/teacher_query_ledger.json')
    require(ledger['cap_calls'] == cfg['max_teacher_calls'] and ledger['attempted_calls'] <= ledger['cap_calls'], 'teacher cap/attempt count')
    require(sorted(attempts) == list(range(1, ledger['attempted_calls'] + 1)), 'missing attempted-call receipt')
    for path in sorted((run / 'evaluation/units/teacher_queries').glob('*.json')):
        receipt = common.read_json(path)
        row, a = common.episode_unit(run / 'evaluation', 'teacher_queries', receipt['key'])
        cell = cells[row['cell_id']]
        require(receipt['key'] == f"{cell['id']}|teacher|{row['step']}", 'teacher query key')
        require(row['teacher_seed'] == seed_for(cfg, cell, row['step']), 'teacher sampling seed')
        require(row['scheduler'] == 'DDPMScheduler' and row['nfe'] == 100, 'teacher scheduler/NFE')
        require(a['teacher_raw_chunk'].shape == (16, 2) and np.isfinite(a['teacher_raw_chunk']).all(), 'raw teacher chunk')
        require(np.array_equal(a['label'], a['teacher_raw_chunk'][1:7]), 'teacher raw action slice')
        require(physical(a, 'physical__') == row['physical_sha256'], 'teacher query physical checksum')
        inputs = {k: a[k] for k in ('cam_top', 'cam_side', 'joint_state')}
        require(arrays_digest(inputs) == row['input_sha256'], 'archived query input checksum')
        for camera in ('cam_top', 'cam_side'):
            require(all(camera_stats(frame, cfg['camera_health'])['healthy'] for frame in a[camera]), 'archived teacher input health')
        attempt = attempts[row['attempt']]
        require(all(attempt[k] == row[k] for k in attempt), 'attempt/output receipt identity')
        if row['step'] == cell['cut_step']:
            require(row['input_sha256'] == banks[cell['id']][0]['input_sha256'], 'teacher first input differs from bank')
            require(row['input_source'] == 'registered_cut_bank', 'first input source')
        else:
            require(row['input_source'] == 'genuine_live_window', 'new query input source')
        queries[receipt['key']] = row, a, receipt['arrays_sha256']
    rows = []
    evidence = []
    used_queries = set()
    for cell_id, cell in cells.items():
        source = common.episode_unit(cell['source_run'], cell['source_stage'], cell['source_key'])[1]
        prefix = source['action_xy'][:cell['cut_step']]
        require(hashlib.sha256(np.ascontiguousarray(prefix).tobytes()).hexdigest() == cell['source_prefix_action_sha256'], 'source prefix SHA')
        for arm in cfg['arms']:
            saved = common.episode_unit(run / 'evaluation', 'evaluation', cell_id + '|' + arm)
            if saved is None:
                continue
            row, a = saved
            cut = cell['cut_step']
            bank_row = banks[cell_id][0]
            require(row['valid'] and row['camera_health_all_valid'], 'invalid episode')
            require(row['cell_id'] == cell_id and row['arm'] == arm and row['cut_step'] == cut, 'episode cell identity')
            require(row['student_endpoint_sha256'] == endpoint_shas[cell['model']], 'episode student endpoint')
            require(row['initial_state_sha256'] == cell['initial_state_sha256'], 'source initial pairing')
            require(physical(source, 'initial_physical__') == cell['initial_state_sha256'], 'source archived initial physical arrays')
            require(row['cut_physical_sha256'] == bank_row['physical_sha256'] == physical(a, 'cut_physical__'), 'complete cut physical pairing')
            require(row['first_policy_input_sha256'] == bank_row['input_sha256'], 'policy first input pairing')
            require(np.array_equal(a['action_xy'][:cut], prefix), 'executed source prefix')
            for field in ('dxy', 'yaw_error_deg', 'block_xy', 'target_xy', 'ee_xy', 'joint_state'):
                require(np.allclose(a[field][:cut+1], source[field][:cut+1], atol=cfg['prefix_tolerance'], rtol=0), 'prefix dynamics: ' + field)
            proof = lane_provenance.reconcile(a)
            require(proof['matches'] and np.array_equal(a['captured_replan_steps'], np.arange(0, len(a['action_xy']), 6)), 'H6 raw action/cadence')
            require(row['steps'] == len(a['action_xy']) and row['steps'] <= cut + cfg['continuation_steps'], 'episode step budget')
            success_steps = np.flatnonzero((a['dxy'] <= .015) & (a['yaw_error_deg'] <= 5))
            require(bool(len(success_steps)) == row['success'] and (not len(success_steps) or int(success_steps[0]) == row['steps']), 'physical success/termination')
            receipts = row['camera_receipts']
            require(len(receipts) == len(a['captured_replan_steps']), 'camera receipt count')
            require(all(v['healthy'] and v['std'] >= cfg['camera_health']['min_std_uint8'] and v['zero_fraction'] <= cfg['camera_health']['max_zero_fraction'] for frames in receipts for frame in frames for v in frame.values()), 'served camera health')
            drift = 0
            if arm == 'teacher':
                expected_steps = list(range(cut, row['steps'], 6))
                require([q['step'] for q in row['queries']] == expected_steps, 'executed teacher query coverage')
                for q in row['queries']:
                    archived, data, sha = queries[q['key']]
                    require(all(q[k] == archived[k] for k in archived) and q['sha256'] == sha, 'episode query link')
                    count = min(6, row['steps'] - q['step'])
                    require(q['valid_lanes'] == count and np.array_equal(a['action_xy'][q['step']:q['step']+count], data['label'][:count].astype(a['action_xy'].dtype)), 'teacher executed legal lanes')
                    used_queries.add(q['key'])
                    drift += not q['live_render_input_matches_archive']
            else:
                require(not row['queries'], 'student arm contains teacher action query')
            rows.append(row)
            evidence.append({'cell_id': cell_id, 'arm': arm, 'success': row['success'], 'steps': row['steps'],
                'final_distance_mm': float(a['dxy'][-1]*1000), 'final_yaw_deg': float(a['yaw_error_deg'][-1]),
                'action_max_abs_error': proof['max_abs_error'], 'archive_live_input_mismatches': drift})
    complete = len(rows) == cfg['episodes']
    reading = config.decide(cfg, rows) if complete else {'reading': 'INCOMPLETE_NOT_EVALUABLE', 'rule': 'Missing continuations are not policy failures; no complete registered decision.'}
    budgets = {name: common.read_json(run / name / 'budget_ledger.json') for name in ('bank', 'evaluation')}
    for name, budget in budgets.items():
        require(budget['cap_seconds'] == cfg['caps_hours'][name]*3600, 'time cap changed')
    if complete:
        result = common.read_json(run / 'RESULT.json')
        require(state['status'] == 'COMPLETE' and common.sha256_file(run / 'RESULT.json') == state['result_sha256'], 'complete pipeline endpoint')
        archived_rows = {(r['cell_id'], r['arm']): r for r in result['rows']}
        verified_rows = {(r['cell_id'], r['arm']): r for r in rows}
        require(result['reading'] == reading and result['episodes'] == 8 and len(result['rows']) == 8 and archived_rows == verified_rows, 'complete aggregate')
    reconciliation = common.read_json(OUT / 'INTERRUPTION_RECONCILIATION.json')
    require(common.sha256_file(reconciliation['preserved_original']) == reconciliation['old_ledger_sha256'], 'original budget preservation')
    entry = next(e for e in budgets['evaluation']['entries'] if e['id'] == 'n26-interruption-001')
    require(entry['proof_sha256'] == common.sha256_file(OUT / 'INTERRUPTION_RECONCILIATION.json') and entry['seconds'] == reconciliation['tail_debit_seconds'], 'tail charge provenance')
    time_policy = {'policy':'original_hard_time_cap','completion_within_original_nominal_cap':budgets['evaluation']['spent_seconds']<=1200}
    if budgets['evaluation'].get('hard_time_cap') is False:
        from research.banked_rotation_extension import policy
        grant=policy.load_grant()
        grant_sha=common.sha256_file(policy.GRANT)
        require(budgets['evaluation']['time_policy_addendum_sha256']==grant_sha,'advisory timer grant identity')
        if complete:
            require(result['time_policy_addendum_sha256']==grant_sha and result['elapsed_time_is_advisory'] and result['scientific_work_units_unchanged'],'result time-policy disclosure')
        time_policy.update(policy='user_authorized_advisory_elapsed_time',authorization=grant,authorization_sha256=grant_sha,
            historical_time_stop_retained=True,scientific_work_bounds_unchanged=True)
    report = {'status': 'PASS_COMMITTED_EVIDENCE', 'matrix_complete': complete, 'pipeline_status': state['status'],
        'run': str(run), 'contract_digest': cfg['digest'], 'episodes_verified': len(rows), 'episodes_planned': cfg['episodes'],
        'queries_verified': len(queries), 'teacher_query_ledger': ledger,
        'attempts_without_committed_output': sorted(set(attempts) - {q[0]['attempt'] for q in queries.values()}),
        'queries_without_committed_episode': sorted(set(queries) - used_queries),
        'bank_result_sha256': state['stages']['bank']['sha256'], 'bank_units': [banks[k][0] for k in cells],
        'bank_before_outcomes': (run / 'bank/RESULT.json').stat().st_mtime <= min(p.stat().st_mtime for p in (run / 'evaluation/attempts').glob('*.json')),
        'budgets': budgets, 'time_policy':time_policy, 'interruption_accounting': reconciliation, 'reading': reading, 'episodes': evidence,
        'scope': cfg['scope'], 'training_updates': 0, 'new_reset_states': 0,
        'limits': ['N26 does not archive full reset physical arrays: reset identity relies on frozen ResetGuard, source initial arrays and recorded prefix correspondence; full N26 cut arrays are independently checked.',
            'Live camera bytes after archive replay need not equal archived input; mismatches are disclosed.',
            'Unmeasured interruption tail is conservatively charged, not an exact active-time measurement.']}
    require(report['bank_before_outcomes'], 'bank chronology')
    target=Path(output) if output is not None else OUT
    require(target.resolve().is_relative_to(OUT.resolve()),'audit output outside N26 evidence folder')
    common.write_json(target / 'N26_RAW_AUDIT.json', report)
    print({'status': report['status'], 'complete': complete, 'episodes': len(rows), 'queries': len(queries), 'reading': reading})
    return report


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default=None)
    audit(parser.parse_args().output)
