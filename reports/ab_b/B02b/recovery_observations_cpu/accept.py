"""Independent compact compute/archive checks; pixel qualification remains separate."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(spec, result, accepted):
    require(result['contract_id'] == accepted['contract_id'] == spec['contract_id']
            and result['shard'] == 1 and result['status'] == 'COMPLETE'
            and result['failure'] is result['pending'] is None, 'recovery compute incomplete')
    require(accepted['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
            and accepted['compute']['ref'] == spec['cloud_ref'] and accepted['compute']['version'] == 1
            and accepted['compute']['provider_status'] == 'COMPLETE'
            and all(accepted['uploaded'][key] == result['archive'][key] for key in ('bytes', 'sha256')),
            'exact private compute and durable full-byte archive required')
    worker = result['worker']
    require(worker['status'] == 'COMPLETE' and worker['failure'] is worker['pending'] is None
            and worker['contract_id'] == spec['contract_id']
            and worker['original_source'] == spec['recovery_source']
            and result['source_compute'] == spec['recovery_source']['compute'], 'worker/source identity differs')
    for counts in (result['counts'], result['returned_counts'], result['attempted_counts'],
                   worker['counts'], worker['returned_counts'], worker['attempted_counts']):
        require(counts == spec['limits'], 'verified, returned or charged recovery dose differs')
    rows = worker['roots']
    require(len(rows) == 4 and [row['root_id'] for row in rows] == [row['root_id'] for row in spec['roots']]
            and worker['full_windows'] == 354 and worker['original_queries'] == 358
            and worker['partial_terminal_queries'] == 4, 'complete four-root denominator differs')
    inventory = {row['path']: row for row in result['archive']['members']}
    if 'portability' in spec:
        proof = result['portability_readout']
        require(proof['contract_id'] == spec['contract_id'] and proof['status'] == 'COMPLETE'
                and proof['portability'] == spec['portability'] and proof['failure'] is None
                and proof['comparisons'] == proof['successful_comparisons']
                == proof['exact_primary_comparisons'] == spec['portability']['max_comparisons']
                and proof['comparison_log'] == inventory.get('PORTABILITY_COMPARISONS.jsonl')
                and 'PORTABILITY_READOUT.json' in inventory, 'complete portability evidence required')
    total = 0
    for i, row in enumerate(rows):
        root, original = spec['roots'][i], spec['original_cells'][i]
        controls = original['teacher_last_control']-root['cut_after_executed_control']
        windows = spec['full_windows_by_root'][i]
        require(row['status'] == 'EXACT_ORIGINAL_ACTION_REPLAY' and row['pending'] is None
                and row['physical_root_sha256'] == root['physical_root_sha256']
                and row['original_teacher_status'] == original['teacher_status']
                and row['original_teacher_last_control'] == original['teacher_last_control']
                and row['verified_controls'] == controls and row['physics_steps'] == controls*50
                and row['full_windows'] == windows and row['queries'] == windows+1
                and row['partial_terminal_controls'] == spec['terminal_partial_controls'][i]
                and row['source_cut']['sha256'] == original['cut_sha256']
                and row['source_trace']['sha256'] == original['trace_sha256']
                and row['cut_input_sha256'] == original['cut_input_sha256'], 'per-root recovery proof differs')
        require(row['artifact'] == inventory.get(row['artifact']['path'])
                and root['root_id']+'_RECOVERY.json' in inventory, 'root artifact/receipt absent from stored archive')
        require(row['shapes'] == dict(cam_top=[windows, 2, 224, 224, 3], cam_side=[windows, 2, 224, 224, 3],
            joints=[windows, 2, 5], actions=[windows, 6, 2], steps=[windows], input_sha256=[windows]),
            'reported recovered array layout differs')
        total += controls
    native = result['native_runtime']
    require(native['contract_id'] == spec['contract_id'] and native['numpy_version'] == '2.2.6'
            and native['mujoco_library']['sha256'] == spec['environment']['mujoco_library_sha256']
            and spec['environment']['render_vendor'] in native['renderer']['vendor']
            and native['model_instances'] == native['teacher_queries'] == native['policy_queries'] == native['optimizer_updates'] == 0,
            'native runtime/zero-query boundary differs')
    require(total == 2140 and result['active_seconds'] <= 900 and result['archive']['bytes'] <= spec['output_cap_bytes'],
            'recovery work, active-time or archive cap differs')
    if 'technical_repair' in spec:
        prior = spec['technical_repair']
        require(result['active_seconds'] <= prior['current_active_seconds_cap']
                and result['active_seconds']+prior['prior_active_seconds'] <= prior['cumulative_active_seconds_cap'],
                'technical attempt exceeded remaining cumulative active budget')
    return dict(status='RECOVERY_COMPUTE_AND_ARCHIVE_ACCEPTED', contract_id=spec['contract_id'],
        observed_utc=datetime.now(timezone.utc).isoformat(), compute=accepted['compute'], archive=accepted['uploaded'],
        counts=result['counts'], attempted_counts=result['attempted_counts'], full_windows=354, new_later_windows=350,
        original_teacher_statuses=[row['original_teacher_status'] for row in rows], new_policy_outcomes=False,
        training_data_admitted=False, independent_pixel_action_audit_pending=True,
        scope='Compact evidence reconciled against accepted exact source; actual recovered NPZ arrays require independent cloud audit.')


if __name__ == '__main__':
    import argparse
    import importlib.util
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, choices=(1, 2), required=True)
    attempt = parser.parse_args().attempt
    module = importlib.util.spec_from_file_location('exact_recovery_accept_entry',
        HERE/('entry.py' if attempt == 1 else 'retry_entry_002.py'))
    entry = importlib.util.module_from_spec(module)
    module.loader.exec_module(entry)
    spec, _ = entry.load()
    folder = entry.WORK/'shard_01'
    compact_path = folder/'drive_relay/AB_B_B02A_RESULT.json'
    accepted = entry.base.read(folder/'ARCHIVE_ACCEPTANCE.json')
    require(accepted['compact_result'] == entry.base.proof(compact_path), 'accepted compact bytes changed')
    value = audit(spec, entry.base.read(compact_path), accepted)
    value['compact'] = entry.base.proof(compact_path)
    value['acceptance'] = entry.base.proof(folder/'ARCHIVE_ACCEPTANCE.json')
    entry.base.write(HERE/f'COMPUTE_ACCEPTED_{attempt:03d}.json', value)
    print(json.dumps(value, indent=2))
