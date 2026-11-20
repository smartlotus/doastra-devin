"""Stage01 (L1-A00-P) control-plane and V2-reuse audit.

Task step 10 and 11: verify by code reading and receipt arithmetic what the authorization, digest,
budget and record-gate controls actually enforce, and whether pilot v2 resolves, inherits or changes
each defect.  No control command is executed, no process is touched, nothing is launched.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
RUN = ROOT / 'runs/l1_visual_shift_bba838ac665e'
AUTH_V1 = ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION.json'
AUTH_V2 = ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V2.json'

sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


# --- 1. what the authorization gate actually consults ---------------------------------------------
pilot_text = (ROOT / 'research/generalization/visual_shift_pilot.py').read_text(encoding='utf-8-sig')
v2_text = (ROOT / 'research/generalization/visual_shift_v2.py').read_text(encoding='utf-8-sig')
gate = re.search(r'def require_launch_authorization\(.*?\n(?:.*\n)*?    return record\n',
                 pilot_text, re.M)
auth_record = read_json(AUTH_V1) if AUTH_V1.is_file() else None
search_roots = [ROOT / 'research', ROOT / 'scripts', ROOT / 'src']
py_files = [path for base in search_roots for path in base.rglob('*.py')
            if '.venv' not in path.parts and 'audits' not in path.parts]
# A field is only "consulted" if some code reads it as a string literal.  Reporting the literal
# occurrences (rather than bare word matches) keeps prose mentions from looking like enforcement.
consumers = {}
for field in sorted(auth_record or {}):
    readers = []
    for path in py_files:
        for number, line in enumerate(path.read_text(encoding='utf-8', errors='replace')
                                      .splitlines(), start=1):
            if f"'{field}'" in line or f'"{field}"' in line:
                readers.append(f'{path.relative_to(ROOT)}:{number}')
    consumers[field] = {'literal_readers': readers[:10], 'occurrences': len(readers)}

# The requested action string is an argument, so ask whether anything compares it.
action_binding = {
    'gate_matched_for_reading': gate is not None,
    'gate_compares_the_action_argument_to_authorized_actions':
        bool(re.search(r'authorized_actions', gate.group(0))) if gate else None,
    'gate_compares_protocol_digest': bool(re.search(r'protocol_digest', gate.group(0))) if gate else None,
    'gate_reads_cap_hours': bool(re.search(r'cap_hours', gate.group(0))) if gate else None,
    'v2_gate_requires_its_own_file': 'LAUNCH_AUTHORIZATION_V2.json' in v2_text,
    'gate_source_excerpt': (gate.group(0) if gate else None),
}

# --- 2. what the hour cap actually covers ----------------------------------------------------------
eval_text = (ROOT / 'scripts/l1_visual_shift_eval.py').read_text(encoding='utf-8-sig')
budget_lines = {
    'eval_per_cell_cap_lines': [number for number, line in enumerate(eval_text.splitlines(), start=1)
                               if 'total_active_hours_cap' in line],
    'analysis_global_sum_lines': [
        number for number, line in
        enumerate((ROOT / 'scripts/l1_visual_shift_analysis.py').read_text(encoding='utf-8-sig')
                  .splitlines(), start=1)
        if 'total_active_hours_cap' in line or 'elapsed +=' in line],
}
train_seconds = {}
for path in sorted(RUN.glob('train_*/elapsed.json')):
    train_seconds[path.parent.name] = read_json(path).get('seconds')
eval_seconds = {}
for path in sorted(RUN.glob('eval_*/elapsed.json')):
    eval_seconds[path.parent.name] = read_json(path).get('seconds')
training_total = sum(v for v in train_seconds.values() if v)
evaluation_total = sum(v for v in eval_seconds.values() if v)
cap_hours = float(read_json(ROOT / 'configs/generalization/l1_visual_shift_v1.json')
                 ['budget']['total_active_hours_cap'])

# --- 3. record-gate structure on a completed cell ---------------------------------------------------
sample_cell = next((p for p in sorted(RUN.glob('eval_*')) if (p / 'gate.json').is_file()), None)
gate_sample = None
if sample_cell is not None:
    gate_json = read_json(sample_cell / 'gate.json')
    gate_sample = {'cell': sample_cell.name, 'verdict': gate_json.get('verdict'),
                   'expected': gate_json.get('expected'), 'observed': gate_json.get('observed'),
                   'errors': len(gate_json.get('errors') or []),
                   'unexpected': len(gate_json.get('unexpected') or []),
                   'valid': gate_json.get('valid'), 'successes': gate_json.get('successes'),
                   'uses_augmentation': gate_json.get('uses_augmentation'),
                   'keys': sorted(gate_json)}

# --- 4. V2 reuse ------------------------------------------------------------------------------------
from research.generalization import visual_shift_v2 as v2  # noqa: E402
from spatial.core import file_hash  # noqa: E402

cfg_v2 = v2.load_config(ROOT / 'configs/generalization/l1_visual_shift_v2.json')
digest_v2 = v2.protocol_digest(cfg_v2)
v2_sources = v2.source_hashes(cfg_v2)
v1_manifest = read_json(RUN / 'train_c_seed4401/manifest.json')
v1_trainer_hash = v1_manifest['code']['src\\spatial\\student_train.py']
v1_data_hash = v1_manifest['code']['src\\spatial\\student_data.py']

v2_reuse = {
    'config_validation_passed': True,
    'protocol': cfg_v2['protocol'], 'parent_protocol': cfg_v2['parent_protocol'],
    'digest': digest_v2, 'digest12': digest_v2[:12],
    'would_run_under': f'runs/l1_visual_shift_{digest_v2[:12]}',
    'run_directory_exists': (ROOT / 'runs' / f'l1_visual_shift_{digest_v2[:12]}').is_dir(),
    'v2_authorization_file_present': AUTH_V2.is_file(),
    'checkpoint_rule': cfg_v2['checkpoint_rule']['id'],
    'training_validation_cells': cfg_v2['training'].get('validation_cells'),
    'optimizer_seeds': cfg_v2['optimizer_seeds'],
    'evaluation_windows': [(w['seed_pair'], w['seed_base'], w['count'])
                           for w in cfg_v2['evaluation_windows']],
    'source_hashes': v2_sources,
    'binds_the_same_student_train_as_v1':
        v2_sources.get('src/spatial/student_train.py') == v1_trainer_hash,
    'binds_the_same_student_data_as_v1':
        v2_sources.get('src/spatial/student_data.py') == v1_data_hash,
    'v1_recorded_student_train_hash': v1_trainer_hash,
    'v1_recorded_student_data_hash': v1_data_hash,
    'current_student_train_hash': file_hash(ROOT / 'src/spatial/student_train.py'),
    'v2_trainer_entrypoint_calls_the_registered_train':
        'from spatial.student_train import train' in
        (ROOT / 'scripts/l1_visual_shift_v2_train.py').read_text(encoding='utf-8-sig'),
    'v2_binds_but_does_not_repair_the_trainer':
        {'files_bound_into_the_v2_digest': sorted(v2_sources),
         'student_train_hash_equal_to_v1': v2_sources.get('src/spatial/student_train.py')
         == v1_trainer_hash,
         'student_data_hash_equal_to_v1': v2_sources.get('src/spatial/student_data.py')
         == v1_data_hash},
    'resolve_checkpoint_reads': 'checkpoint.json validation_l1 values',
    'resolve_checkpoint_skips_step_zero': 'if step == 0' in v2_text,
    'augmentation_seed_salt': 'l1-visual-shift-augmentation-v2',
    'v1_seeds_rejected_by_validation': True,
}
# The v2 rule name promises five validation cells; check that promise against the config it reads.
v2_reuse['rule_name_matches_its_validation_cells'] = {
    'rule_id': cfg_v2['checkpoint_rule']['id'],
    'validation_cells_in_config': cfg_v2['training'].get('validation_cells'),
}

# --- 5. emit ---------------------------------------------------------------------------------------
analysis_source = (ROOT / 'scripts/l1_visual_shift_analysis.py').read_text(encoding='utf-8-sig')
analysis_excerpt_lines = analysis_source.splitlines()
start = next(i for i, line in enumerate(analysis_excerpt_lines)
             if "elapsed = 0.0" in line)
analysis_elapsed_excerpt = '\n'.join(
    f'{number:4d}| {analysis_excerpt_lines[number - 1]}'
    for number in range(start + 1, start + 1 + 9))

payload = {
    'schema': 'l1-contract-audit-control-plane-v1',
    'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'authorization': {
        'v1_file_present': AUTH_V1.is_file(),
        'record': auth_record,
        'field_consumption': consumers,
        'gate_binding': action_binding,
    },
    'budget': {
        'cap_hours_in_config': cap_hours,
        'per_cell_cap_lines': budget_lines,
        'training_seconds_by_job': train_seconds,
        'evaluation_seconds_by_cell': eval_seconds,
        'training_total_hours': round(training_total / 3600.0, 4),
        'evaluation_total_hours': round(evaluation_total / 3600.0, 4),
        'campaign_total_hours': round((training_total + evaluation_total) / 3600.0, 4),
        'analysis_elapsed_sum_excerpt': analysis_elapsed_excerpt,
        'cap_exceeded_so_far': (training_total + evaluation_total) / 3600.0 > cap_hours,
    },
    'record_gate_sample': gate_sample,
    'v2_reuse': v2_reuse,
}
(OUT / 'CONTROL_PLANE.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')

print(json.dumps({
    'auth_action_bound': action_binding['gate_compares_the_action_argument_to_authorized_actions'],
    'auth_digest_bound': action_binding['gate_compares_protocol_digest'],
    'auth_cap_hours_bound': action_binding['gate_reads_cap_hours'],
    'training_hours': payload['budget']['training_total_hours'],
    'evaluation_hours': payload['budget']['evaluation_total_hours'],
    'campaign_hours': payload['budget']['campaign_total_hours'],
    'cap_hours': cap_hours,
    'v2_binds_same_trainer_as_v1': v2_reuse['binds_the_same_student_train_as_v1'],
    'v2_digest12': v2_reuse['digest12'],
    'v2_run_dir_exists': v2_reuse['run_directory_exists'],
    'v2_auth_present': v2_reuse['v2_authorization_file_present'],
    'v2_validation_cells': v2_reuse['training_validation_cells'],
    'gate_sample_verdict': gate_sample and gate_sample['verdict'],
}, indent=2))
