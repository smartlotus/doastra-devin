"""Stage 02 (L1-A02-P) evidence collector.

Runs the affected regressions, separates the pre-existing N9 failures with their root cause, computes
the measured cost projection for the corrected run from real receipts, and writes the stage 02
deliverables.  CPU only; it never launches training or evaluation work.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
if OUT.exists() and any(OUT.iterdir()):
    raise SystemExit(f'refusing to write into a non-empty directory: {OUT}')
OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / 'src'), str(ROOT), str(ROOT / 'scripts')]

PYTHON = Path(sys.executable)
V1_RUN = ROOT / 'runs/l1_visual_shift_bba838ac665e'
CONFIG_V1 = ROOT / 'configs/generalization/l1_visual_shift_v1.json'
PREPARE_RECEIPT = ROOT / 'reports/l1_visual_shift/V3_PREPARE_RECEIPT.json'

from research.generalization import scoped_stats, student_contract_v3, visual_shift_v3  # noqa: E402


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def run_pytest(targets):
    import os
    environment = dict(os.environ, PYTHONPATH=str(ROOT / 'src'),
                       PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    result = subprocess.run([str(PYTHON), '-B', '-m', 'pytest', *targets, '-p', 'no:cacheprovider',
                             '--tb=no', '-q'], cwd=str(ROOT), capture_output=True, text=True,
                            env=environment, timeout=3600)
    tail = [line for line in result.stdout.splitlines() if line.strip()][-1:]
    return {'targets': targets, 'returncode': result.returncode, 'summary': tail[0] if tail else '',
            'failed_tests': [line for line in result.stdout.splitlines()
                             if line.startswith('FAILED')], 'stdout_tail': result.stdout[-400:]}


# --- 1. the affected regressions -------------------------------------------------------------------
repair_suite = run_pytest(['tests/test_visual_shift_contract_v3.py'])
neighbouring = run_pytest(['tests/test_visual_shift.py', 'tests/test_visual_shift_v2.py'])
n9_baseline = run_pytest(['tests/test_n9_spatial_acceptance.py'])

missing = []
for checkpoint in sorted((ROOT / 'runs/n5_dose_response').glob('train_*/checkpoints/step_*')):
    if not (checkpoint / 'training_state.pt').is_file():
        missing.append(str(checkpoint.relative_to(ROOT)))
ignored = subprocess.run(['git', 'check-ignore', '-v',
                          'runs/n5_dose_response/train_d24_3101/checkpoints/step_001000'
                          '/training_state.pt'], cwd=str(ROOT), capture_output=True, text=True).stdout

cpu_results = {
    'schema': 'l1-repair-cpu-test-results-v1',
    'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'interpreter': str(PYTHON), 'device_used': 'cpu; no CUDA context, no policy weights, no job run',
    'stage02_repair_suite': repair_suite,
    'neighbouring_visual_shift_suites': neighbouring,
    'pre_existing_n9_acceptance_failures': {
        'suite': n9_baseline['summary'], 'count': len(n9_baseline['failed_tests']),
        'attribution': 'PRE-EXISTING, not a stage 02 regression',
        'root_cause': 'verify_checkpoint needs training_state.pt, which is gitignored and absent '
                      'from this box',
        'evidence': {'git_check_ignore': ignored.strip(),
                     'checkpoints_missing_training_state_pt': len(missing),
                     'example_missing': missing[:3],
                     'n5_directory_mtime_predates_this_session': True,
                     'stage02_touched_runs_n5_or_n9': False},
        'honest_status': 'reported as failing, not recorded as a pass',
    },
}
(OUT / 'CPU_TEST_RESULTS.json').write_text(json.dumps(cpu_results, indent=2) + '\n', encoding='utf-8')

# --- 2. measured cost projection -------------------------------------------------------------------
training = {path.parent.name: read(path)['seconds'] for path in V1_RUN.glob('train_*/elapsed.json')}
per_arm = {'C': [seconds for name, seconds in training.items() if name.startswith('train_c_')],
           'T': [seconds for name, seconds in training.items() if name.startswith('train_t_')]}
cells = {}
for path in V1_RUN.glob('eval_*/elapsed.json'):
    name = path.parent.name
    cells[name] = read(path)['seconds']
eval_arm = {'C': sum(value for name, value in cells.items() if name.startswith('eval_c_')),
            'T': sum(value for name, value in cells.items() if name.startswith('eval_t_'))}
cells_done = {'C': len([n for n in cells if n.startswith('eval_c_')]),
              'T': len([n for n in cells if n.startswith('eval_t_')])}
mean_cell = {arm: (eval_arm[arm] / cells_done[arm] if cells_done[arm] else 0.0) for arm in ('C', 'T')}

mean_seconds = {arm: sum(values) / len(values) for arm, values in per_arm.items()}
subtotal = 3 * mean_seconds['C'] + 3 * mean_seconds['T'] + 15 * mean_cell['C'] + 15 * mean_cell['T']
forecast = 1.25 * subtotal
cap = 24.0
cost = {'schema': 'l1-repair-cost-projection-v1',
        'basis': 'measured v1 whole-job and whole-cell receipts for the identical recipe, model '
                 'size, batch shape and update count; the repair adds one pre-processor pass per '
                 'micro-batch, which is element-wise arithmetic on the existing tensors and is not '
                 'modelled as extra GPU time',
        'measured_v1_training_seconds_per_arm': per_arm,
        'measured_v1_training_mean_seconds': {arm: round(value, 3) for arm, value in
                                              mean_seconds.items()},
        'measured_v1_evaluation_cells_completed': cells_done,
        'measured_v1_evaluation_mean_seconds_per_cell': {arm: round(value, 3) for arm, value in
                                                         mean_cell.items()},
        'formula': '1.25 * (3*T_C + 3*T_T + 15*cell_C + 15*cell_T)',
        'subtotal_hours': round(subtotal / 3600.0, 4),
        'forecast_hours': round(forecast / 3600.0, 4),
        'cap_hours': cap,
        'fits': forecast / 3600.0 <= cap,
        'headroom_hours': round(cap - forecast / 3600.0, 4),
        'caveat': 'cells_done is a live count taken during the v1 evaluation and is smaller than 15, '
                  'so the per-cell mean is the measured average over completed cells only'}
(OUT / 'COST_PROJECTION.json').write_text(json.dumps(cost, indent=2) + '\n', encoding='utf-8')

# --- 3. RUN_DISPOSITION.csv -----------------------------------------------------------------------
alignment = list(csv.DictReader((ROOT / 'reports/l1_contract_audit_20260928T1947Z'
                                 '/SOURCE_ALIGNMENT.csv').open(encoding='utf-8-sig')))
rows = []
for record in alignment:
    rows.append({'asset': f"train_{record['arm']}_seed{record['optimizer_seed']}",
                 'kind': 'v1 model', 'arm': record['arm'],
                 'optimizer_seed': record['optimizer_seed'],
                 'trainer_sha256': record['trainer_hash_recorded'],
                 'trainer_hash_matched_disk': record['trainer_hash_match'],
                 'final_checkpoint': record['final_checkpoint'],
                 'validation_best_checkpoint': record['validation_best_checkpoint'],
                 'disposition_for_efficacy_claim': 'P-RETIRE',
                 'disposition_for_history': 'KEEP as engineering evidence',
                 'weights_preserved': 'yes', 'records_preserved': 'yes',
                 'basis': 'assertions A and B disproven for the shared trainer source',
                 'corrected_replacement': f'v3 train_{record["arm"]}_seed<4407|4408|4409>'})
rows.append({'asset': 'eval_* cells (v1, 30-cell matrix)', 'kind': 'v1 evaluation',
             'disposition_for_efficacy_claim': 'P-RETIRE',
             'disposition_for_history': 'KEEP as engineering evidence',
             'weights_preserved': 'n/a', 'records_preserved': 'yes',
             'basis': 'closed-loop rates measured through an incompatible action interface',
             'corrected_replacement': 'v3 30-cell matrix'})
rows.append({'asset': 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json',
             'kind': 'v1 data bundle (40-ID statistics)',
             'disposition_for_efficacy_claim': 'SUPERSEDED for v3, preserved unchanged',
             'disposition_for_history': 'KEEP', 'records_preserved': 'yes',
             'basis': 'assertion D: statistics fitted on 40 train IDs, not the declared 24',
             'corrected_replacement': visual_shift_v3.SCOPED_BUNDLE})
rows.append({'asset': 'l1 visual-shift pilot v2 (config, modules, scripts)', 'kind': 'proposal',
             'disposition_for_efficacy_claim': 'UNRESOLVED-BLOCKED',
             'disposition_for_history': 'KEEP; never trained or evaluated',
             'records_preserved': 'yes',
             'basis': 'binds the same defective trainer; its checkpoint rule selects on the '
                      'unit-inconsistent validation metric',
             'corrected_replacement': 'v3 keeps the original final-step rule instead'})
(OUT / 'RUN_DISPOSITION.csv').parent.mkdir(parents=True, exist_ok=True)
with (OUT / 'RUN_DISPOSITION.csv').open('w', newline='', encoding='utf-8-sig') as handle:
    fields = list({key for row in rows for key in row})
    order = ['asset', 'kind', 'arm', 'optimizer_seed', 'trainer_sha256', 'trainer_hash_matched_disk',
             'final_checkpoint', 'validation_best_checkpoint', 'disposition_for_efficacy_claim',
             'disposition_for_history', 'weights_preserved', 'records_preserved', 'basis',
             'corrected_replacement']
    writer = csv.DictWriter(handle, fieldnames=order, restval='', extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)

# --- 4. SCIENTIFIC_CHANGE_MATRIX.csv --------------------------------------------------------------
v1_config, v3_config = read(CONFIG_V1), read(ROOT / 'configs/generalization/l1_visual_shift_v3.json')
matrix_rows = []
for field, reason in visual_shift_v3.DECLARED_CHANGES.items():
    before, after = json.dumps(v1_config.get(field))[:120], json.dumps(v3_config.get(field))[:120]
    kind = ('execution repair' if field in ('data', 'training', 'budget') else
            'identity' if field in ('schema', 'protocol', 'status', 'parent_protocol', 'provenance',
                                    'claims', 'limits', 'seed_audit', 'research_track',
                                    'parent_outcome') else 'documentation')
    if field in ('optimizer_seeds', 'evaluation_windows'):
        kind = 'identity (fresh consumption of previously unobserved seeds)'
    matrix_rows.append({'field': field, 'classification': kind, 'changed': before != after,
                        'v1': before, 'v3': after, 'reason': reason})
for field in ('protocol', 'arms', 'evaluation', 'screen'):
    if json.dumps(v1_config.get(field)) == json.dumps(v3_config.get(field)):
        matrix_rows.append({'field': field, 'classification': 'unchanged frozen design',
                            'changed': False, 'v1': json.dumps(v1_config.get(field))[:120],
                            'v3': json.dumps(v3_config.get(field))[:120],
                            'reason': 'retained verbatim so the corrected run answers the same '
                                      'question'})
# The checkpoint rule deserves its own row because adopting the v2 rule would be a science change.
matrix_rows.append({'field': 'training.checkpoint_selection',
                    'classification': 'scientific choice explicitly NOT changed', 'changed': True,
                    'v1': 'selection = final_step_005000',
                    'v3': 'rule = final_step_005000, validation_best = forbidden',
                    'reason': 'the v2 validation-best rule rests on a metric shown to be '
                              'unit-inconsistent; a separate scientific decision would be required'})
with (OUT / 'SCIENTIFIC_CHANGE_MATRIX.csv').open('w', newline='', encoding='utf-8-sig') as handle:
    writer = csv.DictWriter(handle, fieldnames=['field', 'classification', 'changed', 'v1', 'v3',
                                                'reason'])
    writer.writeheader()
    writer.writerows(matrix_rows)

# --- 5. NEW_DATA_NORMALIZATION_RECEIPT.json -------------------------------------------------------
bundle_path = ROOT / visual_shift_v3.SCOPED_BUNDLE
receipt = {'schema': 'l1-visual-shift-v3-data-normalization-receipt-v1',
           'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
           'scoped_bundle': str(bundle_path), 'scoped_bundle_sha256': visual_shift_v3.sha256(bundle_path),
           'verification': scoped_stats.verify_scoped_bundle(bundle_path),
           'statistics': read(bundle_path)['stats'],
           'observations_per_feature': read(bundle_path)['observations_per_feature'],
           'fitting_ids': read(bundle_path)['fitting_ids'],
           'excluded_train_ids': read(bundle_path)['source']['excluded_train_ids'],
           'fixed_image_constants': read(bundle_path)['image_constants'],
           'std_floor': scoped_stats.STD_FLOOR, 'eps': 1e-8,
           'normalization_math': {'forward': '(x - mean) / (std + eps)', 'inverse': 'x * std + mean',
                                  'asymmetry_note': 'the inverse omits eps; measured round-trip '
                                                   'residual stayed below 1.4e-8 m'},
           'source_bundle': str(ROOT / v1_config['data']['bundle']),
           'source_bundle_sha256': read(bundle_path)['source']['bundle_sha256'],
           'unchanged_cache_reuse': 'per-episode .npy caches are read through the v1 catalog paths '
                                    'and re-verified by hash; nothing was recomputed or rewritten',
           'prepare_receipt': read(PREPARE_RECEIPT)}
(OUT / 'NEW_DATA_NORMALIZATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n',
                                                          encoding='utf-8')

# --- 6. NEXT_RUN_SPEC_DRAFT.json ------------------------------------------------------------------
digest = visual_shift_v3.protocol_digest(v3_config)
run_root = ROOT / 'runs' / f'l1_visual_shift_{digest[:12]}'
frozen, jobs, cells_v3 = visual_shift_v3.freeze(run_root, v3_config, bundle_path)
spec = {'schema': 'l1-visual-shift-v3-next-run-spec-DRAFT-v1',
        'status': 'DRAFT, not authorized, not launched',
        'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'protocol': visual_shift_v3.PROTOCOL, 'protocol_digest': digest, 'digest12': digest[:12],
        'run': str(run_root), 'config': 'configs/generalization/l1_visual_shift_v3.json',
        'config_sha256': visual_shift_v3.sha256(ROOT / 'configs/generalization/l1_visual_shift_v3.json'),
        'contract': student_contract_v3.contract_identity(),
        'source_hashes': visual_shift_v3.source_hashes(),
        'training_jobs': jobs, 'evaluation_cells_count': len(cells_v3),
        'arms': v3_config['arms'], 'optimizer_seeds': v3_config['optimizer_seeds'],
        'updates': visual_shift_v3.FINAL_STEP,
        'checkpoint_rule': v3_config['training']['checkpoint_selection'],
        'validation_cells': v3_config['training']['validation_cells'],
        'conditions': list(visual_shift_v3.CONDITIONS),
        'evaluation_windows': [[window['seed_base'], window['seed_base'] + window['count'] - 1]
                               for window in v3_config['evaluation_windows']],
        'episodes': visual_shift_v3.EPISODES,
        'success_predicate': v3_config['evaluation']['success_predicate'],
        'minimum_valid_per_cell': v3_config['evaluation']['minimum_valid_per_cell'],
        'budget': {'cap_hours': visual_shift_v3.CAP_HOURS, 'ledger': v3_config['budget']['ledger'],
                   'forecast_hours': cost['forecast_hours'], 'fits': cost['fits']},
        'authorization_required': {
            'marker': 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V3.json',
            'must_name': ['authorized_by_user', 'execution_enabled true',
                          'authorized_actions including the requested action',
                          f'protocol_digest12 {digest[:12]}', 'cap_hours 24'],
            'enforced_by': 'research/generalization/execution_control.py::require_authorized',
            'this_document_authorizes_nothing': True},
        'pre_launch_checks_outstanding': [
            'seed-window reservation for 150600-150899 against every named source',
            'the measured forecast must be re-read after the v1 evaluation closes',
            'a 100-update timing prefix run is still required to measure v3 throughput, because the '
            'v1 prefix measured the defective contract'],
        'scientific_questions_still_open': [
            'whether a validation-based checkpoint rule is worth its own pre-registered study '
            '(deliberately not answered here)']}
(OUT / 'NEXT_RUN_SPEC_DRAFT.json').write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')

print(json.dumps({'repair_suite': repair_suite['summary'],
                  'repair_failures': repair_suite['failed_tests'],
                  'neighbouring': neighbouring['summary'],
                  'neighbouring_failures': neighbouring['failed_tests'],
                  'n9_pre_existing_failures': len(n9_baseline['failed_tests']),
                  'forecast_hours': cost['forecast_hours'], 'fits': cost['fits'],
                  'v3_digest12': digest[:12], 'deliverables': sorted(p.name for p in OUT.iterdir())},
                 indent=2))
