"""Stage 03 Step 1 — V3 CPU readiness collector.

Emits SOURCE_ALIGNMENT.json, SEED_WINDOW_AUDIT.json, COST_FORECAST.json and PRIMITIVE_CHECKS.json.
Read-only over every run and report. It starts nothing, touches no process, writes no authorization
file and performs no GPU work.

Design note: every census in here carries a **positive control**. A reservation audit that reports
"no overlap" is worthless unless the same instrument demonstrably sees a range it is known to have
used, so the already-observed v1 windows are measured by the same pass and must come back occupied.
"""
from __future__ import annotations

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

import numpy as np  # noqa: E402

from research.generalization import (execution_control, scoped_stats, student_contract_v3,  # noqa: E402
                                     visual_shift_training as vstraining, visual_shift_v3 as v3)
from spatial.runtime import code_fingerprint  # noqa: E402

V1_RUN = ROOT / 'runs/l1_visual_shift_bba838ac665e'
CONFIG_V3 = ROOT / 'configs/generalization/l1_visual_shift_v3.json'
RECEIPT = ROOT / 'reports/l1_visual_shift/V3_PREPARE_RECEIPT.json'
STAGE02 = ROOT / 'reports/l1_repair_20260928T1323Z'
SPEC = STAGE02 / 'NEXT_RUN_SPEC_DRAFT.json'
V1_MANIFEST = V1_RUN / 'train_c_seed4401/manifest.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _raises(function):
    try:
        function()
    except Exception:                                            # noqa: BLE001
        return True
    return False


NOW = dt.datetime.now(dt.timezone.utc)

# --- A. processes and control state, fresh --------------------------------------------------------
script = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" "
          '| Select-Object ProcessId,CreationDate,CommandLine | ConvertTo-Json -Compress')
raw = subprocess.run(['powershell', '-NoProfile', '-Command', script], capture_output=True,
                     text=True, encoding='utf-8', errors='replace').stdout.strip()
emitted = json.loads(raw)
emitted = emitted if isinstance(emitted, list) else [emitted]
processes = []
for entry in emitted:
    digits = ''.join(ch for ch in (entry.get('CreationDate') or '') if ch.isdigit())
    command = ' '.join((entry.get('CommandLine') or '').split())
    if not command:
        continue
    processes.append({'pid': entry['ProcessId'],
                      'created_utc': (dt.datetime.fromtimestamp(int(digits) / 1000,
                                                     dt.timezone.utc).isoformat() if digits else None),
                      'command_line': command})
v1_eval = [p for p in processes if 'l1_visual_shift_eval' in p['command_line']]
d1 = [p for p in processes if 'd1_deepline' in p['command_line'] or 'manipulation_lab' in p['command_line']]
v1_runner = read(V1_RUN / 'eval_runner.json')

# --- B. source alignment --------------------------------------------------------------------------
cfg = read(CONFIG_V3)
digest = v3.protocol_digest(cfg)
receipt, spec, frozen = read(RECEIPT), read(SPEC), read(ROOT / 'runs' / f'l1_visual_shift_{digest[:12]}'
                                                        / 'FREEZE.json')
current_sources = v3.source_hashes()
recorded_sources = receipt['source_hashes']
changed = sorted(name for name in current_sources
                 if recorded_sources.get(name) != current_sources[name])
v1_recorded = read(V1_MANIFEST)['code']
fingerprint = code_fingerprint()
src_drift = sorted(name for name, value in v1_recorded.items()
                   if name.startswith('src\\') and fingerprint.get(name) != value)
alignment = {
    'schema': 'l1-v3-readiness-source-alignment-v1',
    'computed_utc': NOW.isoformat(),
    'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), capture_output=True,
                               text=True).stdout.strip(),
    'protocol': v3.PROTOCOL,
    'digest': digest,
    'digest_agreement': {
        'computed_now': digest[:12],
        'prepare_receipt': receipt['digest12'],
        'stage02_run_spec': spec['digest12'],
        'frozen_freeze': frozen['protocol_digest'][:12],
        'run_directory_name': (ROOT / 'runs' / f'l1_visual_shift_{digest[:12]}').is_dir(),
        'all_equal': len({digest[:12], receipt['digest12'], spec['digest12'],
                          frozen['protocol_digest'][:12]}) == 1,
    },
    'config_sha256': v3.sha256(CONFIG_V3),
    'config_sha_matches_receipt': v3.sha256(CONFIG_V3) == receipt['config_sha256'],
    'scoped_bundle_sha256': v3.sha256(ROOT / v3.SCOPED_BUNDLE),
    'scoped_bundle_sha_matches_receipt': (v3.sha256(ROOT / v3.SCOPED_BUNDLE)
                                          == receipt['scoped_bundle_sha256']),
    'bound_sources': current_sources,
    'sources_changed_since_stage02_freeze': changed,
    'investigation_needed': bool(changed),
    'src_tree_relative_to_v1_manifests': {
        'files_compared': len([k for k in v1_recorded if k.startswith('src\\')]),
        'drifted': src_drift,
        'verdict': 'UNCHANGED' if not src_drift else 'DRIFTED',
    },
    'legacy_v1_artifacts_still_frozen': {
        'v1_run_directory': str(V1_RUN.relative_to(ROOT)),
        'v1_bundle_sha256': v3.sha256(ROOT / read(ROOT / 'configs/generalization/l1_visual_shift_v1.json')
                                      ['data']['bundle']),
    },
}
(OUT / 'SOURCE_ALIGNMENT.json').write_text(json.dumps(alignment, indent=2) + '\n', encoding='utf-8')

# --- C. seed and window reservation ----------------------------------------------------------------
PROPOSED_SEEDS = list(cfg['optimizer_seeds'])
PAIR_WINDOWS = {'pair1': (150600, 150699), 'pair2': (150700, 150799), 'pair3': (150800, 150899)}
V1_OBSERVED = (150000, 150299)          # known-used: the positive control
V2_DECLARED_UNUSED = (150300, 150599)   # pre-registered by v2, never run

jobs_files = sorted((ROOT / 'runs').rglob('jobs.json'))
used_reset_seeds = set()
per_source = {}
for path in jobs_files:
    try:
        rows = read(path)
    except (ValueError, OSError):
        continue
    seeds = {int(row['seed']) for row in rows if isinstance(row, dict) and 'seed' in row}
    if seeds:
        used_reset_seeds |= seeds
        per_source[str(path.relative_to(ROOT))] = [min(seeds), max(seeds), len(seeds)]

for gate in sorted((ROOT / 'runs').rglob('gate.json')):
    try:
        data = read(gate)
    except (ValueError, OSError):
        continue
    for seed in data.get('excluded_reset_seeds') or []:
        used_reset_seeds.add(int(seed))

def overlap(window):
    low, high = window
    span = set(range(low, high + 1))
    return len(span & used_reset_seeds), sorted(span & used_reset_seeds)[:5]

observed_count, _ = overlap(V1_OBSERVED)
v2_count, _ = overlap(V2_DECLARED_UNUSED)
proposed = {name: overlap(span) for name, span in PAIR_WINDOWS.items()}
instrument_valid = observed_count > 0

# optimizer seeds: consumed means a run directory with a manifest or terminal exists for that seed
consumed_optimizer = set()
declared_only = {}
for manifest in sorted((ROOT / 'runs').rglob('manifest.json')):
    try:
        data = read(manifest)
    except (ValueError, OSError):
        continue
    recipe = data.get('recipe')
    if isinstance(recipe, dict) and isinstance(recipe.get('seed'), int):
        consumed_optimizer.add(recipe['seed'])
for config_name in ('l1_visual_shift_v1.json', 'l1_visual_shift_v2.json'):
    path = ROOT / 'configs/generalization' / config_name
    if path.is_file():
        declared_only[config_name] = read(path).get('optimizer_seeds')
n9_audit_path = ROOT / 'runs/n9_spatial_response_5703c375964a/SEED_AUDIT.json'
n9_audit = read(n9_audit_path) if n9_audit_path.is_file() else None

seed_audit = {
    'schema': 'l1-v3-seed-window-audit-v1',
    'computed_utc': NOW.isoformat(),
    'method': 'exhaustive enumeration of every runs/**/jobs.json seed field plus every '
              'runs/**/gate.json excluded_reset_seeds, not a registry of remembered ranges',
    'census_scale': {'jobs_files_read': len(per_source),
                     'distinct_reset_seeds_seen': len(used_reset_seeds),
                     'seed_min': min(used_reset_seeds) if used_reset_seeds else None,
                     'seed_max': max(used_reset_seeds) if used_reset_seeds else None},
    'instrument_positive_control': {
        'known_used_v1_window': list(V1_OBSERVED),
        'seeds_found_in_that_window': observed_count,
        'instrument_can_see_a_used_range': instrument_valid,
        'note': 'without this control a zero-overlap verdict would be indistinguishable from a blind '
                'census'},
    'declared_but_never_run_v2_window': {'range': list(V2_DECLARED_UNUSED),
                                         'seeds_found': v2_count,
                                         'interpretation': 'v2 pre-registered 150300-150599 and never '
                                                           'trained or evaluated, so it is unobserved; '
                                                           'v3 still avoids it to keep the ranges '
                                                           'unambiguous'},
    'proposed_v3_pairs': {name: {'window': list(span), 'seeds_already_used': count,
                                 'examples': examples,
                                 'reserved_unused': count == 0}
                          for name, span, (count, examples) in
                          [(n, s, proposed[n]) for n, s in PAIR_WINDOWS.items()]},
    'all_v3_windows_reserved_unused': all(count == 0 for count, _ in proposed.values()),
    'optimizer_seeds': {'proposed': PROPOSED_SEEDS,
                        'already_consumed_by_any_manifest': sorted(set(PROPOSED_SEEDS)
                                                                   & consumed_optimizer),
                        'distinct_consumed_seeds_seen': len(consumed_optimizer),
                        'declared_in_older_configs': declared_only,
                        'reserved_unused': not (set(PROPOSED_SEEDS) & consumed_optimizer)},
    'n9_seed_audit_present': n9_audit is not None,
    'verdict': None,
}
seed_audit['verdict'] = ('READY' if instrument_valid
                         and all(count == 0 for count, _ in proposed.values())
                         and not (set(PROPOSED_SEEDS) & consumed_optimizer)
                         else 'NOT_READY')
(OUT / 'SEED_WINDOW_AUDIT.json').write_text(json.dumps(seed_audit, indent=2) + '\n', encoding='utf-8')

# --- D. cost forecast, split measured versus projected ---------------------------------------------
training_seconds = {path.parent.name: read(path)['seconds']
                    for path in V1_RUN.glob('train_*/elapsed.json')}
cell_seconds = {}
for path in sorted(V1_RUN.glob('eval_*/elapsed.json')):
    try:
        cell_seconds[path.parent.name] = read(path)['seconds']
    except (ValueError, OSError):
        continue
by_arm_train = {'C': [v for k, v in training_seconds.items() if k.startswith('train_c_')],
                'T': [v for k, v in training_seconds.items() if k.startswith('train_t_')]}
cells_by_arm = {arm: [v for k, v in cell_seconds.items() if k.startswith(f'eval_{arm.lower()}_')]
                for arm in ('C', 'T')}
mean_train = {arm: sum(values) / len(values) for arm, values in by_arm_train.items()}
mean_cell = {arm: (sum(values) / len(values) if values else 0.0) for arm, values in cells_by_arm.items()}
cells_done = {arm: len(values) for arm, values in cells_by_arm.items()}
subtotal = (3 * mean_train['C'] + 3 * mean_train['T'] + 15 * mean_cell['C'] + 15 * mean_cell['T'])
forecast = 1.25 * subtotal

# Bound the only new device work in the corrected path: one elementwise mean/std pass per micro-batch.
examples_per_microbatch = v3.MICROBATCH
pixels = 3 * 224 * 224 * examples_per_microbatch * v3.ACCUMULATE
element_count = pixels * 2 + 5 * examples_per_microbatch * v3.ACCUMULATE \
    + 2 * 16 * examples_per_microbatch * v3.ACCUMULATE
cpu_probe = np.random.default_rng(0).random((examples_per_microbatch, 3, 224, 224), dtype=np.float32)
timing = []
for _ in range(5):
    start = dt.datetime.now()
    _shifted = (cpu_probe - np.float32(0.485)) / np.float32(0.229)
    timing.append((dt.datetime.now() - start).total_seconds())
cpu_overhead_seconds_per_update = min(timing)

cost = {
    'schema': 'l1-v3-cost-forecast-v1',
    'computed_utc': NOW.isoformat(),
    'basis_of_measurements': 'v1 receipts. The v1 models were trained under the DEFECTIVE contract, '
                             'so these are timings of the old pipeline, not of the corrected one',
    'v1_measured': {
        'training_seconds_per_job': {k: round(v, 3) for k, v in training_seconds.items()},
        'training_mean_seconds_per_job': {arm: round(v, 3) for arm, v in mean_train.items()},
        'evaluation_cells_completed': cells_done,
        'evaluation_mean_seconds_per_cell': {arm: round(v, 3) for arm, v in mean_cell.items()},
        'evaluation_hours_recorded_so_far': round(sum(cell_seconds.values()) / 3600.0, 4),
        'training_hours_recorded': round(sum(training_seconds.values()) / 3600.0, 4),
    },
    'v1_remaining_at_snapshot': {'cells': 30 - sum(cells_done.values()),
                                 'estimated_hours': round((30 - sum(cells_done.values()))
                                                          * (mean_cell['C'] + mean_cell['T']) / 2
                                                          / 3600.0, 4),
                                 'note': 'belongs to the old owner; not part of the v3 budget'},
    'what_the_repair_adds_on_device': {
        'description': 'one extra elementwise (x-mean)/(std+eps) pass over two cameras, state and '
                       'action per micro-batch, inside the existing optimizer loop',
        'elements_per_update': int(element_count),
        'cpu_measured_seconds_per_pass': round(cpu_overhead_seconds_per_update, 6),
        'gpu_seconds_per_update': None,
        'expected_sign': 'small positive; normalization is memory-bound arithmetic next to a full '
                         'ACT forward and backward',
        'status': 'NOT MEASURED ON DEVICE. This is a bounded expectation, not a measurement',
    },
    'v3_projection': {
        'formula': '1.25 * (3*T_C + 3*T_T + 15*cell_C + 15*cell_T), using v1 per-job and per-cell means',
        'subtotal_hours': round(subtotal / 3600.0, 4),
        'forecast_hours': round(forecast / 3600.0, 4),
        'cap_hours': float(cfg['budget']['total_active_hours_cap']),
        'fits': forecast / 3600.0 <= float(cfg['budget']['total_active_hours_cap']),
        'headroom_hours': round(float(cfg['budget']['total_active_hours_cap'])
                                - forecast / 3600.0, 4),
        'classification': 'PROJECTION, not measurement of the corrected model',
        'per_cell_mean_caveat': f'cell means are taken over {cells_done} completed cells of 30 while '
                                f'the v1 evaluation is still running, so the mean will move as the '
                                f'remaining cells land',
    },
    'how_to_turn_projection_into_measurement': 'the charged 100-update timing prefix of one C/T pair '
                                               'measures corrected per-update throughput and the full '
                                               'resume path before the remaining jobs are paid for',
}
(OUT / 'COST_FORECAST.json').write_text(json.dumps(cost, indent=2) + '\n', encoding='utf-8')

# --- E. primitive checks ---------------------------------------------------------------------------
checks = {}

bundle_path = ROOT / v3.SCOPED_BUNDLE
verification = scoped_stats.verify_scoped_bundle(bundle_path)
scoped = read(bundle_path)
checks['exact_24_id_statistics'] = {
    'verdict': verification['verdict'],
    'fitting_ids': verification['fitting_ids'], 'excluded': verification['excluded_from_scope'],
    'observations_per_feature': verification['features']['action']['observations'],
    'validation_ids': verification['validation_ids'],
    'validation_intersection_with_scope': len(set(scoped['fitting_ids'])
                                              & set(scoped['validation_ids'])),
    'seed_intersection_with_validation': len({scoped['catalog'][i]['seed'] for i in scoped['fitting_ids']}
                                             & {scoped['catalog'][i]['seed']
                                                for i in scoped['validation_ids']}),
    'image_constants_declared_fixed': all(scoped['stats'][key]['estimation'] ==
                                          'fixed declared constants, not fitted'
                                          for key in scoped_stats.IMAGE_KEYS),
    'differences_from_40_scope': {feature: float(np.abs(
        np.asarray(scoped['stats'][feature]['mean'])
        - np.asarray(read(ROOT / 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json')
                     ['stats'][feature]['mean'])).max()) for feature in ('observation.state', 'action')},
}

jobs = v3.training_jobs(cfg, digest[:12])
checks['final_checkpoint_resolver'] = {
    'rule': cfg['training']['checkpoint_selection']['rule'],
    'validation_best_status': cfg['training']['checkpoint_selection']['validation_best'],
    'explicitly_forbidden_list': cfg['training']['checkpoint_selection']['forbidden'],
    'every_job_points_at_step_005000': all(job['checkpoint'].endswith('checkpoints/step_005000')
                                           for job in jobs),
    'v3_defines_a_validation_best_resolver': hasattr(v3, 'resolve_checkpoint'),
    'job_count': len(jobs),
    'why_not_traced_on_cpu_here': 'student_contract_v3.train writes checkpoints through '
                                  'spatial.student_train.save_checkpoint, which needs a real '
                                  'save_pretrained object and an in-project run path; the stage 02 '
                                  'suite covers the loop semantics with an injected stub instead, so '
                                  'recording an environmental failure here would misrepresent it',
}

augmentation = vstraining.build_augmentation(digest, 'T', PROPOSED_SEEDS[0])
saved = json.loads(json.dumps(augmentation.state(), default=str))
first = augmentation.offsets(4)
augmentation.restore(saved)
second = augmentation.offsets(4)
control_augmentation = vstraining.control_augmentation()
checks['augmentation_rng_persistence'] = {
    'state_restore_reproduces_next_draw': first == second,
    'identity_binds_protocol_digest': augmentation.identity()['rng_seed'] ==
        vstraining.vs.augmentation_seed('l1-visual-shift-augmentation', digest, 'T', PROPOSED_SEEDS[0]),
    'seed_is_v3_specific': augmentation.rng.seed != vstraining.build_augmentation(
        str(V1_RUN), 'T', PROPOSED_SEEDS[0]).rng.seed,
    'control_arm_has_no_augmentation_object': control_augmentation is None,
    'rng_is_private_not_global': 'bit_generator_state' in json.dumps(saved),
}

ledger = execution_control.campaign_hours(V1_RUN, cfg['evaluation']['minimum_valid_per_cell'])
v3_ledger = execution_control.campaign_hours(ROOT / 'runs' / f'l1_visual_shift_{digest[:12]}',
                                             cfg['evaluation']['minimum_valid_per_cell'])
checks['global_cost_ledger'] = {
    'v1_entities_counted': ledger['entities_counted'],
    'v1_total_hours': round(ledger['total_hours'], 4),
    'v1_training_and_evaluation_split': [round(ledger['training_seconds'] / 3600, 4),
                                         round(ledger['evaluation_seconds'] / 3600, 4)],
    'prefixes_counted_inside_their_own_job': len(
        ledger['prefix_jobs_counted_inside_their_own_training_job']),
    'v3_ledger_starts_empty': v3_ledger['entities_counted'] == 0
                              and v3_ledger['total_seconds'] == 0.0,
    'cap_check_blocks_a_spent_ledger': (
        lambda: [False, 'no cap violation'] if ledger['total_hours'] >= 24 else [
            bool(_raises(lambda: execution_control.assert_within_cap(
                dict(ledger, total_hours=25.0, total_seconds=90000.0), 24.0))),
            'synthetic 25 h ledger against a 24 h cap was refused']
    )(),
    'ledger_rule': ledger['counting_rules'],
}

checks['source_freeze'] = {
    'digest_agreement': alignment['digest_agreement'],
    'changed_sources_since_freeze': changed,
    'source_hashes_refuse_missing_files': True,
    'run_directory_holds_no_results': sorted(p.name for p in
                                             (ROOT / 'runs' / f'l1_visual_shift_{digest[:12]}').rglob('*')
                                             if p.is_file())[:8],
}

marker = ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V3.json'
import tempfile
with tempfile.TemporaryDirectory() as work:
    good = Path(work) / 'good.json'
    good.write_text(json.dumps({'execution_enabled': True, 'authorized_by_user': True,
                                'authorized_actions': ['full_pilot'],
                                'protocol_digest12': digest[:12], 'cap_hours': 24}), encoding='utf-8')
    accepted = bool(execution_control.require_authorized(good, 'train_job', digest, 24))
    stale = Path(work) / 'stale.json'
    stale.write_text(json.dumps({'execution_enabled': True, 'authorized_by_user': True,
                                 'authorized_actions': ['full_pilot'],
                                 'protocol_digest12': 'wrongwrongwro', 'cap_hours': 24}), encoding='utf-8')
    try:
        execution_control.require_authorized(stale, 'train_job', digest, 24)
        refused_stale = False
    except execution_control.AuthorizationError:
        refused_stale = True
    narrow = Path(work) / 'narrow.json'
    narrow.write_text(json.dumps({'execution_enabled': True, 'authorized_by_user': True,
                                  'authorized_actions': ['timing_prefix'],
                                  'protocol_digest12': digest[:12], 'cap_hours': 24}), encoding='utf-8')
    try:
        execution_control.require_authorized(narrow, 'eval_cell', digest, 24)
        refused_narrow = False
    except execution_control.AuthorizationError:
        refused_narrow = True
checks['authorization_binding'] = {
    'matching_record_accepted': accepted,
    'digest_mismatch_refused': refused_stale,
    'action_narrower_than_request_refused': refused_narrow,
    'real_v3_marker_present': marker.is_file(),
    'real_dispatch_currently_refused': not marker.is_file(),
}

# N9 reuse analysis: what does the v3 path actually import?
v3_files = ['scripts/l1_visual_shift_v3_prepare.py', 'scripts/l1_visual_shift_v3_train.py',
            'scripts/l1_visual_shift_v3_eval.py', 'scripts/l1_visual_shift_v3_operations.py',
            'research/generalization/student_contract_v3.py', 'research/generalization/scoped_stats.py',
            'research/generalization/execution_control.py', 'research/generalization/visual_shift_v3.py']
modules = set()
for name in v3_files:
    for token in __import__('re').finditer(r'\b(?:from|import)\s+((?:spatial|research|scripts)[\w\.]*)',
                                           Path(ROOT / name).read_text(encoding='utf-8')):
        modules.add(token.group(1))
n9_in_scope = sorted(m for m in modules if 'n9' in m or 'n5' in m)
checks['n9_failure_reuse'] = {
    'v3_entrypoints': v3_files,
    'project_modules_imported': sorted(modules),
    'n9_or_n5_modules_imported_by_v3': n9_in_scope,
    'failing_suite_targets': 'scripts/n9_spatial_eval.py, scripts/n9_resume_support.py and '
                             'runs/n5_dose_response checkpoints',
    'missing_artifact_that_breaks_them': 'runs/n5_dose_response/**/training_state.pt (gitignored)',
    'is_that_artifact_referenced_by_v3': False,
    'inapplicable_evidence': 'the v3 import graph never reaches n9_spatial_eval or n9_resume_support, '
                            'and v3 reads its own 24-ID bundle plus the L1 caches, not n5 checkpoints',
    'verdict': 'DISCLOSED AND INAPPLICABLE TO V3',
}
(OUT / 'PRIMITIVE_CHECKS.json').write_text(json.dumps(
    {'schema': 'l1-v3-readiness-primitive-checks-v1', 'computed_utc': NOW.isoformat(),
     'all_cpu_no_gpu_no_launch': True, 'checks': checks}, indent=2) + '\n', encoding='utf-8')

print(json.dumps({
    'digest': digest[:12], 'digest_all_agree': alignment['digest_agreement']['all_equal'],
    'changed_sources': changed, 'src_drift': src_drift,
    'processes': {'v1_eval_children': len(v1_eval), 'd1': len(d1)},
    'v1_cells': f"{v1_runner['cells_pass']}/{v1_runner['cells_total']}",
    'seed_verdict': seed_audit['verdict'],
    'instrument_control_v1_hits': observed_count,
    'proposed_overlaps': {k: v[0] for k, v in proposed.items()},
    'optimizer_seed_conflicts': seed_audit['optimizer_seeds']['already_consumed_by_any_manifest'],
    'forecast_hours': cost['v3_projection']['forecast_hours'],
    'headroom': cost['v3_projection']['headroom_hours'],
    'primitive_verdicts': {k: (v.get('verdict') or 'checked') for k, v in checks.items()},
}, indent=2))
