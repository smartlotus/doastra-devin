"""V3 prefix preflight — verify identity, reconcile arithmetic, price the prefix.

Prepares the charged 100-update C/T prefixes for `l1-visual-shift-pilot-v3` but launches nothing: the
authorization gate is empty, so execution is out of scope for this pass. Writes a template
authorization beside the gate path (never at it) and records exactly which prefix checks can only be
settled on device.

`PREFIX_ACCEPTANCE.json` is deliberately NOT created here. Its required fields are specified so that
whoever runs the prefix fills it from real receipts; pre-creating it would leave a receipt-shaped file
with no evidence behind it.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
if OUT.exists() and any(OUT.iterdir()):
    raise SystemExit(f'refusing to write into a non-empty directory: {OUT}')
OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from research.generalization import execution_control, visual_shift_v3 as v3  # noqa: E402

V1_RUN = ROOT / 'runs/l1_visual_shift_bba838ac665e'
V3_DIR_NAME = None
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))

cfg = v3.load_config(ROOT / 'configs/generalization/l1_visual_shift_v3.json')
digest = v3.protocol_digest(cfg)
V3_DIR_NAME = f'l1_visual_shift_{digest[:12]}'
v3_dir = ROOT / 'runs' / V3_DIR_NAME

# --- V1 record arithmetic, reconciled with the planner's statement --------------------------------
gates = [read(path) for path in sorted(V1_RUN.glob('eval_*/gate.json'))]
totals = {'cells': len(gates),
          'pass': sum(1 for g in gates if g.get('verdict') == 'PASS'),
          'expected': sum(int(g.get('expected') or 0) for g in gates),
          'observed': sum(int(g.get('observed') or 0) for g in gates),
          'valid': sum(int(g.get('valid') or 0) for g in gates),
          'successes': sum(int(g.get('successes') or 0) for g in gates),
          'record_verification_errors': sum(len(g.get('errors') or []) for g in gates),
          'unexpected_records': sum(len(g.get('unexpected') or []) for g in gates),
          'excluded_initial_success_resets': sum(len(g.get('excluded_reset_seeds') or [])
                                                 for g in gates)}
reconciliation = {
    'observed_equals_expected': totals['observed'] == totals['expected'],
    'expected_is_the_frozen_matrix': totals['expected'] == 3000,
    'valid_plus_excluded_equals_observed': (totals['valid'] + totals['excluded_initial_success_resets']
                                            == totals['observed']),
    'planner_claim_30_pass_3000_observed_confirmed': (totals['pass'] == 30
                                                      and totals['observed'] == 3000),
    'note': ('the planner reported 3000 observed episodes and this audit earlier reported 2980 valid; '
             'both are correct and different quantities — 3000 attempted resets, of which 20 already '
             'satisfied the predicate at reset time and are excluded, leaving 2980 valid'),
}

# --- V3 emptiness and identity ---------------------------------------------------------------------
v3_files = sorted(str(path.relative_to(v3_dir)) for path in v3_dir.rglob('*') if path.is_file())
supplement = ROOT / 'reports/l1_visual_shift_v3_source_snapshot_20260928T152742Z'
verification = read(supplement / 'SOURCE_SNAPSHOT_VERIFICATION.json')
recompute = read(supplement / 'SOURCE_SNAPSHOT_IDENTITY_RECOMPUTE.json')

# --- prefix pricing --------------------------------------------------------------------------------
ledger = execution_control.campaign_hours(V1_RUN, cfg['evaluation']['minimum_valid_per_cell'])
train = {name: value for name, value in ledger['per_entity'].items() if name.startswith('train_')}
mean_job = {arm: sum(v for k, v in train.items() if k.startswith(f'train_{arm.lower()}_')) / 3
            for arm in ('C', 'T')}
cells = {name: value for name, value in ledger['per_entity'].items() if name.startswith('eval_')}
mean_cell = {arm: sum(v for k, v in cells.items() if k.startswith(f'eval_{arm.lower()}_')) / 15
             for arm in ('C', 'T')}
checkpoints_per_full_job = 1 + cfg['training']['updates'] // cfg['training']['checkpoint_every']
overhead = cfg['timing']['checkpoint_overhead_seconds']
per_update = {arm: (value - overhead * checkpoints_per_full_job) / cfg['training']['updates']
              for arm, value in mean_job.items()}
prefix_est = {arm: per_update[arm] * v3.PREFIX_STEP + overhead * 2 for arm in ('C', 'T')}
sub_full = (3 * mean_job['C'] + 3 * mean_job['T'] + 15 * mean_cell['C'] + 15 * mean_cell['T'])
cap = cfg['budget']['total_active_hours_cap']

cost = {
    'schema': 'l1-v3-prefix-cost-forecast-v1',
    'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'basis': 'completed v1 receipts for the same recipe, model size and update count. v1 ran under the '
             'defective contract, so these bound the OLD pipeline; the corrected path adds one '
             'elementwise pass per micro-batch and has no device measurement yet',
    'v1_final_ledger': {'entities': ledger['entities_counted'], 'total_hours': round(ledger['total_hours'], 4),
                        'training_hours': round(ledger['training_seconds'] / 3600, 4),
                        'evaluation_hours': round(ledger['evaluation_seconds'] / 3600, 4),
                        'prefix_jobs_counted_inside_their_own_job': len(
                            ledger['prefix_jobs_counted_inside_their_own_training_job'])},
    'v1_means': {'training_seconds_per_job': {a: round(v, 1) for a, v in mean_job.items()},
                 'evaluation_seconds_per_cell': {a: round(v, 1) for a, v in mean_cell.items()},
                 'cells_per_arm_used': 15},
    'prefix_estimate': {
        'assumed_seconds_per_checkpoint': overhead,
        'checkpoints_in_a_full_job': checkpoints_per_full_job,
        'derived_seconds_per_update': {a: round(v, 4) for a, v in per_update.items()},
        'estimated_prefix_wall_seconds_per_job': {a: round(v, 1) for a, v in prefix_est.items()},
        'estimated_two_prefix_hours': round(sum(prefix_est.values()) / 3600.0, 4),
        'excludes': 'python import, lerobot/torch load, backbone verification, CachedDataset hash '
                    'verification and process teardown, which dominate a 100-update job and are NOT '
                    'derivable from v1 receipts',
        'quality': 'ORDER-OF-MAGNITUDE ONLY. The prefix exists precisely to replace this estimate with '
                   'a measurement; do not quote the number as a forecast',
    },
    'full_pilot_projection': {
        'formula': '1.25 * (3*T_C + 3*T_T + 15*cell_C + 15*cell_T)',
        'hours': round(1.25 * sub_full / 3600.0, 4), 'cap_hours': cap,
        'headroom_hours': round(cap - 1.25 * sub_full / 3600.0, 4),
        'fits': 1.25 * sub_full / 3600.0 <= cap,
        'prefix_is_paid_from_the_same_cap': True,
        'caveat': 'built from defective-pipeline timings; must be re-issued from the measured prefix',
    },
}

# --- what the prefix can and cannot settle ----------------------------------------------------------
checks = [
    {'check': 'real corrected preprocessing on device with ACT tensor shapes',
     'settleable_only_on_device': True, 'prepared_evidence': 'CPU fixture proved the order and the '
     'single application; the real ACTModel input contract is unexercised'},
    {'check': 'finite loss and gradients', 'settleable_only_on_device': True,
     'prepared_evidence': 'update() raises FloatingPointError on a non-finite loss and clip_grad_norm_'
                          'uses error_if_nonfinite=True, verified by unit tests with a stub'},
    {'check': 'full-state checkpoint, pause and resume plus augmentation RNG',
     'settleable_only_on_device': True,
     'prepared_evidence': 'state/restore round-trip proven on CPU; the in-new-run boundary has never '
                          'run'},
    {'check': 'C/T initialisation equality and matched sample indices',
     'settleable_only_on_device': True,
     'prepared_evidence': 'both arms use recipe seed = optimizer_seed through seed_all, and the sample '
                          'stream seed is seed+10000, so equality is expected; only receipts prove it'},
    {'check': 'measured throughput and a refreshed forecast', 'settleable_only_on_device': True,
     'prepared_evidence': 'estimates above are defective-pipeline bounds'},
    {'check': 'digest, freeze, archive and identity reproducibility', 'settleable_only_on_device': False,
     'prepared_evidence': 'verified in this pass and in the source supplement'},
]

preflight = {
    'schema': 'l1-v3-prefix-preflight-v1',
    'task_id': 'L1-P01-prefix-preflight',
    'directed_by': 'plans/20260929_CURRENT_PROJECT_STATUS.md',
    'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'identity': {
        'protocol': v3.PROTOCOL, 'digest': digest, 'digest12': digest[:12],
        'recomputed_this_pass': True,
        'matches_source_supplement': verification['identity_still_retained']['expected12'] == digest[:12]
                                     and recompute['identical'],
        'archive_verification': verification['verdict'],
        'identity_recompute_verdict': recompute['verdict'],
        'v3_run_directory': f'runs/{V3_DIR_NAME}',
        'v3_files_present': v3_files,
        'v3_contains_no_results': not any('checkpoints' in f or 'terminal' in f or 'gate' in f
                                          or 'elapsed' in f for f in v3_files),
    },
    'v1_record_state': {'totals': totals, 'reconciliation': reconciliation,
                        'disposition': 'P-RETIRE for the efficacy claim; retained as engineering and '
                                       'historical evidence. Completing 30/30 does not repair the '
                                       'contract mismatch'},
    'gpu_ownership_now': execution_control.gpu_ownership(),
    'control_markers': {'STOP_present': (ROOT / 'STOP').exists(),
                        'campaign_lock_present': (ROOT / '.runtime/campaign.lock').exists(),
                        'note': 'the D1 executor was on the GPU 20 minutes ago and is not now; state '
                                'fluctuates, so re-read immediately before launching'},
    'authorization_gate': {
        'path': 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V3.json',
        'present': (ROOT / 'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V3.json').is_file(),
        'required_fields': {
            'execution_enabled': True, 'authorized_by_user': True,
            'authorized_actions': ['timing_prefix'], 'protocol_digest12': digest[:12],
            'cap_hours': cap,
            'user_instruction': 'the user\'s own words, recorded verbatim with a date'},
        'enforced_by': 'research/generalization/execution_control.py::require_authorized',
        'template_written_to': 'LAUNCH_AUTHORIZATION_V3.TEMPLATE.json in this directory',
        'template_is_not_an_authorization': 'it is not at the gate path and the gate never reads it',
    },
    'prefix_checks': checks,
    'command': 'Prefix_L1_VisualShift_V3.bat    (or: python -B '
               'scripts/l1_visual_shift_v3_operations.py --start --prefix-only)',
    'scope_limits': [
        'a timing_prefix grant does not extend to full_pilot',
        'the schedule denominator stays 5000; 100 updates are a prefix of the scientific jobs',
        'no efficacy interpretation from prefix loss',
        'no original V1 weight or result enters the V3 paired analysis',
        'do not preempt or control CubePlace',
    ],
    'prefix_acceptance_required_fields': {
        'why_not_pre_created': 'a receipt must be filled from real run evidence, not created empty',
        'fields': ['schema', 'protocol_digest', 'arm and optimizer_seed per prefix', 'run paths',
                   'updates recorded (must be 100) and total_updates (must remain 5000)',
                   'prefix_state (step, checkpoint, elapsed)',
                   'resume_probe verdict (weights identical, parameters changed, batch hash equal)',
                   'augmentation RNG identity for T and its absence for C',
                   'C/T initial parameter digest equality and matched sample-index hashes',
                   'finite-loss and gradient-norm ranges observed',
                   'measured seconds per update for both arms',
                   'refreshed full-pilot forecast derived from those measured values',
                   'ledger hours consumed by the prefixes',
                   'real-path limitations still untested'],
    },
}
(OUT / 'PREFIX_PREFLIGHT.json').write_text(json.dumps(preflight, indent=2) + '\n', encoding='utf-8')
(OUT / 'COST_FORECAST.json').write_text(json.dumps(cost, indent=2) + '\n', encoding='utf-8')

template = dict(preflight['authorization_gate']['required_fields'])
template['schema'] = 'l1-visual-shift-launch-authorization-v3-TEMPLATE'
template['instruction'] = ('the operator copies this file to '
                           'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V3.json AFTER the user has '
                           'issued the instruction, replaces user_instruction with the user\'s own '
                           'words, and sets authorized_by_user true only because the user said so')
template['user_instruction'] = '<RECORD THE USER\'S OWN WORDS HERE>'
template['authorized_at'] = '<DATE THE INSTRUCTION WAS GIVEN>'
(OUT / 'LAUNCH_AUTHORIZATION_V3.TEMPLATE.json').write_text(json.dumps(template, indent=2) + '\n',
                                                           encoding='utf-8')

print(json.dumps({'digest': digest[:12], 'identity_matches_supplement': preflight['identity']['matches_source_supplement'],
                  'v3_has_no_results': preflight['identity']['v3_contains_no_results'],
                  'v1_totals': {k: totals[k] for k in ('cells', 'pass', 'observed', 'valid', 'successes')},
                  'reconciliation_all_true': all(v for k, v in reconciliation.items() if k != 'note'),
                  'gpu': preflight['gpu_ownership_now']['state'],
                  'full_pilot_hours': cost['full_pilot_projection']['hours'],
                  'prefix_two_job_hours': cost['prefix_estimate']['estimated_two_prefix_hours'],
                  'gate_present': preflight['authorization_gate']['present']}, indent=2))
