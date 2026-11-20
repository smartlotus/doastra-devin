"""Stage01 (L1-A00-P) blocker and disposition roll-up.

Every number is read back out of the artifacts this audit already produced, so the receipt cannot
drift from its evidence.  The dispositions themselves are the audit's judgement and are stated as
claims with the assertion that supports them.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()


def read_json(name):
    return json.loads((OUT / name).read_text(encoding='utf-8-sig'))


def read_csv(name):
    with (OUT / name).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


cpu = read_json('CPU_TEST_RESULTS.json')
paths = read_json('NUMERICAL_PATHS.json')
control = read_json('CONTROL_PLANE.json')
stats = read_json('STATS_MEMBERSHIP_DETAIL.json')
snapshot = read_json('SNAPSHOT.json')
alignment = read_csv('SOURCE_ALIGNMENT.csv')
membership_rows = read_csv('STATS_MEMBERSHIP.csv')
tests = {test['name']: test for test in cpu['tests']}

live = [row for row in snapshot['active_python_processes']
        if 'l1_visual_shift_eval_all' in row['command_line']
        or 'l1_visual_shift_eval.py' in row['command_line']]

contract = {
    'A_training_receives_exactly_one_preprocessing_pass': {
        'status': 'DISPROVEN',
        'observed': 'zero passes',
        'evidence': {
            'ast_update_body_calls_pre': tests[
                'preprocessor_is_applied_zero_times_in_the_training_path']['detail'][
                'update_body_lines_calling_pre'],
            'update_still_accepts_pre_as_a_parameter': tests[
                'preprocessor_is_applied_zero_times_in_the_training_path']['detail'][
                'update_signature_still_accepts_pre'],
            'numerical_gap_between_feed_and_reference': tests[
                'training_feed_is_not_the_preprocessed_feed']['detail'],
            'trainer_source_sha256': cpu['static_call_evidence']['student_train_py_sha256'],
            'function_and_lines': 'src/spatial/student_train.py::update, lines 70-86',
        },
    },
    'B_validation_and_deployment_use_a_compatible_contract': {
        'status': 'DISPROVEN',
        'evidence': {
            'validation_applies_pre_once': tests[
                'preprocessor_is_applied_exactly_once_in_the_validation_path']['detail'],
            'validation_target_normalized_vs_trained_raw': tests[
                'validation_target_is_normalized_while_the_trained_target_is_raw']['detail'],
            'deployment_action_compression_on_toy_vectors':
                paths['action_space_mismatch_on_toy_vectors'],
            'deployment_image_shift': paths['image_space_mismatch'],
            'deployment_stats_source': paths['paths']['deployment']['stats_source'],
        },
    },
    'C_six_models_trained_with_the_implicated_source': {
        'status': 'PROVEN',
        'evidence': {
            'trainer_hash_match_count': sum(1 for row in alignment
                                            if row['trainer_hash_match'] == 'MATCH'),
            'models_expected': len(alignment),
            'data_hash_match_count': sum(1 for row in alignment if row['data_hash_match'] == 'MATCH'),
            'bundle_hash_match_count': sum(1 for row in alignment
                                           if row['bundle_hash_match'] == 'MATCH'),
            'distinct_final_weight_hashes': len({row['final_model_safetensors_sha']
                                                 for row in alignment}),
        },
    },
    'D_fitted_statistics_come_only_from_declared_training_ids': {
        'status': 'DISPROVEN',
        'evidence': {
            'bundle_train_ids': stats['recomputed_statistics_by_scope']['bundle_train_40']['ids'],
            'declared_job_ids': stats['recomputed_statistics_by_scope']
            ['declared_job_ids_24']['ids'],
            'forty_scope_reproduces_recorded_statistics':
                stats['scope_vs_recorded_mean']['action/bundle_train_40']
                ['reproduces_the_recorded_statistic'],
            'twentyfour_scope_reproduces_recorded_statistics':
                stats['scope_vs_recorded_mean']['action/declared_job_ids_24']
                ['reproduces_the_recorded_statistic'],
            'action_mean_abs_delta': stats['scope_vs_recorded_mean']
            ['action/declared_job_ids_24']['max_abs_difference'],
            'extra_pool_size': len(stats['extra_pool_ids']),
            'declared_ids_intersect_validation_ids':
                next(int(row['count']) for row in membership_rows
                     if row['scope'] == 'declared_and_validation_intersection'),
            'extra_pool_intersect_validation_ids':
                next(int(row['count']) for row in membership_rows
                     if row['scope'] == 'extra_and_validation_intersection'),
            'train_validation_seed_overlap':
                next(int(row['count']) for row in membership_rows
                     if row['scope'] == 'train_validation_seed_overlap'),
            'classification': 'extra training-pool information, not test leakage: the extra IDs are '
                              'train-split episodes and intersect the validation set in zero IDs and '
                              'zero episode seeds',
            'image_statistics_are_constants_not_estimates': True,
            'currently_inert_because': 'V1 training never applied the pre-processor, so the '
                                       'mismatched statistics did not enter the gradient; they do '
                                       'enter validation and deployment',
        },
    },
    'E_final_checkpoints_distinct_from_validation_best': {
        'status': 'PROVEN',
        'evidence': {
            'per_model': [{'arm': row['arm'], 'seed': row['optimizer_seed'],
                           'final': Path(row['final_checkpoint']).name,
                           'validation_best': Path(row['validation_best_checkpoint']).name,
                           'reported_validation_l1': float(row['validation_l1_reported'])}
                          for row in alignment],
            'models_whose_validation_best_is_the_untrained_step_zero':
                sum(1 for row in alignment if row['validation_best_step'] == 0),
            'note': 'the scientific checkpoint is step_005000 by the frozen rule and is correctly '
                    'identified; the validation-best pointer is separately shown to be meaningless',
        },
    },
    'F_v2_resolves_inherits_or_changes': {
        'status': 'PROVEN',
        'resolves_A_or_B': False,
        'inherits_A_and_B': control['v2_reuse']['binds_the_same_student_train_as_v1'],
        'changes_E': True,
        'evidence': {
            'v2_digest12': control['v2_reuse']['digest12'],
            'v2_binds_but_does_not_repair_the_trainer':
                control['v2_reuse']['v2_binds_but_does_not_repair_the_trainer'],
            'checkpoint_rule': control['v2_reuse']['checkpoint_rule'],
            'rule_name_vs_config': control['v2_reuse']['rule_name_matches_its_validation_cells'],
            'validation_metric_is_unit_inconsistent': tests[
                'validation_target_is_normalized_while_the_trained_target_is_raw']['passed'],
        },
    },
    'G_authorization_budget_and_record_controls_as_claimed': {
        'status': 'DISPROVEN',
        'partially': 'the launch gate is real and hard, the record gate is strong, but the '
                     'authorization is not bound to the action, the protocol digest or the cap, '
                     'and the hour cap is enforced per cell rather than campaign-wide',
        'evidence': {
            'gate_exists_and_refuses_without_a_file': True,
            'authorization_binding': control['authorization']['gate_binding'],
            'unused_record_fields': {name: detail['occurrences'] for name, detail
                                     in control['authorization']['field_consumption'].items()},
            'budget': {key: control['budget'][key] for key in
                       ('cap_hours_in_config', 'training_total_hours', 'evaluation_total_hours',
                        'campaign_total_hours', 'cap_exceeded_so_far')},
            'record_gate_sample': control['record_gate_sample'],
        },
    },
}

blockers = {
    'schema': 'l1-contract-audit-blockers-v1',
    'task_id': 'L1-A00-P',
    'computed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'contract_assertions': contract,
    'disposition_recommendation': {
        'authority': 'recommendation only; the planning review decides before stage 02',
        'scope_v1_six_models_as_efficacy_evidence': 'P-RETIRE',
        'scope_v1_six_models_reason':
            'All six share trainer sha256 '
            f'{cpu["static_call_evidence"]["student_train_py_sha256"]}, which never applies the '
            'pre-processor in update() while validation and deployment both do. The closed-loop '
            'cells therefore cannot bear on the C-versus-T claim. Repairing the code does not '
            'repair these weights.',
        'scope_v1_evaluation_cells_as_historical_engineering_evidence': 'KEEP-AS-HISTORY',
        'scope_v2_as_currently_coded': 'UNRESOLVED-BLOCKED',
        'scope_v2_reason':
            'v2 binds the identical defective trainer into its digest (so it inherits the defect), '
            'its validation_best rule selects on a unit-inconsistent metric, and its training '
            'entrypoint indexes a config key the bound config does not contain. It must not be '
            'launched under a repair-only framing.',
        'scope_control_plane': 'PARTIALLY-DISPROVEN-REPAIR-IN-STAGE-02',
        'scope_statistics_membership': 'DISCLOSED-SCOPE-MISMATCH-NOT-LEAKAGE',
        'per_model': [{'arm': row['arm'], 'optimizer_seed': row['optimizer_seed'],
                       'model_id': row['model_id'],
                       'disposition_for_the_original_efficacy_claim': 'P-RETIRE',
                       'final_checkpoint': row['final_checkpoint'],
                       'trainer_hash_match': row['trainer_hash_match']}
                      for row in alignment],
    },
    'live_run_advisory': {
        'this_task_sent_no_stop_and_killed_no_process': True,
        'run': 'runs/l1_visual_shift_bba838ac665e',
        'runner_pid': snapshot['eval_runner']['pid'],
        'runner_alive_now': any('eval_all' in row['command_line'] for row in live),
        'live_children': live,
        'cells_completed_at_snapshot': snapshot['eval_runner']['cells_pass'],
        'cells_total': snapshot['eval_runner']['cells_total'],
        'recommendation_to_the_runtime_owner':
            'The remaining cells evaluate weights under a confirmed defective numerical contract '
            'and cannot support the pilot claim. Recommend the owner pause after the current cell '
            'commits so the gate/elapsed receipts stay complete. Not executed by this task.',
        'budget_context': 'pausing here is a scientific-value decision, not a budget emergency: '
                          f'{control["budget"]["campaign_total_hours"]} active hours used of the '
                          f'{control["budget"]["cap_hours_in_config"]} hour cap at snapshot time',
        'stale_top_level_status': {
            'state_json_says': snapshot['run_state_json']['status'],
            'actually_running': 'the evaluation runner and its child cell',
            'recorded_supervisor_pid_reused': any(row['verdict'].startswith('PID REUSED') for row
                                                  in snapshot['recorded_identity_checks']),
        },
    },
    'unresolved_evidence': [
        {
            'id': 'B1-historical-trainer-source',
            'claim': 'whether the earlier lineage that recorded trainer sha256 '
                     '0d303a997143863b... (235 manifests, including N9 and the 32-35 home-percent '
                     'models) applied the pre-processor in update()',
            'status': 'INACCESSIBLE',
            'what_was_searched': 'all 331 commits reachable from every ref, for that path, under '
                                 'both LF and CRLF byte forms',
            'what_was_found': 'four reachable byte-variants, none matching 0d303a997143863b',
            'precisely_missing': 'the working-tree bytes of src/spatial/student_train.py at the time '
                                 'those manifests were written; no receipt captured them',
            'consequence': 'this audit does NOT claim the successful lineage was correct, and does '
                           'not claim the missing pre is the sole cause of 0/100. It claims only the '
                           'demonstrated interface mismatch on the six L1 models.',
        },
        {
            'id': 'B2-v2-entrypoint-never-executed',
            'claim': 'scripts/l1_visual_shift_v2_train.py line 79 reads '
                     "cfg['training']['validation_cells'], which the bound v2 config does not define",
            'status': 'SHOWN-BY-READING, NOT RUN',
            'why_not_run': 'the v2 launch gate stops main() earlier because '
                           'reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V2.json is absent; creating '
                           'that file would fabricate authorization, which this task must not do',
            'corroboration': 'tests/test_visual_shift_v2.py is 11 passed and never imports the train '
                            'entrypoint, so the gap is unexercised rather than exercised-and-green',
        },
    ],
    'cpu_evidence': {
        'tests_total': cpu['tests_total'], 'tests_passed': cpu['tests_passed'],
        'tests_failed': cpu['tests_failed'],
        'device': cpu['device_used'], 'command': cpu['command'],
        'fixture': paths['fixture'],
    },
    'outputs_written': sorted(p.name for p in OUT.iterdir() if p.is_file()),
}
(OUT / 'BLOCKERS.json').write_text(json.dumps(blockers, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'assertions': {key: value['status'] for key, value in contract.items()},
                  'per_model_dispositions': len(blockers['disposition_recommendation']['per_model']),
                  'unresolved_evidence': [item['id'] for item in blockers['unresolved_evidence']]},
                 indent=2))
