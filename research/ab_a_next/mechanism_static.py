"""Outcome-independent compact audit with explicit raw-journal coverage gaps."""
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


SEMANTICS = {
    'H6': 'Execute six aligned lanes before the next active query',
    'H1': 'Query current observation and execute fresh lane zero each control',
    'TE': 'Query each control; exponentially weight legal aligned lanes with coefficient 0.01',
    'RDE': 'Query a sampled historical observation and execute its current aligned lane',
    'PACE': 'Calibrated motion boundary chooses the next query',
    'H6_shadow': 'H6 active execution with discarded shadow queries',
}


def vector_metrics(previous, old, new):
    def vector(target):
        delta = [target[index]-previous[index] for index in (0, 1)]
        length = math.hypot(*delta)
        return length, math.degrees(math.atan2(delta[1], delta[0])) if length else None, delta
    old_length, old_direction, old_delta = vector(old)
    new_length, new_direction, new_delta = vector(new)
    angle = None
    if old_length and new_length:
        cosine = sum(a*b for a, b in zip(old_delta, new_delta))/(old_length*new_length)
        angle = math.degrees(math.acos(max(-1., min(1., cosine))))
    return dict(old_target_norm_m=math.hypot(*old), new_target_norm_m=math.hypot(*new),
        old_increment_norm_m=old_length, new_increment_norm_m=new_length,
        old_direction_deg=old_direction, new_direction_deg=new_direction,
        old_new_direction_angle_deg=angle, old_new_target_difference_m=math.dist(old, new))


def build(project, task):
    output = task/'reports/ab_a_next/mechanism_audit_003'
    if output.exists():
        raise FileExistsError('Preserve the prior compact mechanism audit')
    old = project/'.runtime/ab_a_native_env'
    cloud = project/'.runtime/ab_a_cloud'
    lock = json.loads((task/'reports/ab_a_next/evidence_lock/VERIFICATION.json').read_bytes())
    novelty = json.loads((task/'reports/ab_a_next/novelty/VERIFICATION.json').read_bytes())
    if lock['status'] != 'EVIDENCE_LOCKED' or novelty['status'] != 'NOVELTY_REVIEWED':
        raise ValueError('Finish evidence and direct-prior review before mechanism analysis')
    sources = []
    def read(path):
        body = path.read_bytes()
        sources.append(dict(path=path.relative_to(project).as_posix(), bytes=len(body),
                            sha256=hashlib.sha256(body).hexdigest()))
        return json.loads(body)
    archive_lock = read(task/'reports/ab_a_next/evidence_lock/ARCHIVE_HASHES.json')
    archives = {row['run_id']: row for row in archive_lock['archives']}
    selected = {}
    for index in (1, 2):
        value = read(old/f'reports/ab_a/A03/MOTION_SCALE_AUDIT_{index:03}.json')
        for archived in value.get('result', value)['archive_results']:
            for pair in archived['discordant_pairs']:
                selected[pair['root_id'], pair['head']] = pair
    records = []
    for index in range(1, 5):
        accepted = read(cloud/f'ab_a_a03_mechanism_20261111_{index:03}/ci_publisher/ACCEPTANCE.json')
        result, archive = accepted['result'], archives[accepted['result']['run_id']]
        members = {row['name']: row for row in archive['files']}
        for row in result['episodes']:
            member = f"TRACE_{row['unit_id']}.jsonl.gz"
            record = dict(cohort='A03', root_id=row['root_id'], head_id=row['head'], unit_id=row['unit_id'],
                cut_phase='NATURAL_RESET', control_index=0, arm=row['arm'], arm_semantics=SEMANTICS[row['arm']],
                outcome=row['status'], episode_controls=row.get('controls'), policy_queries=row.get('policy_queries'),
                shadow_queries=row.get('shadow_queries'), forced_choices=(row.get('component_events') or {}).get('forced'),
                envelope_violation=int(row.get('termination_reason') == 'SELECTED_ACTION_OUTSIDE_ENVELOPE'),
                initial_success_exclusion=int(row.get('termination_reason') == 'ORIGINAL_NATIVE_INITIAL_SUCCESS'),
                termination_reason=row.get('termination_reason'),
                query_interval_controls=6 if row['arm'] in ('H6', 'H6_shadow') else (None if row['arm'] == 'PACE' else 1),
                source_contract=result['contract_id'], archive_file_id=archive['uploaded']['file_id'],
                archive_sha256=archive['uploaded']['sha256'], member_name=member,
                member_sha256=members.get(member, {}).get('sha256'), row_selection='ALL_FROZEN_EPISODES',
                metric_selection='NO_LOCAL_RAW_JOURNAL',
                slot_missingness_reason='',
                unavailable_metrics_reason='Full trajectory metrics require cloud-only outcome-independent journal audit')
            pair = selected.get((row['root_id'], row['head']))
            if pair is not None:
                behavior = pair['arms'][row['arm']]
                record.update(metric_selection='POST_HOC_ONLY',
                    late_target_range_x_m=behavior.get('final_window_xy_range_m', [None, None])[0],
                    late_target_range_y_m=behavior.get('final_window_xy_range_m', [None, None])[1],
                    increment_rms_m=behavior.get('rms_xy_step_m'), truth_last_distance_m=behavior.get('last_distance'),
                    truth_last_yaw_deg=behavior.get('last_diagnostic_yaw'))
                if row['arm'] in ('H6', 'H1'):
                    divergence = pair['first_executed_action_divergence']
                    record['first_divergence_control'] = divergence['control']
                    record['first_divergence_scope'] = 'H6_VS_H1_POST_HOC_PAIR'
                    record['first_divergence_selection'] = 'POST_HOC_ONLY'
                    record.update(vector_metrics(divergence['previous_executed_xy'],
                        divergence['h6']['action'], divergence['h1']['action']))
            records.append(record)
    accepted = read(old/'reports/ab_a/A04/FORMAL_ACCEPTANCE_002.json')
    frozen = read(cloud/'ab_a_a04_pair_20261111_002/FREEZE.json')['spec']
    prior_audit = read(old/'reports/ab_a/A04/A04_ARCHIVE_JOURNAL_AUDIT_001.json')
    by_cut = {row['cut_id']: row for row in prior_audit['discordant_pairs']}
    missing_parents = {row['slot']['cut_id']: row['parent_first_success_control'] for row in prior_audit['missing_cuts']}
    rows = accepted['result']['pair_labels']['rows']
    fields = accepted['result']['pair_labels']['feature_fields']
    roots = {root['root_id']: root for root in frozen['roots']}
    archive = archives[frozen['run_id']]
    phase_vectors = defaultdict(list)
    for row in rows:
        slot = row['slot']
        reason = ';'.join(row['missing_reasons'])
        record = dict(cohort='A04', root_id=slot['root_id'], head_id=slot['head'], unit_id=slot['cut_id'],
            cut_phase=f"CONTROL_{slot['control']}", control_index=slot['control'], arm='CONTINUE_VS_REPLACE_FIRST_ACTION',
            arm_semantics='One initial old/new action followed by common reference queries at cut+1,cut+7,...',
            outcome='KNOWN_PAIR' if row['label'] is not None else 'PARENT_SUCCESS_CUT_UNAVAILABLE', label=row['label'],
            parent_success_cut_unavailable=int(slot['cut_id'] in missing_parents),
            parent_first_success_control=missing_parents.get(slot['cut_id']),
            paired_branch_controls=sum(branch.get('completed_controls', 0) for branch in row['branches'].values()),
            continue_controls=row['branches']['continue'].get('completed_controls'),
            replace_controls=row['branches']['replace'].get('completed_controls'),
            envelope_violation=sum(branch.get('reason') == 'SELECTED_ACTION_OUTSIDE_ENVELOPE' for branch in row['branches'].values()),
            termination_reason=' / '.join(branch.get('reason', branch['status']) for branch in row['branches'].values()),
            query_interval_controls=6, first_post_intervention_query_offset=1,
            reference_query_clock='cut+1+6k', planned_intervention_controls=1,
            source_contract=frozen['binding'], archive_file_id=archive['uploaded']['file_id'],
            archive_sha256=archive['uploaded']['sha256'],
            member_name=f"CUT_{slot['cut_id']}.npz" if row['cut_identity'] else None,
            expected_member_name=f"CUT_{slot['cut_id']}.npz",
            member_status='MATERIALIZED' if row['cut_identity'] else 'NOT_MATERIALIZED_PARENT_SUCCESS',
            member_sha256=(row['cut_identity'] or {}).get('native_sha256'),
            branch_journal_members=json.dumps([dict(action=action, evidence=branch['evidence'], evidence_sha256=branch['evidence_sha256'])
                for action, branch in row['branches'].items() if branch.get('evidence')], separators=(',', ':')),
            row_selection='ALL_SCHEDULED_SLOTS', metric_selection='ALL_OBSERVABLE_CUT_VECTORS',
            condition=roots[slot['root_id']]['condition'],
            slot_missingness_reason=reason,
            unavailable_metrics_reason='Cut unavailable after parent success' if reason else 'Full branch direction and late range require cloud journals')
        if row['features'] is not None:
            features = dict(zip(fields, row['features'], strict=True))
            previous = [features['previous_action.x_m'], features['previous_action.y_m']]
            old_xy = [features['old.t_plus_0.x_m'], features['old.t_plus_0.y_m']]
            new_xy = [features['new.t_plus_0.x_m'], features['new.t_plus_0.y_m']]
            record.update(vector_metrics(previous, old_xy, new_xy))
            record.update(plan_age=features['old.age'], remaining_lanes=features['old.remaining'],
                new_plan_age=features['new.age'], new_remaining_lanes=features['new.remaining'],
                deploy_current_joints=json.dumps([features[key] for key in fields if key.startswith('current.')], separators=(',', ':')),
                new_prefix_unexecuted_lanes=5, old_tail_unexecuted_lanes=features['old.remaining']-1)
            phase_vectors[slot['control']].append(record)
        if slot['cut_id'] in by_cut:
            record.update(first_divergence_control=slot['control'], first_divergence_scope='POST_HOC_NON_TIE_JOURNAL_AUDIT',
                          first_divergence_selection='POST_HOC_ONLY')
        records.append(record)
    if len(records) != 320 or len({(row['cohort'], row['unit_id']) for row in records}) != 320:
        raise ValueError('Outcome-independent complete row denominator differs')
    output.mkdir(parents=True)
    columns = list(dict.fromkeys(key for row in records for key in row))
    with (output/'MECHANISM_AUDIT.csv').open('x', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    summary = {}
    for control, values in sorted(phase_vectors.items()):
        phase_rows = [row for row in rows if row['slot']['control'] == control]
        summary[str(control)] = dict(planned=len(phase_rows), observable_vectors=len(values),
            root_clusters=len({row['root_id'] for row in values}),
            median_old_increment_m=statistics.median(row['old_increment_norm_m'] for row in values),
            median_new_increment_m=statistics.median(row['new_increment_norm_m'] for row in values),
            median_old_new_difference_m=statistics.median(row['old_new_target_difference_m'] for row in values),
            labels={str(key): sum(row['label'] == key for row in phase_rows) for key in (-1, 0, 1, None)})
    coverage = dict(population_rows=320, a03_rows=288, a04_slots=32, a04_observable_vectors=sum(map(len, phase_vectors.values())),
        a03_motion_rows_post_hoc=sum(row['cohort'] == 'A03' and row['metric_selection'] == 'POST_HOC_ONLY' for row in records),
        a03_first_divergence_rows_post_hoc=sum(row['cohort'] == 'A03' and 'first_divergence_control' in row for row in records),
        a04_first_divergence_rows_post_hoc=len(by_cut), all_population_journals_reaudited=False)
    feature_availability = dict(schema='ab-a-next-feature-availability-v1',
        permitted_deployment_inputs=['Adjacent RGB and joints', 'previous executed XY', 'aligned old/new XY and legal-lane masks', 'plan age and remaining length'],
        observed_compact_inputs=['Adjacent joint vectors', 'previous executed XY', 'aligned old/new XY and legal-lane masks', 'plan age and remaining length'],
        visual_selector_features='Not extracted or qualified by this audit; permitted RGB is not a measured selector feature',
        local_compact_coverage=dict(a04_joint_plan_vectors=30, a04_scheduled_slots=32),
        truth_evidence_only=['Simulator qpos/qvel and mocap state', 'object/goal state', 'native success and termination', 'distance/yaw diagnostics'],
        selector_feature_guard='Truth fields and future outcomes must not enter deployment inputs or cut selection',
        missing_fields=['Population raw first-divergence verification', 'A04 full-branch late target ranges and direction histories', 'Outcome-independent A03 motion population summaries'],
        raw_archive_coverage='Raw files remain in five cloud scientific archives. Local selected audits cannot establish population coverage.')
    for name, value in (('FEATURE_AVAILABILITY.json', feature_availability), ('SOURCE_MANIFEST.json', dict(sources=sources)),
                        ('VERIFICATION.json', dict(status='PARTIAL_MECHANISM_AUDIT', coverage=coverage,
                            a04_phase_strata=summary, selection_rule='All 288 frozen A03 units and all 32 frozen A04 slots, in original order',
                            metric_selection_warning='Historical outcome-selected motion summaries and non-tie journal audits are POST_HOC_ONLY',
                            slot_missingness_by_cohort={cohort: dict(Counter(row['slot_missingness_reason'] or 'AVAILABLE'
                                for row in records if row['cohort'] == cohort)) for cohort in ('A03', 'A04')},
                            unavailable_metric_reasons_by_cohort={cohort: dict(Counter(row['unavailable_metrics_reason']
                                for row in records if row['cohort'] == cohort)) for cohort in ('A03', 'A04')},
                            root_clusters_by_cohort={cohort: len({row['root_id'] for row in records if row['cohort'] == cohort})
                                for cohort in ('A03', 'A04')},
                            a03_post_hoc_first_divergence_pair_count=24,
                            label_definition='success(REPLACE_FIRST_ACTION)-success(CONTINUE_FIRST_ACTION)',
                            new_native_calls=0, new_policy_queries=0, new_optimizer_updates=0, new_cloud_jobs=0,
                            state_progression=['PLANNED', 'EVIDENCE_LOCKED', 'NOVELTY_REVIEWED']))):
        (output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf8')
    report = ['# Outcome-independent compact mechanism audit', '',
        'Status PARTIAL_MECHANISM_AUDIT. The row selector includes every frozen A03 unit and every frozen A04 slot. The CSV preserves 320 rows.', '',
        '## Observed cut vectors by phase', '',
        '| Cut control | Planned | Available vectors | Median old increment (m) | Median new increment (m) | Median old/new difference (m) |',
        '|---|---:|---:|---:|---:|---:|']
    for control, value in summary.items():
        report.append(f"| {control} | {value['planned']} | {value['observable_vectors']} | {value['median_old_increment_m']:.8f} | {value['median_new_increment_m']:.8f} | {value['median_old_new_difference_m']:.8f} |")
    report += ['', 'Movement direction is measured from the previous executed XY target. Absolute target norms are separately labelled. Zero increments have undefined direction.', '',
        'The two cut controls are phase strata. Plan age and task phase change together, so the between-phase difference cannot identify a plan-age effect.', '',
        '## Coverage limits', '',
        f"Historical A03 motion audits cover {coverage['a03_motion_rows_post_hoc']} rows selected through H6/H1 discordance. Historical A04 raw checks cover four non-tie cuts. Those metrics carry POST_HOC_ONLY labels in the CSV.", '',
        'The existing compact A04 archive supplies 30 deployment feature vectors and all 32 slot dispositions. Full-trajectory late ranges, first-divergence checks for all pairs and population action-direction histories require an outcome-independent read of the cloud journals. Those fields remain missing here.', '',
        'The training split contains two positive labels and no negative label. The validation split contains two negative labels and no positive label. Its positive paired-gain condition cannot be attained by a replacement rule on this realized label set. This identifies a coverage limitation of the fixed finite design. Optimizer completion cannot resolve that limitation.', '',
        'The episode_controls column is one A03 episode; paired_branch_controls sums two A04 branches. These are different units. Cut-state and branch-journal member hashes are separately recorded. No member pointer is asserted for unavailable cuts.', '',
        'Revision 003 includes independent review corrections: per-metric post-hoc flags, absent-cut pointers, distinct initial/parent success, control-count units, branch provenance, slot versus metric missingness and permitted versus observed features. Revisions 001/002 remain superseded drafts. The 48 A03 first-divergence entries repeat 24 pair metrics.', '',
        'No new scientific state was generated in this audit. Complete-prefix value remains an unmeasured estimand.', '']
    (output/'MECHANISM_AUDIT.md').write_text('\n'.join(report), encoding='utf8')
    (output/'COUNTEREXPLANATION_TABLE.md').write_text(
        '# Competing explanations\n\n'
        '| Explanation | Current evidence | Open discriminator |\n|---|---|---|\n'
        '| Query schedule and chunk truncation | A03 natural schedules differ. A04 changes one action before common reference continuation. | Full-prefix arms with explicit common absolute opportunities and intervention end. |\n'
        '| Action scale and direction | All 30 A04 cut vectors are summarized by phase. Historical A03 motion cases are selected post hoc. | Population journal metrics and a predeclared first-action diagnostic arm. |\n'
        '| Literal or approximate stagnation | Selected H1 traces show no exact repeats and small late target ranges. | Full-population late-range coverage under the same metric. |\n'
        '| Sparse label and root coverage | Four non-ties cover three roots, with disjoint signs across fixed fit/validation splits. | A new estimand with an outcome-independent design and a prospective signal rule. |\n'
        '| Visual/contact representation | Joint/plan vectors are available. Contact truth has not been qualified as a deployment input. | Separate feature eligibility and a frozen observational or intervention question. |\n', encoding='utf8')
    return dict(status='PARTIAL_MECHANISM_AUDIT', coverage=coverage, phase_strata=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.project_root.resolve(), Path.cwd()), separators=(',', ':')))
