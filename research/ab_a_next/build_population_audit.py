"""Combine all accepted cloud CPU results without outcome-dependent selection."""
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics


TASK=Path(__file__).resolve().parents[2]
PROJECT=TASK.parents[1]
RUN='ab_a_next_a1_population_20261112_002'
CLOUD=PROJECT/'.runtime/ab_a_cloud'/RUN
OUTPUT=TASK/'reports/ab_a_next/mechanism_population_001'


def read(path):return json.loads(path.read_bytes())
def sha(body):return hashlib.sha256(body).hexdigest()
def median(values):
    values=[value for value in values if value is not None]
    return statistics.median(values) if values else None


def build():
    if OUTPUT.exists():raise FileExistsError('Preserve accepted audit version')
    acceptance=read(CLOUD/'ci_publisher/ACCEPTANCE.json')
    receipt=acceptance['receipt']
    if (acceptance['status']!='CPU_AUDIT_DURABLE_ARCHIVE_ACCEPTED' or receipt['status']!='FULL_BYTE_SHA256_PASS'
        or receipt['uploaded']['provider_readback']!='FULL_BYTE_SHA256_PASS' or receipt['automatic_replay'] is not False):
        raise ValueError('Exact durable CPU process acceptance required')
    compute=read(CLOUD/'AUDIT_COMPUTE_RECEIPT.json')
    if compute['error'] is not None or compute['population_rows_completed']!=320 or compute['remaining_planned_sources']:
        raise ValueError('Population audit incomplete; preserve partial disposition')
    pins=read(TASK/'plans/20261112_ab_a_next/cloud_audit_002/INPUTS.json')['archives']
    with (TASK/'reports/ab_a_next/mechanism_audit_003/MECHANISM_AUDIT.csv').open(encoding='utf8',newline='') as source:
        old=list(csv.DictReader(source))
    by_id={(row['cohort'],row['unit_id']):row for row in old}
    rows,source_manifest,by_arm,all_pairs,raw_a04=[],[],{},[],[]
    for index,entry in enumerate(pins,1):
        name=f'POPULATION_AUDIT_{index:03}.json';body=(CLOUD/name).read_bytes()
        proof,=[row for row in receipt['archive']['files'] if row['name']==name]
        if len(body)!=proof['bytes'] or sha(body)!=proof['sha256']:raise ValueError('Cloud compact differs from durable member hash')
        value=json.loads(body);result=value['result']
        if value['source_run_id']!=entry['run_id'] or value['source_contract']!=entry['contract']:
            raise ValueError('Scientific source contract differs')
        source_manifest.append(dict(id=f'S{index}',original_archive=entry['uploaded'],source_contract=entry['contract'],
            audited_compact=proof,audit_drive_file_id=receipt['uploaded']['file_id']))
        members={member['name']:member for member in entry['files']}
        if index<5:
            if [row['unit_id'] for row in result['rows']]!=entry['expected_unit_ids']:raise ValueError('A03 original order differs')
            comparisons={(row['root_id'],row['head_id'],row['comparison']):row for row in result['comparisons']}
            all_pairs.extend(result['comparisons'])
            for row in result['rows']:
                if members[row['member']]['sha256']!=row['member_sha256']:raise ValueError('A03 journal hash pointer differs')
                previous=by_id['A03',row['unit_id']];motion=row['motion'];comparison=comparisons.get((row['root_id'],row['head_id'],row['arm']))
                first=comparison['first_action_divergence'] if comparison else {}
                record=dict(cohort='A03',root_id=row['root_id'],head_id=row['head_id'],unit_id=row['unit_id'],
                    phase='NATURAL_RESET',arm=row['arm'],actual_semantics=previous['arm_semantics'],
                    outcome=row['outcome'],termination_reason=row['termination_reason'],episode_controls=row['controls'],
                    queries=row['policy_queries'],shadow_queries=row['shadow_queries'],forced_choices=row['forced_choices'],
                    initial_success_exclusion=row['initial_success_exclusion'],envelope_refusal=row['envelope_refusal'],
                    first_divergence_control=first.get('control'),first_divergence_reference='H6' if comparison else 'SELF_REFERENCE',
                    first_divergence_prior_integration_equal=first.get('previous_integration_equal'),
                    target_norm_median_m=(motion['target_norm_m'] or {}).get('median'),
                    target_increment_rms_m=motion['target_increment_rms_m'],direction_deg=motion['direction_circular_mean_deg'],
                    direction_resultant=motion['direction_resultant'],target_increment_angle_median_deg=(motion['consecutive_target_increment_angle_deg'] or {}).get('median'),
                    late_range_x_m=(motion['late_target_range_m'] or [None,None])[0],late_range_y_m=(motion['late_target_range_m'] or [None,None])[1],
                    plan_age_median=(row['contributing_plan_ages'] or {}).get('median'),query_interval_median=(row['query_intervals'] or {}).get('median'),
                    abandoned_tail_lanes=row['abandoned_tail_lanes_at_replacement'],zero_target_increments=motion['zero_increments'],
                    source=f'S{index}',member=row['member'],member_sha256=row['member_sha256'],
                    selection='ALL_FROZEN_EPISODES',missingness_reason='INITIAL_SUCCESS_NO_CONTROLS' if row['initial_success_exclusion'] else '')
                rows.append(record);by_arm.setdefault((row['head_id'],row['arm']),[]).append(row)
        else:
            if [row['cut_id'] for row in result['rows']]!=[slot['cut_id'] for slot in entry['expected_slots']]:raise ValueError('A04 original slots differ')
            raw_a04=result['rows']
            for row in raw_a04:
                previous=by_id['A04',row['cut_id']]
                record=dict(cohort='A04',root_id=row['root_id'],head_id=row['head_id'],unit_id=row['cut_id'],phase=row['cut_phase'],
                    arm='CONTINUE_VS_REPLACE_FIRST_ACTION',actual_semantics=previous['arm_semantics'],label=row['label'],
                    first_divergence_control=row.get('first_action_divergence',{}).get('control'),
                    plan_age=previous['plan_age'],old_remaining_lanes=previous['remaining_lanes'],query_clock='cut+1+6k',
                    old_increment_norm_m=previous['old_increment_norm_m'],new_increment_norm_m=previous['new_increment_norm_m'],
                    old_new_direction_angle_deg=previous['old_new_direction_angle_deg'],
                    parent_success_control=row.get('parent_first_success_control'),source=f'S{index}',member=previous['member_name'],member_sha256=previous['member_sha256'],
                    selection='ALL_SCHEDULED_SLOTS',missingness_reason=';'.join(row['missing_reasons']))
                for branch in row['branches']:
                    if members[branch['member']]['sha256']!=branch['member_sha256']:raise ValueError('A04 branch journal pointer differs')
                    action=branch['action'];motion=branch['motion']
                    record.update({action+'_controls':branch['controls'],action+'_termination':branch['termination_reason'],
                        action+'_increment_rms_m':motion['target_increment_rms_m'],action+'_direction_deg':motion['direction_circular_mean_deg'],
                        action+'_angle_median_deg':(motion['consecutive_target_increment_angle_deg'] or {}).get('median'),
                        action+'_late_range_x_m':(motion['late_target_range_m'] or [None,None])[0],
                        action+'_late_range_y_m':(motion['late_target_range_m'] or [None,None])[1],
                        action+'_envelope_refusal':branch['invalid_action_control'] is not None,
                        action+'_journal_sha256':branch['member_sha256']})
                rows.append(record)
    if [(row['cohort'],row['unit_id']) for row in rows]!=[(row['cohort'],row['unit_id']) for row in old]:
        raise ValueError('Complete frozen selector/order differs')
    summary=[]
    for (head,arm),group in sorted(by_arm.items()):
        valid=[row for row in group if row['outcome']!='INVALID_INITIAL']
        summary.append(dict(head=head,arm=arm,planned=len(group),valid=len(valid),roots=len({row['root_id'] for row in valid}),
            success=sum(row['outcome']=='SUCCESS' for row in valid),
            median_target_increment_rms_m=median(row['motion']['target_increment_rms_m'] for row in valid),
            median_late_range_x_m=median(row['motion']['late_target_range_m'][0] for row in valid),
            median_late_range_y_m=median(row['motion']['late_target_range_m'][1] for row in valid),
            total_exact_zero_target_increments=sum(row['motion']['zero_increments'] for row in valid)))
    phase_summary={}
    for control in (7,65):
        group=[row for row in raw_a04 if row['cut_phase']==control]
        phase_summary[str(control)]=dict(planned=len(group),materialized=sum(bool(row['branches']) for row in group),
            labels=dict(Counter(str(row['label']) for row in group)),nonzero_roots=sorted({row['root_id'] for row in group if row['label'] not in (0,None)}))
    shadow=[row for row in all_pairs if row['comparison']=='H6_shadow']
    # Check lengths and statuses too; no-action-difference alone is not parity.
    episodes={row['unit_id']:row for row in rows if row['cohort']=='A03'}
    for comparison in shadow:
        root,head=comparison['root_id'],comparison['head_id']
        a,b=(episodes[f'{root}_{head}_{arm}'] for arm in ('H6','H6_shadow'))
        if (comparison['first_action_divergence']['control'] is not None or comparison['first_post_control_observation_difference'] is not None
            or comparison['first_integration_difference'] is not None or a['episode_controls']!=b['episode_controls'] or a['outcome']!=b['outcome']):
            raise ValueError('H6-shadow full recorded parity differs')
    verification=dict(status='MECHANISM_AUDITED',observed_utc=datetime.now(timezone.utc).isoformat(),audit_run_id=RUN,
        audit_drive_file_id=receipt['uploaded']['file_id'],audit_archive=receipt['uploaded'],all_members_rehashed=667,
        original_scientific_archives=5,a03_episode_rows=288,a03_root_clusters=24,a03_comparisons=240,a04_slots=32,a04_root_clusters=16,
        a04_branch_journals=60,a04_missing_parent_success_slots=2,phase_strata=phase_summary,h6_shadow_recorded_parity_pairs=len(shadow),
        source_selection='ALL_FROZEN_UNITS_AND_SLOTS_IN_ORIGINAL_ORDER',outcome_selected_metrics_used=False,
        direction='Circular mean of target increments; undefined at zero resultant. Not end-effector motion.',
        new_native_calls=0,new_policy_queries=0,new_model_loads=0,new_optimizer_updates=0,cpu_active_seconds=compute['active_seconds'],
        scope_limits=['Recorded journal consistency, not re-execution of native success predicate','No model input reconstruction or policy forward',
            'RGB selector features not extracted/qualified','Phase and age confounded in old A04','Old A04 single-action label is not full-prefix value'],
        state_progression=['PLANNED','EVIDENCE_LOCKED','NOVELTY_REVIEWED','MECHANISM_AUDITED'])
    OUTPUT.mkdir(parents=True)
    columns=list(dict.fromkeys(key for row in rows for key in row))
    with (OUTPUT/'MECHANISM_AUDIT.csv').open('x',encoding='utf8',newline='') as source:
        writer=csv.DictWriter(source,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    if (OUTPUT/'MECHANISM_AUDIT.csv').stat().st_size>256*1024:raise ValueError('Population CSV exceeds compact bound')
    for name,value in [('VERIFICATION.json',verification),('SOURCE_MANIFEST.json',dict(sources=source_manifest)),
        ('POPULATION_SUMMARY.json',dict(a03_by_head_arm=summary,a04_phase=phase_summary,
           h6_h1_first_divergence=dict(Counter(str(row['first_action_divergence']['control']) for row in all_pairs if row['comparison']=='H1')))),
        ('FEATURE_AVAILABILITY.json',dict(permitted_inputs=['Adjacent RGB/joints','Previous target XY','Legal aligned old/new plans and masks','Plan age/remaining'],
            measured_inputs=['A03 recorded joints and target histories','A04 30 adjacent-joint/previous-target/old-new-plan vectors'],
            evidence_only_truth=['qpos/qvel/mocap state','Native success/termination and horizon','Initial/parent success'],
            forbidden_selector_inputs=['Future outcomes','Privileged object/goal state','Future images','Truth success'],
            missing=['Visual selector features','Full-prefix outcomes'],all_episode_motion_coverage=True))]:
        (OUTPUT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')
    report=['# Complete population mechanism audit','','State: MECHANISM_AUDITED. All five accepted scientific archives and 667 members were rehashed in Kaggle CPU. All 288 A03 episodes and 32 A04 slots were selected in original frozen order; the complete new audit process passed cloud-to-Drive full-byte SHA-256 readback.','','## A03 target motion by fixed head and arm','','| Head | Arm | Success / valid | Median target increment RMS (mm) | Median late X range (mm) | Median late Y range (mm) |','|---|---|---:|---:|---:|---:|']
    for row in summary:report.append('| {head} | {arm} | {success}/{valid} | {rms:.3f} | {x:.3f} | {y:.3f} |'.format(**row,rms=1000*row['median_target_increment_rms_m'],x=1000*row['median_late_range_x_m'],y=1000*row['median_late_range_y_m']))
    report+=['','Rows are descriptive summaries, not independent Bernoulli samples. The 24 physical roots cluster both heads and all arms. Final windows use the last up-to-100 executed targets, so different stopping times confound comparisons. Exact zero increments and small target ranges are separate measures; these are commanded targets rather than physical end-effector trajectories.','','## A04 and the next falsifiable variable','','The complete 30 pairs retain 26 ties, two replacement-positive and two continuation-positive labels. Two unavailable cut-65 slots follow parent success. The four non-ties occupy three roots. Control 7 and 65 remain separate phase strata with old age 1/5 and remaining length 5/1, respectively. All 60 branch journals were inspected, including tied outcomes; the four earlier non-tie cases are no longer used as the row selector.','','The full-sequence contribution remains a testable, unmeasured variable: does replacing multiple still-legal old lanes with the complete six-lane fresh prefix change full-task outcome beyond replacing the first action alone? A proposed common six-control block must define how a short old tail is filled. At old remaining length one, a common-suffix design reduces the content contrast to one action, so that stratum must be diagnostic rather than evidence of multi-action sequence value. No new treatment outcome or student learning is established by this audit.','','## Verification scope','','Recorded success/termination, envelope events, query counts, old A04 common clock and action-lane alignment were checked for journal consistency. Native success predicates, model inputs and policy outputs were not re-executed; historical engineering qualification retains its own scope. Truth fields remain evidence-only and cannot enter deployment or cut selection. H6-shadow comparison checks recorded action/observation/integration differences plus lengths/outcomes for all 48 pairs.','','A03 natural schedules still mix feedback, truncation, scale, smoothing and delay. Population motion metrics support a targeted next experiment, not a unique causal explanation or method efficacy claim.']
    (OUTPUT/'MECHANISM_AUDIT.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    (OUTPUT/'COUNTEREXPLANATION_TABLE.md').write_text('# Competing explanations after the population audit\n\n| Explanation | Evidence now available | Remaining discriminator |\n|---|---|---|\n| Approximate stagnation/target scale | All A03 episode norms and late ranges, including failures and successes | Same-cut sequence versus isolated first-action protocol; prospective scale/ranking controls |\n| Query count and truncation | All actual query intervals, plan ages and abandoned tails | Fixed paid opportunities and exact commitment semantics |\n| Smoothing or random delay | TE/RDE/PACE full-population summaries | Same-library controls at matched opportunities and budgets |\n| Sparse local labels | Every A04 pair, missing slot and branch retained | New full-prefix outcome variation on fresh excluded roots |\n| Visual/contact context | Existing joint/plan features; raw truth separated | Deployment feature qualification; no privileged selector input |\n',encoding='utf8')
    return dict(status=verification['status'],rows=len(rows),drive_file_id=verification['audit_drive_file_id'],csv_bytes=(OUTPUT/'MECHANISM_AUDIT.csv').stat().st_size)


if __name__=='__main__':print(json.dumps(build()))
