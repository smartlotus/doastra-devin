"""Check final compact statistics against all eight original accepted ledgers."""

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import operate_cloud_audit as audit


def require(value, message):
    if not value:
        raise ValueError(message)


def equal_number(observed, expected):
    if expected is None:
        return observed is None
    return type(observed) in (int, float) and math.isclose(observed, expected, abs_tol=1e-12, rel_tol=0)


def main():
    plans = audit.TASK/'plans/20261112_ab_a_next'
    reports = audit.TASK/'reports/ab_a_next'
    destination = reports/'scoped_analysis_cpu_001'
    plan = audit.read(plans/'A2_SCOPED_PILOT_PROTOCOL_001.json')
    final = audit.read(destination/'FINAL_ANALYSIS.json')
    costs = audit.read(destination/'COST_REPORT.json')
    accepted = audit.read(destination/'VERIFICATION.json')
    require(accepted['status'] == 'SCOPED_A2_ANALYSIS_AND_DURABILITY_PASS'
            and final['scientific_plan_binding'] == plan['binding']
            and final['planned_roots'] == 32, 'Final accepted analysis identity differs')
    planned = {row['root_id']: row for row in plan['roots']}
    cuts, branches, totals, seen_roots = {}, {}, Counter(), set()
    source_receipts = []
    active_seconds = 0.0
    source_bundle = None
    for number in range(1, 9):
        folder = reports/f'scoped_pilot_s{number:02d}'
        verified = audit.read(folder/'VERIFICATION.json')
        native = audit.read(folder/'THROUGHPUT_RESULT.json')
        inputs = audit.read(plans/f'scoped_pilot_s{number:02d}_dispatch002/INPUTS.json')
        expected_run = f'ab_a_next_a2_scoped_pilot_20261116_s{number:02d}'
        require(verified['status'] == 'SCOPED_SCIENTIFIC_SHARD_AND_DURABILITY_PASS'
                and verified['run_id'] == native['run_id'] == inputs['run_id'] == expected_run
                and verified['compute']['version'] == 1
                and verified['compute']['provider_status'] == 'COMPLETE'
                and verified['durable']['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
                and verified['independent_drive_metadata_match']
                and verified['temporary_secret_removed'], 'Original shard receipt differs')
        require(inputs['scientific_plan'] == plan and native['binding'] == inputs['binding']
                and inputs['roots'] == plan['roots'][(number-1)*4:number*4]
                and (inputs['active_seconds'], inputs['finalization_seconds']) == (1500, 120),
                'Original plan, order or finite budget differs')
        if source_bundle is None:
            source_bundle = inputs['source_bundle']
        require(inputs['source_bundle'] == source_bundle, 'Scientific source changed between shards')
        budget = native['budget']
        require(budget['pending'] is None and budget['counts'] == verified['native_journal_audit']['counts']
                and all(0 <= value <= inputs['limits'][key] for key, value in budget['counts'].items()),
                'Original native charges differ')
        roots = native['roots']
        require([row['root_id'] for row in roots] == [row['root_id'] for row in inputs['roots']],
                'Original root execution order differs')
        for row in roots:
            root = row['root_id']
            require(root not in seen_roots, 'Physical root appears in multiple shards')
            seen_roots.add(root)
            require([head['head'] for head in row['heads']] == planned[root]['head_order'],
                    'Original fixed head order differs')
        for row in native['normalized']['cut_rows']:
            key = row['root_id'], row['head']
            require(key not in cuts, 'Repeated head-cut disposition')
            cuts[key] = row['status']
        for row in native['normalized']['branch_rows']:
            key = row['root_id'], row['head'], row['arm']
            require(key not in branches and row['status'] in ('SUCCESS', 'TIMEOUT', 'ENVELOPE_REFUSAL'),
                    'Repeated or unidentified accepted branch')
            branches[key] = row['status']
        totals.update(budget['counts'])
        active_seconds += native['active_seconds']
        require(costs['archives'][number-1]['archive'] == verified['durable'],
                'Final cost archive pointer differs')
        source_receipts.append(dict(shard=number,compute=verified['compute'],archive=verified['durable']))
    require(seen_roots == set(planned) and len(cuts) == 64 and dict(totals) == costs['counts']
            and equal_number(costs['active_seconds'], active_seconds) and active_seconds <= 12000,
            'Final population or cumulative costs differ')
    require(final['observed_normalized_cuts'] == len(cuts)
            and final['observed_normalized_branch_cells'] == len(branches)
            and final['branch_dispositions'] == dict(Counter(branches.values())),
            'Final compact dispositions differ')

    contrasts = {'primary': [], 'sequence_vs_first': []}
    label_counts, split_counts, nonzero_strata = Counter(), {}, set()
    independent_primary_roots = 0
    for stratum in final['statistics']['strata']:
        group = (stratum['nominal_time_epoch'], stratum['old_age'])
        rows = [row for row in plan['roots'] if (row['nominal_time_epoch'], row['old_age']) == group]
        require(len(rows) == stratum['planned_roots'] == 4, 'Stratum population differs')
        eligible = [row for row in rows if all(cuts[row['root_id'], head] == 'ELIGIBLE' for head in (6101, 6102))]
        require(stratum['root_eligibility'] == dict(eligible=len(eligible), excluded=4-len(eligible), eligibility_unknown=0),
                'Paired-root eligibility differs')
        for name, comparator in (('primary', 'COMPLETE_OLD_TAIL'), ('sequence_vs_first', 'NEW_FIRST_ACTION_ONLY')):
            differences = []
            for row in eligible:
                root = row['root_id']
                delta = sum(int(branches[root, head, 'COMPLETE_NEW_PREFIX'] == 'SUCCESS')
                            - int(branches[root, head, comparator] == 'SUCCESS') for head in (6101, 6102))/2
                differences.append(delta)
                if name == 'primary' and group[1] <= 3:
                    category = 'positive' if delta > 0 else 'negative' if delta < 0 else 'tie'
                    label_counts[category] += 1
                    split_counts.setdefault(row['split'], Counter())[category] += 1
                    independent_primary_roots += 1
                    if delta:
                        nonzero_strata.add(group)
            expected = sum(differences)/len(differences) if differences else None
            require(all(equal_number(stratum[name][field], expected) for field in ('point', 'lower', 'upper')),
                    'Stratum contrast differs from original native outcomes')
            if group[1] <= 3:
                contrasts[name].append(expected)
    for name, values in contrasts.items():
        require(len(values) == 6, 'Six registered primary strata required')
        expected = None if None in values else sum(values)/6
        require(all(equal_number(final['statistics']['contrasts'][name][field], expected)
                    for field in ('point', 'lower', 'upper')), 'Fixed-weight primary contrast differs')
    admission = final['predictor_admission']
    require(admission['root_label_counts'] == dict(label_counts)
            and admission['eligible_primary_roots'] == independent_primary_roots
            and admission['strata_with_nonzero'] == len(nonzero_strata)
            and all(admission['split_support'][split] == dict(split_counts.get(split, {}))
                    for split in ('fit', 'validation', 'held_out')), 'Registered label support differs')
    bootstrap = final['statistics']['bootstrap']
    require(bootstrap['seed'] == plan['analysis']['bootstrap']['seed']
            and bootstrap['replicates_requested'] == 5000, 'Registered bootstrap settings differ')
    require(not final['model_training_executed'], 'Predictor training appeared before the requested pause')
    result = dict(status='ORIGINAL_EIGHT_SHARD_COMPACT_CLOSEOUT_RECONCILED',
        observed_utc=datetime.now(timezone.utc).isoformat(),scientific_plan_binding=plan['binding'],
        physical_roots=32,head_cuts=len(cuts),branch_outcomes=len(branches),counts=dict(totals),
        original_sources=source_receipts,analysis=accepted['durable'],
        checked_statistics='Original native dispositions independently reconciled with fixed head and stratum weights',
        bootstrap_execution='Performed and repeated in cloud; registered settings checked here',
        new_scientific_work=False,user_pause_pending=True)
    audit.write(destination/'LOCAL_CLOSEOUT_AUDIT.json',result)
    return result


if __name__ == '__main__':
    result = main()
    print(json.dumps({key:result[key] for key in ('status', 'physical_roots', 'head_cuts', 'branch_outcomes')}))
