"""Validate published native reset, trajectory and paired outcome evidence."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import importlib.util
import json
from math import comb, factorial
import sys

import operate_native as operator
from audit_fit import pinned_members
from qualify import fetch
import analyze_native as trace_audit

base, root = operator.base, operator.ROOT
_physical_spec = importlib.util.spec_from_file_location(
    'archived_native_behavior', operator.HERE.parent/'native_behavior_cpu/worker.py')
physical_readout = importlib.util.module_from_spec(_physical_spec)
_physical_spec.loader.exec_module(physical_readout)


def first_contact_gap(runs, controls, status):
    for i, (_, end) in enumerate(runs):
        next_contact = runs[i+1][0] if i+1 < len(runs) else None
        gap_end = controls if next_contact is None else next_contact-1
        trigger = end+6
        if gap_end < trigger:
            continue
        observed = min(120, controls-trigger)
        if next_contact is not None and next_contact <= trigger+120:
            outcome = 'RETURN'
        elif observed == 120:
            outcome = 'NO_RETURN_WITHIN_120'
        elif status == 'SUCCESS':
            outcome = 'SUCCESS_BEFORE_120'
        else:
            outcome = 'RIGHT_CENSORED'
        return dict(trigger_control=trigger, outcome=outcome, observed_controls=observed,
                    return_delay_controls=next_contact-trigger if outcome == 'RETURN' else None)
    return dict(trigger_control=None, outcome='NO_TRIGGER' if runs else 'NO_CONTACT')


def audit(mode, shard):
    runtime = operator.QUAL if mode == 'qualification' else operator.FORMAL
    spec = operator.load(runtime)
    stage = spec['shards'][shard-1]
    folder = runtime/f'shard_{shard:02d}'
    accepted = base.read(folder/'ARCHIVE_ACCEPTANCE.json')
    compact_path = folder/'drive_relay/AB_B_B02A_RESULT.json'
    value = base.read(compact_path)
    saved = base.read(folder/'SAVE_RESPONSE.json')
    assert (accepted['compute']['ref'], accepted['compute']['kernel_id'], accepted['compute']['version'],
            accepted['compute']['provider_status']) == (stage['cloud_ref'], saved['kernelId'], saved['versionNumber'], 'COMPLETE')
    assert accepted['contract_id'] == value['contract_id'] == spec['contract_id'] and value['shard'] == shard
    assert accepted['provider_readback'] == 'FULL_BYTE_SHA256_PASS' and accepted['compact_result'] == base.proof(compact_path)
    assert value['archive']['bytes'] <= stage['archive_cap_bytes']
    pin = {key: accepted['uploaded'][key] for key in ('bytes', 'sha256')}
    assert pin == {key: value['archive'][key] for key in pin}
    sys.path.append(str(root/'.runtime/kaggle_adapter_20261024/venv/Lib/site-packages'))
    raw = fetch(dict(compute=accepted['compute'], archive=pin), stage['archive_cap_bytes'])
    members = pinned_members(raw, value['archive']['members'])
    assert json.loads(members['TERMINAL.json']) == {key: item for key, item in value.items() if key != 'archive'}
    detail = json.loads(members['SHARD_RESULT.json'])
    assert value['pending'] is value['failure'] is detail['failure'] is None
    names = {f"{spec['endpoints'][i]['arm']}_{spec['endpoints'][i]['seed']}" for i in stage['endpoint_indexes']}
    assert {row['id'] for row in detail['parities']} == names
    assert all(0 <= row['max_abs_action_error_m'] <= spec['cross_backend_max_abs_m'] for row in detail['parities'])
    roots = detail['physical_roots']
    assert roots == value['physical_roots'] and set(roots) == {row['id'] for row in spec['evaluation_roots']}
    assert len(roots) == len(set(roots.values())) == 8 and not set(roots.values()) & set(spec['forbidden_reset_sha256'])
    ledger = json.loads(members['LEDGER.json'])
    counts = value['counts']
    assert counts == ledger['counts'] == detail['counts'] and ledger['pending'] is None
    assert ledger['contract_id'] == spec['contract_id'] and set(counts) == set(stage['limits'])
    assert all(0 <= item <= stage['limits'][key] for key, item in counts.items())
    assert counts['teacher_queries'] == counts['teacher_nfe'] == counts['optimizer_updates'] == 0
    assert counts['physics_steps'] == counts['controls'] * 50
    mapping = json.loads(members['PHYSICS_MODEL_MAP.json'])
    rows = []
    if mode == 'qualification':
        assert value['status'] == 'MATCHED_NATIVE_QUALIFICATION_PASS' and not detail['evaluations']
        assert counts['resets'] == 12 and counts['fte_queries'] == counts['native_policy_queries'] + 4
        trace_audit.qualification_prefixes(detail['prefixes'], names)
        for item in detail['prefixes']:
            assert item['physical_root_sha256'] == spec['engineering_physical_root_sha256'] and item['queries'] >= 1
            trace_audit.physical_stream(members, item['observer'], mapping, item['controls'])
        status = 'MATCHED_NATIVE_QUALIFICATION_VERIFIED'
    else:
        assert value['status'] == 'COMPLETE' and roots == spec['expected_paired_roots']
        assert value['evaluations_count'] == len(detail['evaluations']) == 8
        assert counts['resets'] == 8 and counts['fte_queries'] == counts['native_policy_queries'] + 1
        observed = Counter()
        for plan, item in zip(spec['evaluation_roots'], detail['evaluations'], strict=True):
            assert item['evaluation_root_id'] == plan['id'] and item['reset_seed'] == plan['reset_seed']
            assert item['physical_root_sha256'] == roots[plan['id']] and item['endpoint_id'] in names
            row = trace_audit.episode_trace(members, item, spec['action_bounds_m'], 1000)
            _, observations = trace_audit.physical_stream(members, item['observer'], mapping, item['controls'])
            trace = [json.loads(line) for line in gzip.decompress(members[item['trace_file']]).splitlines()]
            states = [record for record in trace if record['kind'] in ('reset', 'control')]
            assert len(observations) == len(states)
            assert all(state['integration_sha256'] == record['after_state_sha256']
                       for state, record in zip(states, observations, strict=True))
            observed.update(item['attempts'])
            physical = physical_readout.episode_summary(item, observations, mapping, trace)
            contact = physical['sampled_robot_block_contact']
            rows.append(dict(row, evaluation_root_id=plan['id'], endpoint_id=item['endpoint_id'], behavior=dict(
                block_planar_motion=physical['block_planar_motion'],
                goal_anchor_xy=physical['goal_anchor_xy'],
                first_sampled_contact=contact['first_postcontrol_step'],
                postcontrol_contact_count=contact['postcontrol_count'],
                first_prolonged_contact_gap=first_contact_gap(contact['runs_inclusive'], item['controls'], item['status']))))
        assert all(counts[key] == observed[key]+(1 if key == 'fte_queries' else 0) for key in counts)
        status = 'MATCHED_NATIVE_SHARD_VERIFIED'
    report = dict(status=status, contract_id=spec['contract_id'], shard=shard, compute=accepted['compute'],
                  archive=accepted['uploaded'], compact=accepted['compact_result'], counts=counts,
                  physical_roots=roots, rows=rows, parities=detail['parities'],
                  observed_utc=datetime.now(timezone.utc).isoformat())
    name = operator.HERE/'NATIVE_QUALIFICATION_001.json' if mode == 'qualification' else folder/'NATIVE_AUDIT.json'
    assert not name.exists()
    base.write(name, report)
    return report


def paired_matrix():
    spec = operator.load(operator.FORMAL)
    fit_path = operator.HERE/'INDEPENDENT_FIT_AUDIT_001.json'
    fit = base.read(fit_path)
    assert fit['contract_id'] == spec['fit_contract'] and base.proof(fit_path) == spec['fit_audit']
    assert spec['decision_rule'] == {
        'require_complete_pairs': True,
        'each_seed_net_rescues_minimum': 1,
        'each_seed_historical_mae_ratio_maximum': 1.05,
    }
    root_ids = [row['id'] for row in spec['evaluation_roots']]
    rosters = {}
    counts = Counter()
    endpoints = []
    for stage in spec['shards']:
        folder = operator.FORMAL/f"shard_{stage['id']:02d}"
        data = base.read(folder/'NATIVE_AUDIT.json')
        accepted = base.read(folder/'ARCHIVE_ACCEPTANCE.json')
        assert data['status'] == 'MATCHED_NATIVE_SHARD_VERIFIED' and data['contract_id'] == spec['contract_id']
        assert data['compute'] == accepted['compute'] and data['archive'] == accepted['uploaded']
        assert data['compact'] == accepted['compact_result'] and data['physical_roots'] == spec['expected_paired_roots']
        endpoint = spec['endpoints'][stage['endpoint_indexes'][0]]
        key = endpoint['seed'], endpoint['arm']
        assert key not in rosters
        rows = data['rows']
        assert [row['evaluation_root_id'] for row in rows] == root_ids
        for row in rows:
            assert row['endpoint_id'] == f"{endpoint['arm']}_{endpoint['seed']}"
            assert row['physical_root_sha256'] == spec['expected_paired_roots'][row['evaluation_root_id']]
            assert row['status'] in ('SUCCESS', 'TIMEOUT', 'ACTION_OUT_OF_ENVELOPE')
        rosters[key] = rows
        counts.update(data['counts'])
        endpoints.append(dict(seed=endpoint['seed'], arm=endpoint['arm'], compute=data['compute'],
                              archive=data['archive'], outcomes=dict(Counter(row['status'] for row in rows))))
    assert {row['seed'] for row in fit['comparisons']} == {seed for seed, _ in rosters}
    assert len(fit['comparisons']) == 2 and len(rosters) == 4
    comparisons = []
    for limit in fit['comparisons']:
        seed = limit['seed']
        before_rows, after_rows = (rosters[seed, arm] for arm in ('HISTORICAL','RECOVERY'))
        historical, recovery = ([row['status'] == 'SUCCESS' for row in rows]
                                for rows in (before_rows, after_rows))
        rescues = sum(after and not before for before, after in zip(historical, recovery, strict=True))
        losses = sum(before and not after for before, after in zip(historical, recovery, strict=True))
        differences = [int(after)-int(before) for before, after in zip(historical, recovery, strict=True)]
        discordant = rescues+losses
        p_value = min(1., 2*sum(comb(discordant, k) for k in range(min(rescues, losses)+1))/2**discordant)
        comparisons.append(dict(seed=seed, roots=8, historical_success=sum(historical), recovery_success=sum(recovery),
                                rescues=rescues, losses=losses, net=rescues-losses,
                                paired_difference_by_root=dict(zip(root_ids, differences, strict=True)),
                                paired_exact_two_sided_p=p_value,
                                descriptive_paired_bootstrap_95_pp=bootstrap_interval(rescues, losses, 8),
                                paired_trajectory_readout=[paired_behavior(before, after) for before, after in
                                                           zip(before_rows, after_rows, strict=True)],
                                historical_fit_retained=limit['meets_historical_fit_retention']))
    status = ('MATCHED_RECOVERY_DEVELOPMENT_GAIN' if all(row['net'] > 0 and row['historical_fit_retained']
               for row in comparisons) else 'NO_TWO_SEED_MATCHED_RECOVERY_GAIN')
    result = dict(status=status, contract_id=spec['contract_id'], physical_units=len(root_ids),
                  valid_cells=sum(map(len, rosters.values())), counts=dict(counts), endpoints=endpoints,
                  comparisons=comparisons, development_only=True,
                  trajectory_scope='Paired descriptive readout. Contact is sampled at control boundaries and episode duration varies.')
    base.write(operator.HERE/'NATIVE_MATRIX_001.json', result)
    return result


def paired_behavior(before, after):
    root = before['evaluation_root_id']
    assert root == after['evaluation_root_id']
    summary = {'evaluation_root_id': root}
    for name, row in (('historical', before), ('recovery', after)):
        behavior = row['behavior']
        summary[name] = dict(status=row['status'], controls=row['controls'],
            final_position_error_mm=1000*row['final_dxy_m'], final_yaw_error_deg=row['final_abs_yaw_deg'],
            first_position_threshold_step=row['first_position_threshold_step'],
            first_orientation_threshold_step=row['first_orientation_threshold_step'],
            terminal_plateau_controls=row['terminal_scalar_error_plateau_controls'],
            block_planar_path_mm=behavior['block_planar_motion']['sampled_path_mm'],
            first_sampled_contact=behavior['first_sampled_contact'],
            first_prolonged_contact_gap=behavior['first_prolonged_contact_gap'])
    return summary


def bootstrap_interval(rescues, losses, n):
    """Compute exact quantiles of the empirical paired bootstrap distribution."""
    wins, drops, ties = rescues/n, losses/n, (n-rescues-losses)/n
    distribution = Counter()
    for positive in range(n+1):
        for negative in range(n-positive+1):
            equal = n-positive-negative
            multiplicity = factorial(n)//(factorial(positive)*factorial(negative)*factorial(equal))
            distribution[positive-negative] += multiplicity * wins**positive * drops**negative * ties**equal
    quantiles = []
    for target in (.025, .975):
        cumulative = 0.
        for difference, weight in sorted(distribution.items()):
            cumulative += weight
            if cumulative >= target:
                quantiles.append(100*difference/n)
                break
    return quantiles


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('qualification','formal','matrix'))
    p.add_argument('--shard', type=int, default=1)
    p.add_argument('--qualification-revision', type=int, choices=(1, 2, 3), default=3)
    a = p.parse_args()
    operator.QUAL = (operator.QUAL_FIRST, operator.QUAL_SECOND, operator.QUAL_THIRD)[a.qualification_revision-1]
    print(json.dumps(paired_matrix() if a.mode == 'matrix' else audit(a.mode, a.shard), indent=2))
