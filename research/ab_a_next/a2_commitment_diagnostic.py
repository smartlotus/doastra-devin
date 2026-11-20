"""Measure paired command and block-pose separation in the closed A2 journals."""

from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tarfile
import time

from scoped_pilot_audit import records, require

NEW = 'COMPLETE_NEW_PREFIX'
OLD = 'COMPLETE_OLD_TAIL'
FIRST = 'NEW_FIRST_ACTION_ONLY'
ARMS = (NEW, FIRST, OLD)
HORIZONS = (1, 6, 12, 24, 48)
RESOLUTIONS = (0.25, 1.0, 2.0)
MAX_PARENT_BYTES = 68 * 1024**2


def tar_members(archive, names, limit):
    found = {}
    for item in archive:
        if item.name in names:
            require(item.isfile() and item.name not in found and 0 < item.size <= limit,
                    'Required tar member must be unique and bounded')
            with archive.extractfile(item) as stream:
                found[item.name] = stream.read()
    require(found.keys() == names, 'Required tar inventory is incomplete')
    return found


def pose(truth, clock, geometry):
    q = truth['qpos']
    require(truth['control'] == clock and len(q) == geometry['qpos_width']
            and all(map(math.isfinite, q)), 'Block pose is missing or out of phase')
    address = geometry['block_qpos_address']
    w, x, y, z = q[address+3:address+7]
    require(math.isclose(w*w+x*x+y*y+z*z, 1., abs_tol=1e-9), 'Invalid block quaternion')
    return q[address:address+2], math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def gap(first, second):
    xy_a, yaw_a = first
    xy_b, yaw_b = second
    return [1000 * math.dist(xy_a, xy_b), abs(math.degrees(math.remainder(yaw_a-yaw_b, 2*math.pi)))]


def command_gap(a, b):
    require(len(a) == len(b) == 2 and all(map(math.isfinite, [*a, *b])),
            'Expected finite 2D absolute targets')
    return 1000 * math.dist(a, b)


def compare(arm_a, arm_b, cut, geometry, comparator):
    schedule_a, steps_a, end_a = arm_a
    schedule_b, steps_b, end_b = arm_b
    require(schedule_a['shared_post_query_rng_sha256'] == schedule_b['shared_post_query_rng_sha256'],
            'Original paired RNG binding differs')
    planned_a, planned_b = schedule_a['first_block'], schedule_b['first_block']
    require([row['control'] for row in planned_a] == [row['control'] for row in planned_b]
            == list(range(cut, cut+6)), 'Original commitment schedule is misaligned')
    planned_mm = [command_gap(a['action'], b['action']) for a, b in zip(planned_a, planned_b, strict=True)]
    shared = min(len(steps_a), len(steps_b))
    require(comparator != FIRST or planned_mm[0] == 0., 'NEW and FIRST must share offset zero')
    if shared:
        before_a, before_b = steps_a[0]['truth_before'], steps_b[0]['truth_before']
        require(before_a['qpos'] == before_b['qpos']
                and before_a['time'] == before_b['time']
                and before_a['control'] == before_b['control'] == cut,
                'Original restored qpos or clock differs between arms')

    actual_mm, pose_gaps = [], []
    for offset, (a, b) in enumerate(zip(steps_a, steps_b)):
        clock = cut+offset
        require(a['control'] == b['control'] == clock, 'Native control alignment differs')
        if offset < 6:
            require(a['action'] == planned_a[offset]['action']
                    and b['action'] == planned_b[offset]['action'], 'Committed target differs from schedule')
            actual_mm.append(command_gap(a['action'], b['action']))
        pose_gaps.append(gap(pose(a['truth_after'], clock+1, geometry),
                             pose(b['truth_after'], clock+1, geometry)))
    return dict(comparator=comparator, statuses=[end_a, end_b], shared_controls_up_to_48=shared,
                planned_command_gaps_mm=planned_mm, delivered_command_gaps_mm=actual_mm,
                block_gaps={str(n): pose_gaps[n-1] if shared >= n else None for n in HORIZONS},
                max_block_gaps_first_6=[max(axis) for axis in zip(*pose_gaps[:6])] if shared else None,
                first_different_observation_offset_up_to_48=next(
                    (i+1 for i,(a,b) in enumerate(zip(steps_a,steps_b))
                    if a['observation_sha256'] != b['observation_sha256']), None),
                first_different_integration_offset_up_to_48=next(
                    (i+1 for i,(a,b) in enumerate(zip(steps_a,steps_b))
                    if a['integration_sha256'] != b['integration_sha256']), None))


def load_shard(input_root, parent, geometry):
    pin = parent['archive']
    paths = list(input_root.rglob(pin['name']))
    require(len(paths) == 1, 'Expected one original cloud archive')
    path = paths[0]
    with path.open('rb') as stream:
        require(0 < path.stat().st_size == pin['bytes'] <= MAX_PARENT_BYTES
                and hashlib.file_digest(stream, 'sha256').hexdigest() == pin['sha256'],
                'Accepted parent archive changed')
    with tarfile.open(path, 'r|gz') as archive:
        members = tar_members(archive, {'INPUTS.json','THROUGHPUT_RESULT.json',
                                        'PROCESS_MANIFEST.json','PROCESS.tar.gz'}, MAX_PARENT_BYTES)
    source = json.loads(members['INPUTS.json'])
    result = json.loads(members['THROUGHPUT_RESULT.json'])
    require(source['run_id'] == result['run_id'] == parent['run_id']
            and source['binding'] == result['binding'] == parent['binding']
            and source['shard'] == parent['shard']
            and source['runtime']['native_paths'] == geometry['native_paths']
            and result['status'] == 'SCOPED_SCIENTIFIC_SHARD_COMPUTED', 'Parent identity differs')
    plan = {root['root_id']: root for root in source['roots']}
    require(list(plan) == [root['root_id'] for root in result['roots']], 'Original root order differs')
    paths = {}
    for root in result['roots']:
        for head in root['heads']:
            for branch in head['branches']:
                id_, h = root['root_id'], head['head']
                cut = plan[id_]['cut_control']
                arm = branch['arm']
                paths[id_, h, arm] = f'{id_}/head_{h}/A2_BRANCH_{id_}-h{h}-t{cut:03d}_{arm}.jsonl.gz'
    with tarfile.open(fileobj=io.BytesIO(members['PROCESS.tar.gz']), mode='r|gz') as archive:
        journals = tar_members(archive, set(paths.values()), 16*1024**2)
    manifest = json.loads(members['PROCESS_MANIFEST.json'])['files']
    pins = {member['name']: member for member in manifest}
    require(len(pins) == len(manifest), 'Duplicate process manifest row')
    for name, body in journals.items():
        require(len(body) == pins[name]['bytes']
                and hashlib.sha256(body).hexdigest() == pins[name]['sha256'], 'Native journal pin differs')

    findings = []
    for root in result['roots']:
        id_ = root['root_id']
        frozen = plan[id_]
        cut = frozen['cut_control']
        require([head['head'] for head in root['heads']] == frozen['head_order'], 'Original head order differs')
        for head in root['heads']:
            h = head['head']
            arms = {}
            for branch in head['branches']:
                arm = branch['arm']
                journal = records(journals[paths[id_, h, arm]])
                restore, = (row for row in journal if row['kind'] == 'a2_restore')
                terminal, = (row for row in journal if row['kind'] == 'terminal')
                require(terminal == branch and restore['arm'] == arm
                        and restore['schedule_digest'] == branch['schedule_digest'],
                        'Native branch identity differs')
                steps = [row for row in journal if row['kind'] == 'control'][:max(HORIZONS)]
                arms[arm] = restore, steps, branch['status']
            eligible = head['cut_status'] == 'ELIGIBLE'
            require(set(arms) == (set(ARMS) if eligible else set()), 'Unexpected native treatment inventory')
            comparisons = [compare(arms[NEW], arms[arm], cut, geometry, arm) for arm in (FIRST, OLD)] if eligible else []
            findings.append(dict(root_id=id_, head=h, cut_control=cut,
                                 stratum=f"{frozen['nominal_time_epoch']}/{frozen['old_age']}",
                                 primary=frozen['primary_eligible'],
                                 cut_status=head['cut_status'], comparisons=comparisons))
    return findings


def summarize(rows):
    summaries = {}
    for comparator in (FIRST, OLD):
        pairs = [(row['root_id'], pair) for row in rows for pair in row['comparisons']
                 if pair['comparator'] == comparator]
        complete = [(root, pair) for root, pair in pairs if pair['block_gaps']['6'] is not None]
        outcome_pairs = Counter('/'.join(p['statuses']) for _,p in pairs)
        root_signs = {}
        for root, pair in pairs:
            new, baseline = pair['statuses']
            sign = int(new == 'SUCCESS') - int(baseline == 'SUCCESS')
            root_signs.setdefault(root, []).append(sign)
        summaries[comparator] = dict(
            matched_heads=len(pairs), matched_roots=len({root for root,_ in pairs}),
            aligned_counts={str(n): dict(heads=sum(p['block_gaps'][str(n)] is not None for _,p in pairs),
                roots=len({r for r,p in pairs if p['block_gaps'][str(n)] is not None})) for n in HORIZONS},
            outcome_pairs=dict(outcome_pairs),
            short_before_six_pairs=dict(Counter('/'.join(p['statuses']) for _,p in pairs
                if p['shared_controls_up_to_48'] < 6)),
            roots_with_opposite_head_outcomes=sum(-1 in signs and 1 in signs for signs in root_signs.values()),
            equal_first_action_pose_or_hash_disagreements=sum(
                p['delivered_command_gaps_mm'][0] == 0.
                and (p['block_gaps']['1'] != [0.,0.] or p['first_different_integration_offset_up_to_48'] == 1
                     or p['first_different_observation_offset_up_to_48'] == 1)
                for _,p in pairs if p['delivered_command_gaps_mm']),
            equal_schedule_pair_count=sum(not any(p['planned_command_gaps_mm']) for _,p in pairs),
            equal_schedule_divergences_up_to_48=sum(not any(p['planned_command_gaps_mm'])
                and (p['first_different_integration_offset_up_to_48'] is not None
                     or p['first_different_observation_offset_up_to_48'] is not None
                     or p['statuses'][0] != p['statuses'][1]) for _,p in pairs),
            six_control_median_max_command_gap_mm=statistics.median(
                max(p['delivered_command_gaps_mm']) for _,p in complete) if complete else None,
            six_control_median_peak_pose_gap=[statistics.median(p['max_block_gaps_first_6'][i] for _,p in complete)
                for i in range(2)] if complete else None,
            end_of_block_median_pose_gap=[statistics.median(p['block_gaps']['6'][i] for _,p in complete)
                for i in range(2)] if complete else None,
            resolutions={str(e): resolution_counts(complete,e) for e in RESOLUTIONS})
    return summaries


def resolution_counts(complete, e):
    commands = [(root, p) for root,p in complete if max(p['delivered_command_gaps_mm']) >= e]
    xy = [(root,p) for root,p in commands if p['max_block_gaps_first_6'][0] >= e]
    yaw = [(root,p) for root,p in commands if p['max_block_gaps_first_6'][1] >= e]
    response = [(root, p) for root,p in commands
                if p['max_block_gaps_first_6'][0] >= e or p['max_block_gaps_first_6'][1] >= e]
    at24 = [(root,p) for root,p in response if p['block_gaps']['24'] is not None]
    within24 = [(root,p) for root,p in at24 if p['block_gaps']['24'][0] < e and p['block_gaps']['24'][1] < e]
    return {name: dict(heads=len(group), roots=len({root for root,_ in group})) for name,group in (
        ('six_observed_controls',complete),('delivered_above_resolution',commands),
        ('peak_block_xy_gap_above_resolution',xy),('peak_block_yaw_gap_above_resolution',yaw),
        ('peak_block_gap_above_resolution',response),('responders_with_24_observations',at24),
        ('responders_below_resolution_at_24',within24))}


def run(work, inputs, deadline):
    rows = []
    for number, parent in enumerate(inputs['parents'], 1):
        require(number == parent['shard'] and time.monotonic() < deadline, 'Input order or deadline differs')
        rows.extend(load_shard(Path('/kaggle/input'),parent,inputs['pose_geometry']))
    require(len({(row['root_id'],row['head']) for row in rows}) == len(rows) == 64
            and list(dict.fromkeys(row['root_id'] for row in rows)) == inputs['root_ids'],
            'Complete frozen root and head universe required')
    result = dict(status='A2_COMMITMENT_DIAGNOSTIC_COMPLETE',run_id=inputs['run_id'],
        analysis='Retrospective development diagnostic',
        planned_roots=32, planned_head_cuts=64, planned_branch_cells=192,
        observed_branch_journals=sum(3 for row in rows if row['comparisons']),
        cut_dispositions=dict(Counter(row['cut_status'] for row in rows)),
        all_strata=summarize(rows), primary=summarize([row for row in rows if row['primary']]),
        strata={key:summarize([row for row in rows if row['stratum']==key])
                for key in dict.fromkeys(row['stratum'] for row in rows)},
        clustered_unit='physical root; head counts are paired repeated observations',
        no_new_native_controls_queries_or_updates=True, automatic_replay=False)
    require(result['observed_branch_journals'] == 129, 'Original scientific denominator differs')
    for name,value in (('MECHANISM_RESULT.json', result), ('PAIR_DIAGNOSTICS.json', rows)):
        (work/name).write_text(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
    return result
