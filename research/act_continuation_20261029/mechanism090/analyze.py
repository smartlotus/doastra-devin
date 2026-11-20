"""Offline original ACT four-case mechanism description; never imports runtime code.

Run with C:/Users/28389/anaconda3/python.exe -B <this file>.
Only named local evidence is read; only mechanism090 outputs are written.
"""
from collections import Counter
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/act_continuation_20261029/mechanism090'
WORLD = '.runtime/act_eval_suffix_kaggle_20261026/prospective_mainline003_failure001/cold/native/pusht_r2/world.py'
CONFIG = 'reports/pusht_formal_eval_20261024/suffix001/run/RETURNED/CONFIG.json'
PLAN = 'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json'
INHERIT = 'reports/act_continuation_20261027/recovery351/INHERITANCE002.json'
RECOVERY = 'reports/act_continuation_20261029/science085/RECOVERY_DRAFT.json'
ARCHIVES = 'reports/project_status_20261029/continuation085/act_originals/ARCHIVES.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def load(path):
    return json.loads((ROOT / path).read_bytes())


def ref(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    raw = path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=sha(raw))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def intervals(mask):
    """Inclusive observed-state intervals, not continuous-time interpolation."""
    ids = np.flatnonzero(mask).tolist()
    groups = []
    for i in ids:
        if groups and i == groups[-1][-1] + 1:
            groups[-1][-1] = i
        else:
            groups.append([i, i])
    return groups


def reconcile():
    plan, inherited = load(PLAN), load(INHERIT)
    require(ref(PLAN) == inherited['original_plan'], 'Exact original restore-plan identity')
    c = plan['contract']
    require(c == inherited['contract'], 'Same frozen384 contract, not a different study')
    csha = digest(c)
    require(csha == plan['successor_manifest']['contract_sha256'], 'Original contract digest')
    known = {r['unit']: r for r in inherited['inherited']}
    require(len(known) == 31 and Counter(r['outcome'] for r in known.values()) == {'SUCCESS': 12, 'FAILURE': 19}, '31 accepted measured outcomes')
    original = {u['id'] for u in plan['completed_units']}
    require(len(original) == 7 and original <= set(known), 'Old7 subset of later31')
    original_rows = []
    for unit in sorted(original):
        r = known[unit]
        require(r['kind'] == 'ORIGINAL_COMMIT' and r['outcome'] == 'FAILURE', 'Original7 all committed failures')
        require(ref(r['original']['path']) == r['original'], 'Original COMMIT byte identity')
        commit = load(r['original']['path'])
        require(commit['contract_sha256'] == csha and commit['row'] == r['row'], 'COMMIT identity and inherited row')
        original_rows.append(dict(unit=unit, source=r['original'], trajectory_sha256=commit['files']['TRAJECTORY.json']))
    unknown = set(inherited['unknown'])
    suffix = {u['id'] if isinstance(u, dict) else u for u in inherited['eligible']}
    all_units = {u['id'] for u in c['units']}
    require(len(unknown) == 2 and len(suffix) == 351 and len(all_units) == 384, 'Global partition sizes')
    require(not(set(known)&unknown or set(known)&suffix or unknown&suffix) and all_units == set(known)|unknown|suffix, 'Disjoint exhaustive global384 partition')
    for r in known.values():
        b = c['model_bindings'][r['row']['model_id']]
        require(all(r['row']['identity'][k] == b[k] for k in ('model_id', 'dose', 'seed', 'step', 'checkpoint_sha256', 'normalization_sha256')), 'All31 model binding identity')
    old_open = set(plan['successor_manifest']['historical_unknown'])
    require(old_open <= unknown and len(old_open) == 1, 'Original UNKNOWN preserved')
    rows = []
    for u in c['units']:
        rows.append(dict(u, reconciled_status=known[u['id']]['outcome'] if u['id'] in known else 'UNKNOWN_NO_REPLAY' if u['id'] in unknown else 'HISTORICAL_SUFFIX_EXPOSURE_UNCLEARED', evidence_kind=known[u['id']]['kind'] if u['id'] in known else ''))
    summary = dict(contract_sha256=csha, original_snapshot=dict(measured=7, success=0, failure=7, unknown=1, historical_not_run=376), later_partition=dict(measured=31, success=12, failure=19, unknown=2, historical_suffix=351), original7=original_rows, recovered_additional24=dict(Counter(r['outcome'] for u,r in known.items() if u not in original)), unknown_units=sorted(unknown), suffix_exposure_cleared=inherited['exposure_clearance'], original_ledger_reconstructed=inherited['original_ledger_reconstructed'], denominator=384, new_measurements=0, contract_equal=True, caveat='The accepted later31 index is reconciled through its exact source references and original7 COMMITs; no re-read or reanalysis of its other24 raw archives is claimed. Historical suffix is not proven untouched or eligible for execution.')
    require(summary['suffix_exposure_cleared'] is False, 'No exposure clearance inferred')
    return c, known, rows, summary


def run():
    c, known, matrix, reconciliation = reconcile()
    config = load(CONFIG)
    require(ref(CONFIG) == next(m for m in load(PLAN)['metadata'] if m['path'] == CONFIG), 'Original sealed CONFIG bytes')
    source_paths = {'research/pusht_formal_eval_20261024/evaluate.py': 'research/pusht_formal_eval_20261024/evaluate.py', 'research/act_time_20261021/formal_native.py': 'research/act_time_20261021/formal_native.py', WORLD: 'native/pusht_r2/world.py'}
    sources = []
    for local, sealed in source_paths.items():
        s = ref(local)
        require(s['sha256'] == config['source_sha256'][sealed], 'Pinned runtime source bytes: '+local)
        sources.append(dict(s, original_config_key=sealed))
    draft = load(RECOVERY)
    mapping = load(ARCHIVES)
    expected = {r['unit']: r for r in draft['objects']}
    require(set(mapping) == set(expected) and len(mapping) == 4, 'Exact4 original shifted units')
    output = []
    initial_hashes, initial_pixel_members = [], []
    total = Counter()
    for unit in sorted(mapping):
        e = expected[unit]
        path = Path(mapping[unit]).resolve()
        path.relative_to(ROOT)
        original = ref(path)
        require(original['bytes'] == e['provider']['bytes'] and original['sha256'] == e['provider']['sha256'], 'Full original archive bytes')
        with tarfile.open(path, 'r:*') as tar:
            members = tar.getmembers()
            names = {'OPEN.json', 'OPEN_PROVIDER.json', 'INITIAL.json', 'INITIAL_PIXELS.npz', 'TRAJECTORY.json', 'EVENTS.jsonl', 'PIXELS.npz', 'RESULT.json'}
            require(len(members) == 8 and {m.name for m in members} == names and all(m.isfile() for m in members), 'Exact safe archive inventory')
            # No extraction or runtime imports. Pixel arrays are not decoded.
            selected = ['OPEN.json', 'INITIAL.json', 'INITIAL_PIXELS.npz', 'TRAJECTORY.json', 'EVENTS.jsonl', 'RESULT.json']
            raw = {n: tar.extractfile(n).read() for n in selected}
        member_sha = {n: sha(v) for n,v in raw.items()}
        for n in selected:
            if n in e['expected_members']:
                require(member_sha[n] == e['expected_members'][n], 'Original COMMIT member: '+n)
        opened, initial, trajectory, result = [json.loads(raw[n]) for n in ('OPEN.json', 'INITIAL.json', 'TRAJECTORY.json', 'RESULT.json')]
        require(opened['contract_sha256'] == reconciliation['contract_sha256'] and opened['unit'] == unit, 'Original OPEN contract')
        # Original ledger COMMIT adds status to the stored row; archive RESULT
        # predates that ledger annotation. Require exactly that single addition.
        require(dict(result, status=result['outcome']) == known[unit]['row'] and result['outcome'] == 'FAILURE' and result['truncated'], 'Exact accepted RESULT plus ledger status annotation')
        states, actions = trajectory['states'], np.asarray(trajectory['actions'], dtype=np.float64)
        require(len(states) == 1001 and actions.shape == (1000,2) and np.isfinite(actions).all(), '1000 controls/1001 states')
        require(states[0] == initial and digest(initial) == result['initial_sha256'], 'Actual initial state')
        initial_hashes.append(digest(initial)); initial_pixel_members.append(member_sha['INITIAL_PIXELS.npz'])
        d = np.array([math.dist(s['block_xy'],s['target_xy']) for s in states])
        y = np.array([abs(math.degrees(math.atan2(math.sin(s['block_yaw']-s['target_yaw']),math.cos(s['block_yaw']-s['target_yaw'])))) for s in states])
        require(np.isfinite(d).all() and np.isfinite(y).all(), 'Finite reconstructed geometry')
        d_error = float(np.max(np.abs(d-np.array([s['dxy'] for s in states]))))
        y_error = float(np.max(np.abs(y-np.array([s['yaw_error_deg'] for s in states]))))
        require(d_error < 1e-12 and y_error < 1e-10, 'Independent geometry agrees')
        p, o = d <= .015, y <= 5
        require(not np.any(p&o), 'Zero joint pose hits')
        def point(j):
            s = states[j]
            return dict(state_index=int(j), dxy_m=float(d[j]), yaw_error_deg=float(y[j]), normalized_max=float(max(d[j]/.015,y[j]/5)), elapsed_sim_seconds=float(s['time']-states[0]['time']), block_xy=s['block_xy'], target_xy=s['target_xy'], block_yaw=s['block_yaw'], target_yaw=s['target_yaw'], ee_xy=s['ee_xy'], mocap_xy=s['mocap_xy'], joint_state=s['joint_state'])
        def spans(mask):
            return [dict(start=a,end=b,count=b-a+1,enter_bracket=None if a==0 else [a-1,a],exit_bracket=None if b==1000 else [b,b+1],start_geometry=point(a),end_geometry=point(b)) for a,b in intervals(mask)]
        # Auxiliary retrospective distance to the success rectangle. Thresholds remain unchanged.
        score=np.maximum(d/.015,y/5)
        closest = int(np.argmin(score))
        mocap = np.array([s['mocap_xy'] for s in states[1:]],dtype=np.float64)
        exact = np.all(actions == mocap,axis=1)
        require(bool(exact.all()), 'Exact original action[i] == next-state[i+1].mocap_xy')
        require(np.array_equal(actions,actions.astype(np.float32).astype(np.float64)), 'Recorded actions are float32 exactly represented as JSON numbers')
        trace = trajectory['trace']; predictions=trajectory['predictions']
        require(len(trace)==1000 and len(predictions)==167, 'H6 trace and predictions lengths')
        served = np.array([t['action_xy_m'] for t in trace],dtype=np.float64)
        require(np.array_equal(served.astype(np.float32),actions.astype(np.float32)), 'Trace unnormalization matches executed float32 action')
        offsets=Counter()
        for j,t in enumerate(trace):
            start,offset=(j//6)*6,j%6
            pred=predictions[j//6]
            require(t['t']==j and t['episode']==unit and t['arm']=='ACT_H6' and t['query_count']==j//6+1 and pred['s']==start, 'H6 absolute sequence advancement')
            require(t['contributions']==[dict(s=start,j=offset,weight=1.0,prediction=pred['chunk'][offset])], 'H6 exact source contribution')
            require(np.allclose(t['normalized_action'],pred['chunk'][offset],rtol=2e-6,atol=2e-6), 'H6 normalized action')
            offsets[offset]+=1
        pos_ids=np.flatnonzero(p); yaw_ids=np.flatnonzero(o)
        nearest_pair = min(((abs(int(a)-int(b)),int(a),int(b)) for a in pos_ids for b in yaw_ids),default=None)
        changes=[j for j in range(1,1001) if math.dist(states[j]['block_xy'],states[j-1]['block_xy'])>1e-9 or abs(math.atan2(math.sin(states[j]['block_yaw']-states[j-1]['block_yaw']),math.cos(states[j]['block_yaw']-states[j-1]['block_yaw'])))>1e-9]
        last_change=max(changes,default=0)
        # EE response is reported separately; command-target equality is not a tracking claim.
        ee=np.array([s['ee_xy'] for s in states[1:]])
        ee_gap=np.linalg.norm(ee-mocap,axis=1)
        row=dict(unit=unit,original_archive=original,original_member_sha256=member_sha,model_identity=result['identity'],controls=1000,states=1001,query_count=167,position_state_count=int(p.sum()),yaw_state_count=int(o.sum()),joint_success_state_count=int((p&o).sum()),position_intervals=spans(p),yaw_intervals=spans(o),closest_position=point(int(np.argmin(d))),closest_yaw=point(int(np.argmin(y))),closest_joint_normalized_max=point(closest),closest_joint_metric='argmin over observed states of max(dxy/0.015,yaw_error_deg/5), first tie; descriptive, not a replacement success definition',nearest_tolerance_states=None if nearest_pair is None else dict(gap_controls=nearest_pair[0],position_state=nearest_pair[1],yaw_state=nearest_pair[2]),initial=point(0),final=point(1000),category='both_tolerances_seen_but_never_simultaneous' if p.any() and o.any() else 'never_entered_position_tolerance' if not p.any() else 'position_reached_orientation_never_within_tolerance',independent_geometry_max_error=dict(dxy_m=d_error,yaw_deg=y_error),command_comparison=dict(indexing='actions[i] versus states[i+1].mocap_xy, i=0..999',comparison='float64 exact equality of parsed original JSON values; no tolerance and no rounding',exact_rows=int(exact.sum()),total_rows=1000,max_abs_error_m=float(np.max(np.abs(actions-mocap))),trace_to_executed_float32_exact=True,trace_to_executed_float64_max_abs_error_m=float(np.max(np.abs(served-actions))),h6_offset_counts={str(k):v for k,v in offsets.items()}),ee_tracking_gap_m=dict(median=float(np.median(ee_gap)),maximum=float(np.max(ee_gap))),last_block_change_state_at_1e9=last_change,terminal_block_unchanged_controls_at_1e9=1000-last_change,counters=trajectory['counters'])
        output.append(row); total.update(controls=1000,states=1001,queries=167,exact_action_next_mocap_rows=int(exact.sum()))
    require(len(set(initial_hashes))==len(set(initial_pixel_members))==1, 'Actual4 paired initial and original pixel archive identity')
    return dict(status='COMPLETE_ORIGINAL_FOUR_CASE_DESCRIPTIVE_MECHANISM',scope='root2036103200/target_x_p030 only; no new measurement or causal/dose inference',thresholds=dict(dxy_m=.015,yaw_error_deg=5,comparison='both <= at the same observed state',stopping='first joint pose reach; no hold10 claim',dxy='Euclidean block_xy minus target_xy, meters',yaw='abs(degrees(atan2(sin(block_yaw-target_yaw),cos(block_yaw-target_yaw))))'),runtime_sources=sources,metadata_sources=[ref(p) for p in [PLAN,INHERIT,CONFIG,RECOVERY,ARCHIVES,'reports/project_status_20261029/continuation085/act_originals/RESULT.json','reports/project_status_20261028/continuation_1140/REPORT.md','reports/project_status_20261028/act_behavior_mechanism001/RESULT.json',Path(__file__)]],actual_four_initial_state_and_initial_pixel_member_pair_verified=True,totals=dict(total),reconciliation=reconciliation,rows=output,new_provider_calls=0,new_model_calls=0,new_native_calls=0,new_optimizer_updates=0),matrix


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true',help='Recompute and compare existing outputs without writing')
    args=parser.parse_args()
    value,matrix=run()
    if args.verify_only:
        require(value == load(OUT/'RESULT.json'), 'Recomputed RESULT unchanged')
        require(value['reconciliation'] == load(OUT/'RECONCILIATION.json'), 'Recomputed reconciliation unchanged')
        with (OUT/'GLOBAL_MATRIX.csv').open(encoding='utf8',newline='') as f:
            actual=list(csv.DictReader(f))
        require(actual == [{k:str(v) for k,v in r.items()} for r in matrix], 'Recomputed384 matrix unchanged')
        print(json.dumps(dict(verification='PASS',totals=value['totals'],global_status_counts=dict(Counter(r['reconciled_status'] for r in matrix)))))
        return
    OUT.mkdir(parents=True,exist_ok=True)
    for name,obj in [('RESULT.json',value),('RECONCILIATION.json',value['reconciliation'])]:
        with (OUT/name).open('x',encoding='utf8') as f:
            json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
    with (OUT/'GLOBAL_MATRIX.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(matrix[0]));writer.writeheader();writer.writerows(matrix)
    print(json.dumps(dict(status=value['status'],totals=value['totals'],cases=[dict(model=r['unit'].split('/')[-1],position_intervals=[[s['start'],s['end']] for s in r['position_intervals']],yaw_intervals=[[s['start'],s['end']] for s in r['yaw_intervals']],closest_joint=r['closest_joint_normalized_max'],command=r['command_comparison']) for r in value['rows']]),indent=2))


if __name__=='__main__':
    main()
