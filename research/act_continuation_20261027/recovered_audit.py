"""Read original recovered ACT objects in memory; never extract or execute members."""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
import numpy as np
from . import integration as m
from .audit import audit, digest
from .recovery_readonly import identities, checked_row

EPISODE_FILES = {'OPEN.json','OPEN_PROVIDER.json','INITIAL.json','INITIAL_PIXELS.npz',
                 'TRAJECTORY.json','EVENTS.jsonl','PIXELS.npz','RESULT.json'}
QUAL_FILES = {'OPEN.json','RESULT.json','NEURAL_EVENTS.jsonl','native/NATIVE_LEDGER.json',
              'native/OPENED.json','native/PHASE_EXIT.json','native/RESULT.json'}
PACKET=m.ROOT/'reports/act_eval_suffix_kaggle_20261026/prospective_mainline004_prefix_order/prepared005/input/SOURCE_PACKET.tar.bin'


def require(condition, label):
    if not condition:
        raise ValueError(label)


def members(path, names):
    with tarfile.open(path) as archive:
        rows = archive.getmembers()
        require(len(rows) == len(names) and {r.name for r in rows} == names and
                all(r.isfile() and r.size <= 16*1024**2 for r in rows), 'Exact original archive inventory')
        return {r.name: archive.extractfile(r).read() for r in rows}


def original_stats():
    with tarfile.open(PACKET) as source:
        config=json.load(source.extractfile('CONFIG.json'))
        bound=config['models']['24_7101']['data_manifest']
        body=source.extractfile(bound['path']).read()
        require(len(body)==bound['bytes'] and m.sha(body)==bound['sha256'], 'Original data manifest')
        return json.loads(body)['stats']


def finite(value):
    if isinstance(value,dict):return all(finite(x) for x in value.values())
    if isinstance(value,list):return all(finite(x) for x in value)
    return not isinstance(value,(int,float)) or math.isfinite(value)


def geometric_hit(state):
    distance=math.hypot(state['block_xy'][0]-state['target_xy'][0],state['block_xy'][1]-state['target_xy'][1])
    delta=state['block_yaw']-state['target_yaw']
    yaw=abs(math.degrees(math.atan2(math.sin(delta),math.cos(delta))))
    require(math.isclose(distance,state['dxy'],rel_tol=1e-12,abs_tol=1e-12)
            and math.isclose(yaw,state['yaw_error_deg'],rel_tol=1e-12,abs_tol=1e-10), 'Independent recorded-pose metric reconstruction')
    return distance<=.015 and yaw<=5


def episode(raw, unit, contract, listed, stats=None):
    stats=original_stats() if stats is None else stats
    value = {name:json.loads(raw[name]) for name in
             ('OPEN.json','OPEN_PROVIDER.json','INITIAL.json','TRAJECTORY.json','RESULT.json')}
    row, trace, initial = value['RESULT.json'], value['TRAJECTORY.json'], value['INITIAL.json']
    require(finite(trace) and finite(row) and finite(initial), 'Finite original state/action/trace')
    stats_hash=m.sha(json.dumps(stats,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
    require(stats_hash==row['identity']['normalization_sha256'], 'Original full normalization digest')
    require(value['OPEN.json'] == dict(unit=unit['id'],contract_sha256=digest(contract),status='OPEN'), 'Exact OPEN')
    require(all(row.get(k) == v for k,v in unit.items()), 'Exact unit')
    require(row['identity'] == {k:contract['model_bindings'][unit['model_id']][k]
            for k in ('model_id','dose','seed','step','checkpoint_sha256','normalization_sha256')}, 'Checkpoint identity')
    provider = value['OPEN_PROVIDER.json']
    expected_open = listed.get(provider['file_id'])
    require(expected_open is not None and expected_open['kind']=='OPEN' and expected_open['unit']==unit['id']
            and all(provider.get(k)==expected_open[k] for k in ('generation','sha256','bytes'))
            and provider['sha256']==m.sha(raw['OPEN.json']) and provider['bytes']==len(raw['OPEN.json'])
            and provider['tier']=='PROVIDER_API_FULL_BYTE_SHA256_READBACK', 'Original embedded OPEN proof')
    n = row['steps']
    require(type(n) is int and 0 <= n <= contract['max_controls'], 'Finite original controls')
    require(len(trace['actions'])==n and len(trace['states'])==n+1 and len(trace['trace'])==n
            and len(trace['predictions'])==(n+5)//6, 'Trajectory lengths')
    expected = dict(control_entered=n,control_returned=n,physics_reserved=50*n,
        physics_returned=50*n,served_action=n,query_entered=(n+5)//6,query_returned=(n+5)//6,
        reset_entered=1,reset_returned=1,environment_construct_entered=1,environment_construct_returned=1)
    require(trace['counters']==row['counters'] and all(row['counters'].get(k,0)==v for k,v in expected.items()), 'Original action/query counters')
    lines = raw['EVENTS.jsonl'].splitlines(keepends=True)
    require(all(line.endswith(b'\n') for line in lines), 'Complete event lines')
    events = [json.loads(line) for line in lines]
    require(events and events[-1]['counts']==row['counters'], 'Last event counters')
    observed = Counter(event['kind'] for event in events)
    require(all(observed[k]==v for k,v in expected.items() if not k.startswith('physics_')), 'Event recount')
    reservations=[event['value'] for event in events if event['kind']=='native_reservation']
    totals=Counter()
    for reservation in reservations:
        totals.update(reservation['values'])
    require(dict(totals)==reservations[-1]['charged'] and dict(totals)==dict(
        model_constructors=1,data_constructors=2,scientific_reset=1,forward_calls=1,
        renderer_constructors=1,renders=2*(n+1),live_controls=n,live_physics=50*n), 'Original native charged costs')
    require(trace['states'][0]==initial and digest(initial)==row['initial_sha256'], 'Initial state identity')
    hits=[geometric_hit(state) for state in trace['states']]
    expected_outcome = 'INVALID_INITIAL' if hits[0] else ('SUCCESS' if hits[-1] else 'FAILURE')
    require(row['outcome']==expected_outcome and row['success']==(expected_outcome=='SUCCESS'), 'Original success rule')
    require(not any(hits[1:-1]), 'First pose reach stopping rule')
    if expected_outcome=='FAILURE':
        require(n==1000 and row['truncated'] is True, 'Full failed horizon')
    for index, event in enumerate(trace['trace']):
        require(event['t']==index and event['episode']==unit['id'] and event['arm']=='ACT_H6', 'Trace identity')
        prediction=trace['predictions'][index//6]
        start=(index//6)*6; offset=index-start
        require(prediction['s']==start and event['query_count']==index//6+1
                and len(prediction['chunk'])==16 and np.asarray(prediction['chunk']).shape==(16,2)
                and np.isfinite(prediction['chunk']).all()
                and prediction['valid']==[start+j<contract['max_controls'] for j in range(16)], 'Frozen H6 prediction schedule')
        require(event['contributions']==[dict(s=start,j=offset,weight=1.0,prediction=prediction['chunk'][offset])]
                and np.allclose(event['normalized_action'],prediction['chunk'][offset],rtol=2e-6,atol=2e-6)
                and np.allclose(event['reconstructed'],prediction['chunk'][offset],rtol=2e-6,atol=2e-6), 'Absolute-time H6 reconstruction')
        require(np.array_equal(np.asarray(event['action_xy_m'],dtype=np.float32),
                               np.asarray(trace['actions'][index],dtype=np.float32)), 'Served action reconstruction')
        denormalized=[event['normalized_action'][d]*stats['action']['std'][d]+stats['action']['mean'][d] for d in range(2)]
        require(np.allclose(denormalized,event['action_xy_m'],rtol=0,atol=1e-12)
                and np.asarray(trace['actions'][index]).shape==(2,)
                and np.isfinite(trace['actions'][index]).all() and np.abs(trace['actions'][index]).max()<=1,
                'Frozen action denormalization and no-clipping legal ABSXY')
        require(np.array_equal(np.asarray(trace['states'][index+1]['mocap_xy'],dtype=np.float32),
                               np.asarray(trace['actions'][index],dtype=np.float32)), 'Native mocap consumed exact action')
    require([event['value'] for event in events if event['kind']=='served_action']==trace['trace']
            and [event['value'] for event in events if event['kind']=='post_action_state']==trace['states'][1:], 'Raw events match trajectory arrays')
    with np.load(io.BytesIO(raw['INITIAL_PIXELS.npz']),allow_pickle=False) as pixels:
        require(set(pixels.files)=={'cam_top','cam_side'}, 'Initial cameras')
        require(hashlib.sha256(b''.join(pixels[k].tobytes() for k in ('cam_top','cam_side'))).hexdigest()==row['initial_pixels_sha256'], 'Initial pixel digest')
        with np.load(io.BytesIO(raw['PIXELS.npz']),allow_pickle=False) as endpoints:
            require(set(endpoints.files)=={'initial_cam_top','initial_cam_side','final_cam_top','final_cam_side'}, 'Endpoint cameras')
            require(all(np.array_equal(pixels[k],endpoints['initial_'+k]) for k in pixels.files), 'Endpoint initial pixels')
    return dict(unit=unit['id'], outcome=row['outcome'], steps=n, counters=row['counters'],
        native_charged=dict(totals),native_last_recorded_confirmed=reservations[-1]['confirmed'],
        pose_metrics_recomputed=True,normalization_stats_sha256=stats_hash,
        initial_sha256=row['initial_sha256'], initial_pixels_sha256=row['initial_pixels_sha256'],
        initial_dxy=initial['dxy'],final_dxy=trace['states'][-1]['dxy'],
        initial_yaw_deg=initial['yaw_error_deg'],final_yaw_deg=trace['states'][-1]['yaw_error_deg'],
        original_commit_present=False, interpretation='COMPLETE_ARCHIVE_CONTENT_VALIDATED_NOT_ORIGINAL_LEDGER_COMMIT')


def run(base, listing_path):
    bases=[Path(x).resolve() for x in base] if isinstance(base,(list,tuple)) else [Path(base).resolve()]
    context, expected = identities()
    exposure = audit()
    plan = json.loads((m.ROOT/'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json').read_bytes())
    m.pinned(PACKET,exposure['source_packet_sha256'])
    stats=original_stats()
    listing_path = Path(listing_path)
    listing = json.loads(listing_path.read_bytes())
    require(listing['context']==context, 'Listing context')
    original_listing = json.loads(m.pinned(listing_path.with_name('LISTING.private.json'),listing['raw_sha256']))
    candidates = [row for raw in original_listing['files'] if (row:=checked_row(raw,expected))]
    require(candidates==listing['candidates'], 'Original listing matches summary')
    listed = {row['file_id']:row for row in candidates}
    units = {u['id']:u for u in exposure['potential_units']}
    result = dict(status='OFFLINE_RECOVERED_CONTENT_AUDIT', context=context, objects=[],
        qualification=None, episodes=[], opens=[], next_legal_case=None,
        scientific_matrix_complete=False, original_ledger_reconstructed=False)
    seen_ids=set()
    for receipt_path in sorted(p for base in bases for p in base.glob('*/READBACK.json')):
        receipt = json.loads(receipt_path.read_bytes())
        row = receipt['object']
        require(receipt['context']==context and listed.get(row['file_id'])==row, 'Exact listed readback identity')
        require(row['file_id'] not in seen_ids, 'Duplicate original object')
        seen_ids.add(row['file_id'])
        path = receipt_path.with_name('ORIGINAL.bin')
        raw_bytes = m.pinned(path,row['sha256'])
        require(len(raw_bytes)==row['bytes'], 'Readback byte count')
        result['objects'].append(dict(path=path.relative_to(m.ROOT).as_posix(), **row))
        if row['kind']=='OPEN':
            require(json.loads(raw_bytes)==dict(unit=row['unit'],contract_sha256=exposure['contract_sha256'],status='OPEN'), 'Standalone OPEN')
            result['opens'].append(row['unit'])
        elif row['kind']=='RESULT':
            raw = members(path,EPISODE_FILES)
            checked = episode(raw,units[row['unit']],plan['contract'],listed,stats)
            checked['member_sha256']={name:m.sha(body) for name,body in raw.items()}
            result['episodes'].append(checked)
        else:
            raw = members(path,QUAL_FILES)
            q = json.loads(raw['RESULT.json'])
            require(q['contract_sha256']==digest(plan['contract']) and q['decision_sha256']==digest(plan['decision'])
                    and q['status']=='FOUR_MODEL_NATIVE_PREFIX_PASS', 'Original qualification result')
            require(q['counts']==dict(query_entered=4,query_returned=4,served_action=4)
                    and q['formal_units_opened']==q['optimizer_updates']==q['native_output_actions_executed']==0, 'Qualification costs')
            require(q['source_result_sha256']==m.sha(raw['native/RESULT.json']), 'Qualification native result source')
            neural=[json.loads(line) for line in raw['NEURAL_EVENTS.jsonl'].splitlines()]
            require(dict(Counter(event['kind'] for event in neural))==q['counts']
                    and neural[-1]['counts']==q['counts'], 'Qualification neural events')
            require(set(q['models'])==set(plan['contract']['model_bindings']), 'Qualification model set')
            for name,model in q['models'].items():
                require(model['executed_on_native'] is False and model['identity']=={
                    k:plan['contract']['model_bindings'][name][k] for k in
                    ('model_id','dose','seed','step','checkpoint_sha256','normalization_sha256')}, 'Qualification model identity')
            require(row['generation']==exposure['qualification_generation_search_only'], 'Actual004 qualification deployment generation')
            native = json.loads(raw['native/NATIVE_LEDGER.json'])
            opened=json.loads(raw['native/OPENED.json']);closed=json.loads(raw['native/PHASE_EXIT.json'])
            require(opened['pid']==closed['pid']==679 and opened['contract_id']==closed['contract_id']
                    and native['pending'] is None, 'Original004 native phase')
            result['qualification']=dict(counts=q['counts'],native=native,pid=opened['pid'],
                started_wall=opened['started_wall'],exited_phase_wall=closed['exited_phase_wall'],
                source_result_sha256=q['source_result_sha256'],
                member_sha256={name:m.sha(body) for name,body in raw.items()},
                attribution='EXACT004_DEPLOYMENT_GENERATION_AND_WORKER_PID; NOT_RESOURCE_RELEASE')
    pairs={}
    for row in result['episodes']:
        key=row['unit'].rsplit('/',1)[0]
        value=(row['initial_sha256'],row['initial_pixels_sha256'])
        require(key not in pairs or pairs[key]==value, 'Recovered paired initial states/pixels')
        pairs[key]=value
    result['validated_episode_counts']=dict(Counter(row['outcome'] for row in result['episodes']))
    result['validated_episode_costs']={k:sum(row['counters'].get(k,0) for row in result['episodes'])
        for k in ('control_entered','physics_reserved','query_entered')}
    native_total=Counter()
    for row in result['episodes']:native_total.update(row['native_charged'])
    result['validated_episode_native_charged']=dict(native_total)
    result['listed_candidate_count']=len(candidates)
    result['downloaded_verified_object_count']=len(result['objects'])
    result['listed_objects_not_in_this_snapshot']=len(candidates)-len(result['objects'])
    episode_ids={row['unit'] for row in result['episodes']}
    ordered=[unit['id'] for unit in exposure['potential_units']]
    open_only=set(result['opens'])-episode_ids
    result['prefix_analysis']=dict(
        results_are_exact_first24=episode_ids==set(ordered[:24]),
        opens_are_exact_first25=set(result['opens'])==set(ordered[:25]),
        additional_unknown_open=sorted(open_only),
        later351_ordered_ids=ordered[25:],
        later351_sha256=digest(ordered[25:]),
        disposition='SOURCE_SEQUENTIAL_STOP_PLUS_COMPLETE_LISTING_SUPPORTS_BOUNDARY; NO_ABSENCE_ONLY_CLEARANCE',
        next_legal_case=None)
    packet=PACKET
    m.pinned(packet,exposure['source_packet_sha256'])
    with tarfile.open(packet) as source:
        config=json.load(source.extractfile('CONFIG.json'))
        names=['research/act_eval_suffix_20261024/'+name+'.py' for name in ('evaluate','worker','continuation')]
        names += ['research/pusht_formal_eval_20261024/'+name+'.py' for name in ('ledger','persistence')]
        names += ['research/act_time_20261021/'+name+'.py' for name in ('formal_native','serving')]
        pins={}
        for name in names:
            body=source.extractfile(name).read()
            require(m.sha(body)==config['source_sha256'][name] and body==(m.ROOT/name).read_bytes(), 'Original sequential source identity')
            pins[name]=m.sha(body)
        native=json.load(source.extractfile('native/MANIFEST.json'))
        world=source.extractfile('native/'+native['entry']).read()
        require(m.sha(world)==native['files'][native['entry']]=='3b99763c42cf0352d1d27f7db49b5d68e7bf050974a2488581f10e7ae390107e', 'Original WorldA metric/action semantics')
        pins['native/'+native['entry']]=m.sha(world)
    result['sequential_source_sha256']=pins
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,action='append',required=True);p.add_argument('--listing',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    output=a.output.resolve();output.relative_to(m.REPORT.resolve())
    value=run(a.base,a.listing)
    with output.open('x',encoding='utf8') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    print(json.dumps({k:value[k] for k in ('status','validated_episode_counts','validated_episode_costs','downloaded_verified_object_count','next_legal_case')}))
