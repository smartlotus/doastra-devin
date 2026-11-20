"""Recompute N16 paired pixels, physical snapshots and raw/served comparisons."""
import hashlib,json
import numpy as np
from research.skill_recovery import common
from research.teacher_stability import config,runner
from research.perception_lifecycle.probe import camera_stats

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;child=run/'evaluation';state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run) or common.owner_alive(child):raise ValueError('N16 not complete/released')
    result=common.read_json(run/'RESULT.json')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256'] or result['contract_digest']!=cfg['digest']:raise ValueError('N16 parent identity drift')
    if common.sha256_file(child/'RESULT.json')!=state['stages']['evaluation']['sha256']:raise ValueError('N16 child receipt SHA drift')
    within=historical=True;static=[];attempts=[]
    for chosen in cfg['windows']:
        pair,arrays=common.episode_unit(child,'pairs',str(chosen['step']));outputs=[arrays['raw16_0'],arrays['raw16_1']]
        with np.load(chosen['path'],allow_pickle=False) as d:reference={k:d[k] for k in d.files}
        inputs={**runner.camera_hashes(reference),'joint_state':runner.array_hash(reference['joint_state'])}
        if pair['input_hashes']!=inputs or pair['teacher_seed']!=chosen['teacher_seed']:raise ValueError('N16 pair input binding drift')
        for index,key in enumerate(pair['forward_keys']):
            row,data=common.episode_unit(child,'forwards',key)
            if row['input_hashes']!=inputs or row['teacher_seed']!=chosen['teacher_seed'] or row['process']!=pair['process'] or not np.array_equal(data['raw16'],outputs[index]):raise ValueError('N16 same-process forward/pair drift')
            if runner.array_hash(data['raw16'])!=row['raw16_sha256']:raise ValueError('N16 raw forward SHA')
            attempts.append(row['attempt'])
        duplicate=runner.comparison(*outputs);vs=[runner.comparison(reference['teacher_raw_chunk'],x) for x in outputs]
        within &= duplicate['raw16_exact'];historical &= all(x['raw16_exact'] for x in vs)
        static.append({'step':chosen['step'],'duplicate':duplicate,'versus_saved':vs})
    source=common.episode_unit(cfg['source_run'],'collection',cfg['source_key'])[1]
    reference_cfg=next(w for w in cfg['windows'] if w['step']==618)
    with np.load(reference_cfg['path'],allow_pickle=False) as d:reference={k:d[k] for k in d.files}
    replays=[];states=[]
    for index in range(cfg['replay_instances']):
        row,images=common.episode_unit(child,'rendering',f'render_{index}')
        if not np.array_equal(images['replayed_actions'],source['action_xy'][:618]) or runner.array_hash(images['replayed_actions'])!=row['replayed_actions_sha256']:raise ValueError('N16 replay action-source mismatch')
        if not np.array_equal(images['joint_state'],reference['joint_state']):raise ValueError('N16 replay joint input differs from archived state')
        h=hashlib.sha256()
        fields={k.removeprefix('physical__'):v for k,v in images.items() if k.startswith('physical__')}
        for name,value in sorted(fields.items()):
            h.update(name.encode());h.update(str(value.dtype).encode());h.update(repr(value.shape).encode());h.update(np.ascontiguousarray(value).tobytes())
        if h.hexdigest()!=row['physical_sha256'] or runner.camera_hashes(images)!=row['camera_hashes']:raise ValueError('N16 snapshot/pixel SHA drift')
        states.append(row['physical_sha256'])
        for camera in ('cam_top','cam_side'):
            if not all(camera_stats(frame,cfg['camera_health'])['healthy'] for frame in images[camera]):raise ValueError('N16 unhealthy saved camera')
        forward,output=common.episode_unit(child,'forwards',f'replay_{index}')
        if forward['input_hashes']!={**runner.camera_hashes(images),'joint_state':runner.array_hash(images['joint_state'])} or forward['teacher_seed']!=reference_cfg['teacher_seed']:raise ValueError('N16 replay forward binding drift')
        if runner.array_hash(output['raw16'])!=forward['raw16_sha256']:raise ValueError('N16 replay output SHA')
        attempts.append(forward['attempt'])
        differences={camera:{'changed_values':int(np.count_nonzero(images[camera]!=reference[camera])),
            'max_uint8_difference':int(np.abs(images[camera].astype('int16')-reference[camera].astype('int16')).max())} for camera in ('cam_top','cam_side')}
        replays.append({'instance':index,'pixels_versus_archived':differences,'output_versus_archived':runner.comparison(reference['teacher_raw_chunk'],output['raw16'])})
    if len(set(states))!=1:raise ValueError('N16 replay physical instances not identical')
    render_change=any(v['changed_values'] for r in replays for v in r['pixels_versus_archived'].values())
    output_change=any(not r['output_versus_archived']['raw16_exact'] for r in replays)
    reading=config.decide(cfg,bool(within),bool(historical),bool(render_change),bool(output_change))
    if reading!=result['reading'] or static!=result['static'] or replays!=result['replay_comparisons']:raise ValueError('N16 raw comparison/reading mismatch')
    ledger=common.read_json(child/'teacher_query_ledger.json');budget=common.read_json(child/'budget_ledger.json')
    if len(attempts)!=7 or len(set(attempts))!=7 or max(attempts)>ledger['attempted_calls'] or ledger['cap_calls']!=9 or ledger['attempted_calls']>9:raise ValueError('N16 attempted query accounting')
    if budget['cap_seconds']!=900 or budget['spent_seconds']>900:raise ValueError('N16 active time budget')
    report={'status':'PASS','fixed_input_pairs_verified':2,'replay_observations_verified':3,'teacher_calls_committed':7,'reading':reading,'static':static,'replay':replays,
        'teacher_queries':ledger,'budget':budget,'physical_state_sha256':states[0],'scope':cfg['scope']}
    out=common.ROOT/'reports/teacher_stability_20261011';common.write_json(out/'N16_RAW_AUDIT.json',report)
    lines=['# N16: fixed-input teacher stability and native camera replay','','Two exact archived input/seed pairs and three freshly captured, exactly paired physical-state windows were audited. All planned forwards, pixel/action bindings and cumulative ceilings passed recomputation. No student was trained and no recovery episode was retried.','',
        '| Archived step | Duplicate raw16 exact | Duplicate served exact | Max duplicate served error (micrometers) | Both match saved raw16 |','|---|---|---|---:|---|']
    for v in static:
        c=v['duplicate'];lines.append(f"| {v['step']} | {c['raw16_exact']} | {c['served_exact']} | {c['max_served_abs_error_m']*1e6:.6f} | {all(x['raw16_exact'] for x in v['versus_saved'])} |")
    lines+=['','| Replay instance | Changed top values | Changed side values | Max served error vs archived (micrometers) |','|---|---:|---:|---:|']
    for v in replays:lines.append(f"| {v['instance']} | {v['pixels_versus_archived']['cam_top']['changed_values']} | {v['pixels_versus_archived']['cam_side']['changed_values']} | {v['output_versus_archived']['max_served_abs_error_m']*1e6:.6f} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}.",'',f"Attempts{ledger['attempted_calls']}/9; active time{budget['spent_seconds']:.2f}/900 seconds.",
        '', '## Limits and next decision','', 'Exact raw16 equality is distinct from equality of the executed six-action slice. These are two failure-case windows at recorded inference seeds and three new rendering observations; no general teacher recovery rate, student learning or novelty is established. The old N14 RGB history was not available and is not reconstructed here.',
        'Use the separate input-repeat, historical-match and pixel-variation dimensions to choose the next smallest useful intervention. A stable bank does not erase the earlier trajectory discrepancy. No additional seeds/calls or N15 training are admitted by changing this reading.','']
    (out/'N16_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','reading','teacher_calls_committed')}));return report

if __name__=='__main__':audit()
