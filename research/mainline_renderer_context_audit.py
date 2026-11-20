import hashlib,json
import numpy as np
from research.skill_recovery import common
from research.renderer_context import config,runner
from research.teacher_stability.runner import array_hash,camera_hashes
from research.perception_lifecycle.probe import camera_stats

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;child=run/'evaluation';state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run) or common.owner_alive(child):raise ValueError('N17 not complete/released')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256'] or common.sha256_file(child/'RESULT.json')!=state['stages']['evaluation']['sha256']:raise ValueError('N17 parent/child SHA drift')
    result=common.read_json(run/'RESULT.json');_,source=common.episode_unit(cfg['source_run'],'collection',cfg['source_key'])
    with np.load(cfg['window']['path'],allow_pickle=False) as d:reference={k:d[k] for k in d.files}
    rows=[];materials={};physical=[];attempts=[]
    for cell in cfg['cells']:
        row,a=common.episode_unit(child,'cells',cell['id']);fields={k.removeprefix('physical__'):v for k,v in a.items() if k.startswith('physical__')};h=hashlib.sha256()
        for name,value in sorted(fields.items()):h.update(name.encode());h.update(str(value.dtype).encode());h.update(repr(value.shape).encode());h.update(np.ascontiguousarray(value).tobytes())
        if h.hexdigest()!=row['physical_sha256'] or row['cell']!=cell or camera_hashes(a)!=row['camera_hashes']:raise ValueError('N17 physical/cell/camera snapshot drift')
        if not np.array_equal(a['target_actions'],source['action_xy'][:618]) or array_hash(a['target_actions'])!=row['target_actions_sha256']:raise ValueError('N17 target action-source mismatch')
        if not np.array_equal(a['joint_state'],reference['joint_state']):raise ValueError('N17 same target joint input mismatch')
        if cell['warm_history']:
            for index,e in enumerate(cfg['history']):
                old=common.episode_unit(e['source_run'],e['source_stage'],e['source_key'])[1]
                if not np.array_equal(a[f'history_{index}_actions'],old['action_xy']):raise ValueError('N17 warm-history actions differ from fixed input')
        elif any(k.startswith('history_') for k in a):raise ValueError('N17 cold cell has history actions')
        receipt=[]
        for i in range(2):
            frame={c:camera_stats(a[c][i],cfg['camera_health']) for c in ('cam_top','cam_side')}
            if not all(x['healthy'] for x in frame.values()):raise ValueError('N17 unhealthy input pixels')
            receipt.append(frame)
        old_pixels=all(receipt[i][c]['sha256']==cfg['historical_camera_receipts'][i][c]['sha256'] for i in (0,1) for c in ('cam_top','cam_side'))
        old_output=bool(np.array_equal(a['raw16'][1:7],np.asarray(cfg['historical_served_chunk'],dtype=np.float32)))
        saved_pixels=all(np.array_equal(a[c],reference[c]) for c in ('cam_top','cam_side'));saved_output=bool(np.array_equal(a['raw16'],reference['teacher_raw_chunk']))
        if (old_pixels,old_output,saved_pixels,saved_output)!=(row['matches_n14_pixel_hashes'],row['matches_n14_served_chunk'],row['matches_n15_pixels'],row['matches_n15_raw16']):raise ValueError('N17 historical comparison recomputation mismatch')
        forward,output=common.episode_unit(child,'forwards',row['forward_key'])
        if not np.array_equal(output['raw16'],a['raw16']) or forward['input_hashes']!={**camera_hashes(a),'joint_state':array_hash(a['joint_state'])} or forward['teacher_seed']!=cfg['window']['teacher_seed']:raise ValueError('N17 static forward input/output binding drift')
        physical.append(row['physical_sha256']);attempts.append(forward['attempt']);rows.append(row);materials[cell['id']]=a
    if len(set(physical))!=1:raise ValueError('N17 exact target physical pairing failed')
    effects=runner.contrasts(materials);reading=config.decide(cfg,effects)
    if effects!=result['contrasts'] or reading!=result['reading']:raise ValueError('N17 raw factorial decision mismatch')
    ledger=common.read_json(child/'teacher_query_ledger.json');budget=common.read_json(child/'budget_ledger.json')
    if len(attempts)!=4 or len(set(attempts))!=4 or max(attempts)>ledger['attempted_calls'] or ledger['cap_calls']!=6 or ledger['attempted_calls']>6:raise ValueError('N17 attempted query accounting')
    if budget['cap_seconds']!=1200 or budget['spent_seconds']>1200:raise ValueError('N17 active time ceiling')
    report={'status':'PASS','cells_verified':4,'reading':reading,'contrasts':effects,'rows':rows,'physical_state_sha256':physical[0],
        'teacher_queries':ledger,'budget':budget,'scope':cfg['scope']}
    out=common.ROOT/'reports/renderer_context_20261011';common.write_json(out/'N17_RAW_AUDIT.json',report)
    lines=['# N17: extra renderer and prior rendering history','','Four prospective cells replayed the same target actions at exactly paired full physical states and queried the reference once at the same recorded inference seed. The optional auxiliary provider was loaded but not queried; history actions came from immutable N14 receipts.','',
        '| Cell | Pixels match N15 | Raw16 matches N15 | Pixels match N14 hashes | Served chunk matches N14 |','|---|---|---|---|---|']
    for r in rows:lines.append(f"| {r['cell']['id']} | {r['matches_n15_pixels']} | {r['matches_n15_raw16']} | {r['matches_n14_pixel_hashes']} | {r['matches_n14_served_chunk']} |")
    lines+=['','| Factor contrast | Changed top values | Changed side values | Raw16 changed | Served changed | Max served difference (micrometers) |','|---|---:|---:|---|---|---:|']
    for name,e in effects.items():lines.append(f"| {name} | {e['changed_pixel_values']['cam_top']} | {e['changed_pixel_values']['cam_side']} | {e['raw16_changed']} | {e['served_changed']} | {e['max_served_abs_error_m']*1e6:.6f} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}.",'',f"Attempted calls{ledger['attempted_calls']}/6; active time{budget['spent_seconds']:.2f}/1200 seconds.",'',
        '## Scope and decision','', 'This is one reused target state, one fixed sampling seed and four runtime-context observations. It does not test student learning or a recovery success rate. Warm history replays physical actions and camera observations but does not reproduce every old neural forward, allocator event or timing condition. Missing original N14 pixels are not fabricated; matching its hashes is only reported when actually observed.',
        'If no registered factor changes the bank, close this context version and stop expanding renderer checks. Return to a scoped learning/data-source alternative with its own bounded contract. Any observed factor signal requires a separately recorded acquisition runtime and remains neither independent confirmation nor novelty.','']
    (out/'N17_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({k:report[k] for k in ('status','cells_verified','reading')}));return report

if __name__=='__main__':audit()
