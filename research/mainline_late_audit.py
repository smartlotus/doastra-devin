"""CPU audit of paired late-state snapshots, prefix dynamics and recovery outcomes."""
import hashlib,json
import numpy as np
from research.skill_recovery import common
from research.late_reachability import config
from research import lane_provenance

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;child=run/'evaluation';state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run) or common.owner_alive(child):raise ValueError('N14 not complete/released')
    result=common.read_json(run/'RESULT.json')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256'] or result['contract_digest']!=cfg['digest']:raise ValueError('N14 parent identity drift')
    if common.sha256_file(child/'RESULT.json')!=state['stages']['evaluation']['sha256']:raise ValueError('N14 child receipt drift')
    rows=[];calls=0
    for entry in cfg['selection']:
        source=common.episode_unit(entry['source_run'],'relabel',entry['source_key'])[1]
        for arm in cfg['arms']:
            row,a=common.episode_unit(child,'evaluation',f'{entry["seed"]}|{arm}')
            if not lane_provenance.reconcile(a)['matches']:raise ValueError('N14 generated/executed action mismatch')
            if not np.array_equal(a['action_xy'][:600],source['action_xy'][:600]):raise ValueError('N14 prefix action drift')
            for key in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                if not np.allclose(a[key][:601],source[key][:601],rtol=0,atol=cfg['prefix_tolerance']):raise ValueError('N14 prefix full dynamics drift: '+key)
            h=hashlib.sha256()
            fields={k.removeprefix('late_physical__'):v for k,v in a.items() if k.startswith('late_physical__')}
            for k,v in sorted(fields.items()):
                h.update(k.encode());h.update(str(v.dtype).encode());h.update(repr(v.shape).encode());h.update(np.ascontiguousarray(v).tobytes())
            if h.hexdigest()!=row['late_state_sha256']:raise ValueError('N14 late snapshot SHA')
            receipts=row['camera_receipts']
            if len(receipts)!=len(a['captured_replan_steps']):raise ValueError('N14 camera receipt count')
            hashes=[{k:v['sha256'] for k,v in f.items()} for f in receipts[600//6]]
            if hashes!=row['late_camera_sha256']:raise ValueError('N14 paired camera hash receipt drift')
            for frames in receipts:
                for frame in frames:
                    for cam in frame.values():
                        if not cam['healthy'] or cam['std']<cfg['camera_health']['min_std_uint8'] or cam['zero_fraction']>cfg['camera_health']['max_zero_fraction']:raise ValueError('N14 unhealthy camera')
            success=bool(a['dxy'][-1]<=common.SUCCESS_DXY_M and a['yaw_error_deg'][-1]<=common.SUCCESS_YAW_DEG)
            if success!=row['success'] or row['initial_state_sha256']!=entry['initial_state_sha256']:raise ValueError('N14 state/physical outcome drift')
            if arm=='teacher':calls+=len(a['captured_replan_steps'])-100
            rows.append(row)
    reading=config.decide(cfg,rows)
    if reading!=result['reading']:raise ValueError('N14 reading drift')
    ledger=common.read_json(child/'teacher_query_ledger.json');budget=common.read_json(child/'budget_ledger.json')
    if ledger['cap_calls']!=cfg['max_teacher_calls'] or not calls<=ledger['attempted_calls']<=ledger['cap_calls']:raise ValueError('N14 attempted-query ceiling')
    if budget['cap_seconds']!=cfg['cap_hours']*3600 or budget['spent_seconds']>budget['cap_seconds']:raise ValueError('N14 time ceiling')
    report={'status':'PASS','episodes_verified':6,'reading':reading,'budget':budget,'committed_teacher_calls':calls,'teacher_query_ledger':ledger,'rows':rows,
        'camera_scope':'full pixels not retained for all forwards; guarded source and hashed input receipts; fresh paired snapshot hash and raw physical arrays audited',
        'scientific_scope':cfg['scope']}
    out=common.ROOT/'reports/late_reachability_20261011';common.write_json(out/'N14_RAW_AUDIT.json',report)
    lines=['# N14: reference recovery from paired late student states','','Each arm replays the same600 previously executed actions, then runs its own H6 continuation for up to400 steps. All six raw units, prefix dynamics, complete late physical snapshots, paired camera receipts, executed actions and cumulative ceilings passed recomputation. No student was retrained.','',
        '| Seed | Arm | Task success | Total steps | Final distance (mm) | Final yaw (degrees) |','|---|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['reset_seed']} | {r['arm']} | {int(r['success'])} | {r['steps']} | {r['final_dxy']*1000:.2f} | {r['final_yaw_error_deg']:.2f} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**: teacher-only wins{reading['teacher_only_wins']}; student-only wins{reading['student_only_wins']}. {reading['rule']}.",'',
        f"Attempted reference calls{ledger['attempted_calls']}/{ledger['cap_calls']}; active time{budget['spent_seconds']:.2f}/{budget['cap_seconds']:.0f} seconds.",'',
        '## Scientific limits','', 'These are three failure-selected, reused development cases from one student endpoint. A teacher recovery is an assisted/reference capability, not newly learned student behavior or an independent method result. The late states are created by a fresh scripted physical replay with verified pairing; the experiment does not fabricate a full historical snapshot. Camera health for all forwards is supported by guarded source and archived metadata, not by independently recomputing every frame from saved RGB.',
        '', '## Next decision','', 'If the fixed teacher-only rule passes, specify a separate minimal late-state supervision/intervention contract before any new data or training; include equal-budget student continuation and fresh development evaluation. Otherwise close this exact late takeover version and analyze earlier errors or reference state-distribution limits. Do not extend these three cases or pursue seeds until the gate changes.','']
    (out/'N14_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','episodes_verified','reading','committed_teacher_calls')}));return report

if __name__=='__main__':audit()
