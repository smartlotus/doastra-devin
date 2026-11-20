"""Read-only complete-run N12 raw evidence, camera receipt and attempted-query audit."""
import csv,json
from pathlib import Path
from research.skill_recovery import common
from research.teacher_reachability import config
from research.mainline_result_analysis import verify_row

def audit():
    cfg=config.load();run=config.RUN;state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run) or common.owner_alive(run/'evaluation_owner'):raise ValueError('N12 is not complete')
    config.validate(cfg);result=common.read_json(run/'RESULT.json')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256'] or result['contract_digest']!=cfg['digest']:raise ValueError('N12 parent identity drift')
    if common.sha256_file(run/'evaluation/RESULT.json')!=state['stages']['evaluation']['sha256']:raise ValueError('N12 evaluation receipt drift')
    rows=[];flat=[];calls=0
    for chosen in cfg['selection']:
        entry=chosen['reset'];saved=common.episode_unit(run/'evaluation','evaluation',f'teacher|{entry["seed"]}')
        if saved is None:raise ValueError('N12 selected raw episode missing')
        row,arrays=saved;stats=verify_row({**row,'pool':'diagnostic'},arrays,model='teacher',pool='diagnostic',entry=entry)
        if row['diagnostic_phase']!=chosen['diagnostic_phase'] or not row['camera_health_all_valid']:raise ValueError('N12 phase/camera receipt mismatch')
        if row['teacher_calls']!=len(arrays['captured_replan_steps']) or len(row['camera_receipts'])!=row['teacher_calls']:raise ValueError('N12 teacher call count mismatch')
        for frames in row['camera_receipts']:
            if len(frames)!=2:raise ValueError('N12 camera history shape')
            for frame in frames:
                if set(frame)!= {'cam_top','cam_side'}:raise ValueError('N12 camera set')
                for camera in frame.values():
                    if not camera['healthy'] or camera['std']<cfg['camera_health']['min_std_uint8'] or camera['zero_fraction']>cfg['camera_health']['max_zero_fraction']:raise ValueError('N12 unhealthy camera receipt')
        calls+=row['teacher_calls'];rows.append(row);flat.append({'reset_seed':entry['seed'],'previous_student_failure_group':chosen['diagnostic_phase'],
            'teacher_success':int(row['success']),'teacher_failure_stage':row['stage'],'teacher_steps':row['steps'],'teacher_calls':row['teacher_calls'],
            'final_dxy_m':row['final_dxy'],'final_yaw_deg':row['final_yaw_error_deg'],**stats})
    reading=config.decide(cfg,rows)
    if reading!=result['reading']:raise ValueError('N12 raw reading disagrees with pipeline')
    query=common.read_json(run/'evaluation/teacher_query_ledger.json');budget=common.read_json(run/'evaluation/budget_ledger.json')
    if query['cap_calls']!=cfg['max_teacher_calls'] or not calls<=query['attempted_calls']<=query['cap_calls']:raise ValueError('N12 query ledger qualification failure')
    if budget['cap_seconds']!=cfg['cap_hours']*3600 or budget['spent_seconds']>budget['cap_seconds']:raise ValueError('N12 time budget qualification failure')
    out=common.ROOT/'reports/teacher_reachability_20261011';out.mkdir(parents=True,exist_ok=True)
    report={'status':'PASS','episodes_verified':6,'reading':reading,'rows':rows,'committed_teacher_calls':calls,'attempted_query_ledger':query,'budget':budget,
            'scope':cfg['scope'],'pixels_saved_for_all_frames':False,'postprocessor_sha256':common.sha256_file(__file__)}
    common.write_json(out/'N12_INDEPENDENT_AUDIT.json',report)
    with (out/'N12_EPISODES.csv').open('w',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# N12: reference teacher on fixed student-failure reset states','',
        'Six post-hoc diagnostic development cases were fixed before teacher outcomes. No student was retrained.',
        'Camera receipt metadata, raw generated/executed actions, physical success and cumulative query/time budgets were rechecked.','',
        '| Reset seed | Previous failure group | Teacher success | Calls | Final distance m | Final yaw deg |', '|---|---|---:|---:|---:|---:|']
    for v in flat:lines.append(f"| {v['reset_seed']} | {v['previous_student_failure_group']} | {v['teacher_success']} | {v['teacher_calls']} | {v['final_dxy_m']:.5f} | {v['final_yaw_deg']:.2f} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}",
        '', 'This is reachability from reset, not a reconstruction or recovery test at the student\'s late state.',
        'There is one teacher inference seed per case, no independent confirmation or novelty. Failed reference cases',
        'do not prove physical impossibility. Camera hashes/statistics are recorded; full RGB histories are not retained',
        'for every step and these low-dimensional traces are not automatically a supervised training dataset.','']
    (out/'N12_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':'PASS','episodes_verified':6,'reading':reading,'attempted_calls':query['attempted_calls']}));return report

if __name__=='__main__':audit()
