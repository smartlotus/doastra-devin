"""Independent CPU recomputation of N13 raw labels, pixels, actions and budget."""
from pathlib import Path
import json
import numpy as np
from research.skill_recovery import common
from research.in_situ_relabel import config,evaluate
from research.teacher_reachability import config as n12
from research.perception_lifecycle.probe import camera_stats


def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN
    state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run) or common.owner_alive(run/'relabel_owner'):raise ValueError('N13 not complete/released')
    result=common.read_json(run/'RESULT.json')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256'] or result['contract_digest']!=cfg['digest']:raise ValueError('N13 parent mismatch')
    if common.sha256_file(run/'relabel/RESULT.json')!=state['stages']['relabel']['sha256']:raise ValueError('N13 child mismatch')
    entries={x['reset']['seed']:x['reset'] for x in n12.load()['selection']};rows=[];attempts=[]
    for chosen in cfg['selection']:
        seed=chosen['reset_seed'];saved=common.episode_unit(run/'relabel','relabel',f"{cfg['student_model']}|{seed}|h6")
        if saved is None:raise ValueError('N13 episode missing')
        row,arrays=saved;evaluate.verify_unit(run/'relabel',row,arrays,entries[seed]['initial_state_sha256'])
        success=bool(arrays['dxy'][-1]<=common.SUCCESS_DXY_M and arrays['yaw_error_deg'][-1]<=common.SUCCESS_YAW_DEG)
        if success!=row['success'] or row['steps']!=len(arrays['action_xy']):raise ValueError('N13 physical outcome drift')
        if len(row['camera_receipts'])!=len(arrays['captured_replan_steps']):raise ValueError('N13 camera receipt count')
        for frames in row['camera_receipts']:
            for frame in frames:
                for camera in frame.values():
                    if not camera['healthy'] or camera['std']<cfg['camera_health']['min_std_uint8']:raise ValueError('N13 unhealthy camera receipt')
        if len(row['queries'])>cfg['queries_per_episode']:raise ValueError('N13 episode query cap')
        for q in row['queries']:
            attempts.append(q['attempt'])
            with np.load(run/'relabel'/q['file'],allow_pickle=False) as data:
                if data['joint_state'].shape!=(2,5):raise ValueError('N13 joint input shape')
                for key in ('cam_top_prev','cam_top','cam_side_prev','cam_side'):
                    if not camera_stats(data[key],cfg['camera_health'])['healthy']:raise ValueError('N13 archived unhealthy pixels')
                index=np.flatnonzero(arrays['captured_replan_steps']==q['step'])
                if len(index)!=1 or not np.array_equal(data['student_chunk6'],arrays['captured_predicted_chunks'][index[0]].astype(np.float32)):raise ValueError('N13 student label alignment')
                error=float(np.abs(data['label']-data['student_chunk6']).mean())
                if abs(error-q['mean_abs_error_m'])>1e-8:raise ValueError('N13 error recomputation')
        rows.append(row)
    ledger=common.read_json(run/'relabel/teacher_query_ledger.json');budget=common.read_json(run/'relabel/budget_ledger.json')
    if len(set(attempts))!=len(attempts) or max(attempts,default=0)>ledger['attempted_calls'] or ledger['attempted_calls']>cfg['query_cap']:raise ValueError('N13 attempted accounting')
    if ledger['cap_calls']!=cfg['query_cap'] or any(ledger['phase_attempts'][p]>c for p,c in cfg['phase_caps'].items()):raise ValueError('N13 frozen caps')
    if budget['cap_seconds']!=cfg['cap_hours']*3600 or budget['spent_seconds']>budget['cap_seconds']:raise ValueError('N13 budget')
    reading=config.decide(rows)
    if reading!=result['reading']:raise ValueError('N13 raw reading mismatch')
    report={'status':'PASS','episodes_verified':len(rows),'contract_digest':cfg['digest'],'reading':reading,'committed_queries':len(attempts),
        'attempted_query_ledger':ledger,'budget':budget,'rows':rows,'limits':['development resets reused','candidate6101 selected for diagnostic, not a two-seed comparison','finite labels do not establish teacher recovery','legacy incomplete query excluded','frozen endgame bucket unreachable at normal replan','no training or learned improvement']}
    out=common.ROOT/'reports/in_situ_relabel_20261011';common.write_json(out/'N13_RAW_AUDIT.json',report)
    lines=['# N13: in-situ teacher-state labeling diagnostic','','All six reused reset episodes, physical predicates, generated/executed actions, raw teacher slices, queried RGB/joint inputs and cumulative ceilings were audited. No student was trained.','',
        '| Reset | Student success | Failure/completion phase | Committed labels | Mean absolute disagreement (mm) |','|---|---:|---|---:|---:|']
    for r in rows:
        error=np.mean([q['mean_abs_error_m'] for q in r['queries']])*1000 if r['queries'] else None
        lines.append(f"| {r['reset_seed']} | {int(r['success'])} | {r['stage']} | {len(r['queries'])} | {f'{error:.2f}' if error is not None else 'not sampled'} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**; valid labels by frozen bucket: {reading.get('phase_valid_labels')}. {reading.get('rule','')}",'',
        f"Committed labels: {len(attempts)}; attempted calls including the failed pre-repair query: {ledger['attempted_calls']}/{cfg['query_cap']}. Cumulative active time: {budget['spent_seconds']:.2f}/{budget['cap_seconds']:.0f} seconds.",
        '', '## Interpretation and limits','', 'Action disagreement is observed on the student windows actually queried; this cannot distinguish missing supervision from representation limitations or prove that executing the teacher action would recover the task. No new behavior was learned.',
        'The frozen classifier makes endgame require full success, but the environment terminates on that predicate. It therefore cannot collect this bucket at a subsequent replan. The selected reset distances are already below its 45mm rotation threshold. Missing coverage is a design limitation, not a student-learning failure; neither classifier nor gate was changed.',
        'Candidate6101 and six reused cases are a diagnostic selection, not independent confirmation. Legacy query_000 remains immutable and excluded because raw16/joint provenance is incomplete. Successful student episodes are flagged and must be handled explicitly in any future training contract.',
        '', '## Next budget decision','', 'Do not train from these labels merely because they are finite. First inspect the stored low-dimensional trajectories and coverage to specify a distinguishable late-state question. A new contract is required for different phase sampling, state forks or training; the completed run receives no additional queries, seeds or updates.','']
    (out/'N13_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','episodes_verified','reading','committed_queries')}))
    return report

if __name__=='__main__':audit()
