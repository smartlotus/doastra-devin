"""Recompute N21 from physical arrays and checkpoint identities."""
import hashlib
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.terminal_horizon_repair import config
from research.baseline_stability.training import load_checkpoint
from research import lane_provenance

def physical_digest(arrays):
    h=hashlib.sha256()
    for name,value in sorted((k.removeprefix('late_physical__'),v) for k,v in arrays.items() if k.startswith('late_physical__')):
        h.update(name.encode());h.update(str(value.dtype).encode());h.update(repr(value.shape).encode());h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN
    state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run):raise ValueError('N21 not complete and released')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256']:raise ValueError('parent SHA drift')
    stage=state['stages']['evaluation']
    if common.sha256_file(Path(stage['run'])/'RESULT.json')!=stage['sha256']:raise ValueError('stage SHA drift')
    parent=common.read_json(run/'RESULT.json');rows=[];pairs=[]
    source=common.episode_unit(cfg['source']['source_run'],'relabel',cfg['source']['source_key'])[1]
    reference=common.read_json(common.ROOT/'runs/masked_terminal_20261012_r3/RESULT.json')
    h6={r['model']:r for r in reference['rows']}
    for model in cfg['models']:
        saved,p=load_checkpoint(cfg['endpoints'][model]['run'])
        if p['sha256']!=cfg['endpoints'][model]['endpoint_sha256']:raise ValueError('endpoint changed')
        row,a=common.episode_unit(run/'evaluation','evaluation',model)
        proof=lane_provenance.reconcile(a)
        if not proof['matches'] or proof['lane_counts'].get('5',0)!=0:raise ValueError('H5 provenance mismatch')
        if not np.array_equal(a['action_xy'][:600],source['action_xy'][:600]):raise ValueError('prefix action mismatch')
        for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
            if not np.allclose(a[field][:601],source[field][:601],atol=1e-8,rtol=0):raise ValueError('prefix dynamics mismatch: '+field)
        if physical_digest(a)!=cfg['late_state_sha256'] or row['late_state_sha256']!=cfg['late_state_sha256']:raise ValueError('late physical SHA mismatch')
        if row['late_camera_sha256']!=cfg['late_camera_sha256']:raise ValueError('late camera hashes mismatch')
        receipts=row['camera_receipts']
        if len(receipts)!=len(a['captured_replan_steps']):raise ValueError('camera receipt count mismatch')
        boundary=next(i for i,s in enumerate(a['captured_replan_steps']) if s==600)
        if [{c:v['sha256'] for c,v in f.items()} for f in receipts[boundary]]!=cfg['late_camera_sha256']:raise ValueError('served boundary window mismatch')
        for frames in receipts:
            for frame in frames:
                for item in frame.values():
                    if not item['healthy'] or item['std']<cfg['camera_health']['min_std_uint8'] or item['zero_fraction']>cfg['camera_health']['max_zero_fraction']:raise ValueError('camera unhealthy')
        both=(a['dxy']<=.015)&(a['yaw_error_deg']<=5)
        successes=np.flatnonzero(both)
        if bool(len(successes))!=row['success'] or (len(successes) and int(successes[0])!=row['steps']):raise ValueError('termination predicate mismatch')
        if row['steps']!=len(a['action_xy']) or len(a['dxy'])!=row['steps']+1:raise ValueError('state/action time indexing mismatch')
        rows.append(row)
        pairs.append({'model':model,'h6_success':h6[model]['success'],'h5_success':row['success'],
            'h6_steps':h6[model]['steps'],'h5_steps':row['steps'],'h5_final_mm':row['final_dxy']*1000,
            'h5_final_yaw_deg':row['final_yaw_error_deg'],'endpoint_sha256':p['sha256'],
            'continuation_policy_calls':len(receipts)-boundary,'prefix_replay_calls':boundary})
    reading=config.decide(cfg,rows)
    if reading!=parent['reading']:raise ValueError('registered reading mismatch')
    ledger=common.read_json(run/'evaluation/budget_ledger.json')
    admission=common.read_json(config.REVISION)
    if ledger['cap_seconds']!=1200 or ledger['spent_seconds']<admission['original_budget_spent_seconds'] or ledger['spent_seconds']>1200:raise ValueError('budget not retained')
    report={'status':'PASS','contract_digest':cfg['digest'],'run':str(run),'comparison':pairs,'reading':reading,
        'budget':ledger,'failed_attempt_seconds_retained':admission['original_budget_spent_seconds'],
        'teacher_action_queries':0,'training_updates':0,'new_reset_states':0,
        'scope':'four exact fixed endpoints on one known development state; H5 changes lane omission and replan timing together; no causal lane-five isolation, learning comparison, confirmation or novelty',
        'n20_limit':'N20 controls contain unplanned additional training; treat them as concrete fixed endpoints, not retained matched learning controls'}
    out=common.ROOT/'reports/terminal_execution_diagnostic_20261012'
    common.write_json(out/'N21_FINAL_RAW_AUDIT.json',report)
    lines=['# N21: fixed-endpoint five-lane execution diagnostic','','| Endpoint | H6 success | H5 success | H5 steps | H5 final distance (mm) | H5 final yaw (deg) |','|---|---|---|---:|---:|---:|']
    for p in pairs:lines.append(f"| {p['model']} | {p['h6_success']} | {p['h5_success']} | {p['h5_steps']} | {p['h5_final_mm']:.2f} | {p['h5_final_yaw_deg']:.2f} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}.",'',f"Total evaluation ledger: {ledger['spent_seconds']:.2f}/1200 seconds, including {admission['original_budget_spent_seconds']:.2f} seconds from the failed prefix attempt. Zero training updates, teacher action queries, or new reset states.",'','## Validity and limits','','All four endpoint files match the frozen SHAs. Raw action provenance, zero lane-five executions, the exact 600-step action/physical prefix, complete late physical SHA, camera boundary windows and all served camera health receipts, termination predicates, and the unchanged cumulative time cap passed audit. The first failed dispatch remains preserved in its log and append-only repair admission.','H5 jointly changes replan frequency, observation timing, and lane-five omission. A positive result supports a schedule-dependent outcome on these particular checkpoints; it cannot isolate the sixth lane causally. The H6 reference is the stored earlier run, so this is not a fresh same-round H6 control. N20 control endpoints were additionally trained; this result does not repair the matched learning comparison. One known state is not generalization, independent confirmation, or novelty.','']
    (out/'N21_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print({k:report[k] for k in ('status','comparison','reading')});return report

if __name__=='__main__':audit()
