import hashlib,json
import numpy as np
from pathlib import Path
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.known_endgame import config,compute
from research.late_supervision import data,training as matched
from research.baseline_stability import training as base
from research import lane_provenance

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run):raise ValueError('N18 not complete/released')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256']:raise ValueError('N18 parent SHA drift')
    for name,item in state['stages'].items():
        if common.sha256_file(Path(item['run'])/'RESULT.json')!=item['sha256']:raise ValueError('N18 stage SHA drift')
    entry=cfg['selection'][0];source_case=Path(cfg['queries'][0]['path']).parents[1]
    source_row,source_arrays=common.episode_unit(source_case,'collection','20287007')
    data.verify_collection_unit(cfg,source_case,source_row,source_arrays,entry)
    if not source_row['success'] or source_arrays['dxy'][-1]>.015 or source_arrays['yaw_error_deg'][-1]>5:raise ValueError('N18 source success qualification mismatch')
    _,prefix=common.episode_unit(entry['source_run'],'relabel',entry['source_key'])
    fresult=common.read_json(run/'features/RESULT.json');feature_path=run/'features/FEATURES.npz'
    if common.sha256_file(feature_path)!=fresult['feature_sha256']:raise ValueError('N18 feature file SHA drift')
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    with np.load(feature_path,allow_pickle=False) as d:z=d['z'];labels=d['labels'];seeds=d['reset_seeds']
    if len(z)!=12 or set(seeds.tolist())!={20287007}:raise ValueError('N18 source window set differs')
    for index,q in enumerate(cfg['queries']):
        if not q['eligible'] or q['step']+6>source_row['steps'] or common.sha256_file(q['path'])!=q['sha256']:raise ValueError('N18 eligible input identity failure')
        cached=common.episode_unit(cfg['cached_features'],'features',str(q['attempt']))
        if cached[0]['query_sha256']!=q['sha256'] or not np.array_equal(cached[1]['z'],z[index]):raise ValueError('N18 cached encoder input/feature mismatch')
        with np.load(q['path'],allow_pickle=False) as raw:
            if not np.array_equal(stats.normalize(raw['label']),labels[index]) or not np.array_equal(raw['label'],source_arrays['action_xy'][q['step']:q['step']+6].astype(np.float32)):raise ValueError('N18 normalization/executed label failure')
    fit={};rows=[];hashes=[];budgets={}
    for model in cfg['models']:
        arm,seed=model.split('_');initial=cfg['initial'][seed];source,source_ptr=base.load_checkpoint(initial['run']);child=run/'training'/model
        payload,pointer=base.load_checkpoint(child);receipt=common.read_json(child/'RESULT.json')
        expected={'source_endpoint_sha256':source_ptr['sha256'],'head_sha256':matched.state_digest(source['head']),'optimizer_sha256':matched.state_digest(source['optimizer']),'source_step':source['step']}
        if source_ptr['sha256']!=initial['sha256'] or common.read_json(child/'INITIALIZATION.json')!=expected or receipt['initialization']!=expected:raise ValueError('N18 matched source initialization drift')
        if payload['step']!=200 or payload['identity']!=f"{cfg['digest']}|{arm}|{seed}" or pointer['sha256']!=receipt['endpoint_sha256']:raise ValueError('N18 fixed checkpoint/update drift')
        before=compute.fit_mm(cfg,source,z,labels);after=compute.fit_mm(cfg,payload,z,labels)
        if before!=receipt['source_fit'] or after!=receipt['endpoint_fit']:raise ValueError('N18 fit metric recomputation drift')
        fit[model]={'before':before,'after':after,'endpoint_sha256':pointer['sha256']}
        row,a=common.episode_unit(run/'evaluation','evaluation',model)
        if not lane_provenance.reconcile(a)['matches'] or not np.array_equal(a['action_xy'][:600],prefix['action_xy'][:600]):raise ValueError('N18 executed action provenance mismatch')
        for key in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
            if not np.allclose(a[key][:601],prefix[key][:601],atol=cfg['prefix_tolerance'],rtol=0):raise ValueError('N18 known-state prefix dynamics mismatch')
        h=hashlib.sha256()
        for name,value in sorted((k.removeprefix('late_physical__'),v) for k,v in a.items() if k.startswith('late_physical__')):
            h.update(name.encode());h.update(str(value.dtype).encode());h.update(repr(value.shape).encode());h.update(np.ascontiguousarray(value).tobytes())
        if h.hexdigest()!=row['late_state_sha256'] or row['late_state_sha256']!=entry['late_state_sha256']:raise ValueError('N18 complete source-state fingerprint mismatch')
        if len(row['camera_receipts'])!=len(a['captured_replan_steps']):raise ValueError('N18 camera receipt count')
        cut=[{c:v['sha256'] for c,v in frame.items()} for frame in row['camera_receipts'][100]]
        if cut!=row['late_camera_sha256'] or cut!=entry['late_camera_sha256']:raise ValueError('N18 known-state input hash mismatch')
        for frames in row['camera_receipts']:
            for frame in frames:
                for cam in frame.values():
                    if not cam['healthy'] or cam['std']<cfg['camera_health']['min_std_uint8'] or cam['zero_fraction']>cfg['camera_health']['max_zero_fraction']:raise ValueError('N18 unhealthy served window')
        if bool(a['dxy'][-1]<=.015 and a['yaw_error_deg'][-1]<=5)!=row['success']:raise ValueError('N18 physical completion mismatch')
        rows.append(row);hashes.append(row['late_state_sha256'])
    reading=config.decide(cfg,rows);result=common.read_json(run/'RESULT.json')
    if reading!=result['reading'] or result['teacher_action_queries']!=0:raise ValueError('N18 raw local decision/query mismatch')
    for name,item in state['stages'].items():
        b=common.read_json(Path(item['run'])/'budget_ledger.json');cap=cfg['caps_hours']['train_each'] if name in cfg['models'] else cfg['caps_hours'][name]
        if b['cap_seconds']!=cap*3600 or b['spent_seconds']>b['cap_seconds']:raise ValueError('N18 original stage ceiling')
        budgets[name]=b
    report={'status':'PASS','episodes_verified':4,'source_eligible_windows':12,'teacher_queries':0,'training_updates':800,'reading':reading,
        'fit':fit,'rows':rows,'budgets':budgets,'scope':cfg['scope']}
    out=common.ROOT/'reports/known_endgame_learning_20261011';common.write_json(out/'N18_RAW_AUDIT.json',report)
    lines=['# N18: learning one qualified known endgame','','Only the successful20287007 source provided twelve complete executed teacher targets. Retained ordinary heads and AdamW moments were cloned into matched control/candidate arms; each received200 ordinary supervised updates. All four known-state episodes replayed the same600-action prefix before student H6 continuation.','',
        '| Model | Source coordinate MAE before (mm) | After (mm) | Recovery success | Total steps | Final distance (mm) | Final yaw (degrees) |','|---|---:|---:|---|---:|---:|---:|']
    for row in rows:
        v=fit[row['model']];lines.append(f"| {row['model']} | {v['before']['coordinate_mae_mm']:.4f} | {v['after']['coordinate_mae_mm']:.4f} | {row['success']} | {row['steps']} | {row['final_dxy']*1000:.2f} | {row['final_yaw_error_deg']:.2f} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}.",'',
        f"Scientific teacher queries0; matched additional updates800; total stage active time{sum(b['spent_seconds'] for b in budgets.values()):.2f} seconds.",
        '', '## Interpretation limits','', 'Feature inputs, normalized executed targets, frozen encoder provenance, original model/AdamW initialization, complete checkpoints, prefix dynamics/full state hashes, camera receipts and action provenance passed independent audit. Source-window fitting is not task completion. A successful recovery here is local ability on a supervised known state, not fresh-state generalization, method confirmation or novelty.',
        'The original N15 two-source gate remains failed and its failed20287008 data is excluded. Source images are genuine saved RGB; student rollout image health is source/receipt evidence rather than a complete saved video. Engineering8-update acceptance artifacts are not scientific endpoints.',
        '', '## Next decision','', 'A local learning signal motivates a separately designed wider development comparison. Any other complete pattern closes this exact200-update/50% pilot without more updates, seeds or state retries; retain control successes and distinguish label-fit improvement from the actual failing behavior.','']
    (out/'N18_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({k:report[k] for k in ('status','episodes_verified','reading')}));return report

if __name__=='__main__':audit()
