from copy import deepcopy
from pathlib import Path
import hashlib
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.matched_terminal import config
from research.matched_terminal.training import optimizer_steps
from research.baseline_stability.training import load_checkpoint
from research.late_supervision.training import state_digest,Samplers,late_indices
from research import lane_provenance

def physical_digest(a):
    h=hashlib.sha256()
    for name,v in sorted((k.removeprefix('late_physical__'),v) for k,v in a.items() if k.startswith('late_physical__')):
        h.update(name.encode());h.update(str(v.dtype).encode());h.update(repr(v.shape).encode());h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run):raise ValueError('N23 not complete/released')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256']:raise ValueError('parent SHA')
    for item in state['stages'].values():
        if common.sha256_file(Path(item['run'])/'RESULT.json')!=item['sha256']:raise ValueError('stage result SHA')
    with np.load(run/'features/FEATURES.npz',allow_pickle=False) as f:features={k:f[k] for k in f.files}
    if common.sha256_file(run/'features/FEATURES.npz')!=common.read_json(run/'features/RESULT.json')['feature_sha256']:raise ValueError('feature SHA')
    with np.load(Path(cfg['features_source'])/'FEATURES.npz',allow_pickle=False) as f:
        if set(f.files)!=set(features) or any(not np.array_equal(f[k],features[k]) for k in f.files):raise ValueError('qualified cache differs')
    with np.load(Path(cfg['full_features'])/'FEATURES.npz',allow_pickle=False) as f:
        if not np.array_equal(features['z'][:12],f['z']) or not np.array_equal(features['labels'][:12],f['labels']):raise ValueError('full control data differs')
    if not np.all(features['masks'][:12]==1) or not np.all(features['masks'][-1,:5]==1) or not np.all(features['masks'][-1,5:]==0):raise ValueError('legal-lane mask')
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    with np.load(cfg['terminal']['path'],allow_pickle=False) as raw:
        if not np.array_equal(stats.normalize(raw['label']),features['labels'][-1]):raise ValueError('terminal physical-label normalization')
    endpoints={};fit={}
    import torch
    torch.set_num_threads(4)
    for seed in cfg['seeds']:
        retained=cfg['retained_controls'][f'control_{seed}'];source,sp=load_checkpoint(cfg['initial'][str(seed)]['run'])
        source_init={'source_endpoint_sha256':sp['sha256'],'head_sha256':state_digest(source['head']),
            'optimizer_sha256':state_digest(source['optimizer']),'source_step':source['step']}
        if source_init!=retained['initialization']:raise ValueError('unmatched original model/AdamW')
        control,cp=load_checkpoint(retained['run'])
        if cp['sha256']!=retained['endpoint_sha256'] or optimizer_steps(control['optimizer'])!=3200:raise ValueError('retained control changed/extra updates')
        child=run/'training'/f'candidate_{seed}';candidate,p=load_checkpoint(child);receipt=common.read_json(child/'RESULT.json');init=common.read_json(child/'INITIALIZATION.json')
        if {k:init[k] for k in source_init}!=source_init or init!=receipt['initialization']:raise ValueError('candidate initialization mismatch')
        if candidate['step']!=200 or receipt['updates']!=200 or p['sha256']!=receipt['endpoint_sha256'] or candidate['identity']!=f"{cfg['digest']}|candidate|{seed}":raise ValueError('candidate fixed endpoint mismatch')
        if optimizer_steps(candidate['optimizer'])!=3200 or init['source_optimizer_step']!=3000:raise ValueError('actual optimizer history mismatch')
        rng=Samplers(seed,cfg['train']['late_rng_offset']);rng.original.bit_generator.state=deepcopy(source['sampler_rng'])
        if init['original_sampler_sha256']!=state_digest(rng.original.bit_generator.state) or init['late_sampler_sha256']!=state_digest(rng.late.bit_generator.state):raise ValueError('source cursor not restored')
        for _ in range(200):
            rng.original.integers(receipt['dense_groups'],size=cfg['train']['batch'])
            late_indices(features['reset_seeds'],rng.late,cfg['train']['candidate_late_contexts'])
        if state_digest(candidate['sampler_rng'])!=state_digest(rng.state):raise ValueError('candidate sampler cursor history mismatch')
        if state_digest(control['sampler_rng']['original'])!=state_digest(candidate['sampler_rng']['original']):raise ValueError('control and candidate dense sampling histories differ')
        endpoints[f'control_{seed}']={'sha256':cp['sha256'],'optimizer_step':3200,'behavior':'direct unchanged N18 endpoint'}
        endpoints[f'candidate_{seed}']={'sha256':p['sha256'],'optimizer_step':3200,'additional_updates':200,'source_matched':True,'sampler_history_verified':True}
        for name,payload in ((f'control_{seed}',control),(f'candidate_{seed}',candidate)):
            head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']});head.load_state_dict(payload['head']);head.eval()
            with torch.inference_mode():pred=head(torch.as_tensor(features['z'])).numpy()
            error=np.abs(pred-features['labels'])*stats.span/2*1000
            mask=features['masks'].astype(bool)
            fit[name]={'legal_coordinate_mae_mm':float(error[mask].mean()),'terminal_legal_coordinate_mae_mm':float(error[-1,:5].mean()),'scope':'offline known-source fit; not task success'}
    rows=[];entry=cfg['selection'][0];source=common.episode_unit(entry['source_run'],'relabel',entry['source_key'])[1]
    for model in cfg['models']:
        row,a=common.episode_unit(run/'evaluation','evaluation',model)
        if row['endpoint_sha256']!=endpoints[model]['sha256'] or not lane_provenance.reconcile(a)['matches']:raise ValueError('evaluation endpoint/action mismatch')
        if not np.array_equal(a['action_xy'][:600],source['action_xy'][:600]):raise ValueError('prefix actions')
        for k in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
            if not np.allclose(a[k][:601],source[k][:601],atol=1e-8,rtol=0):raise ValueError('prefix physical trajectory')
        if physical_digest(a)!=entry['late_state_sha256'] or row['late_state_sha256']!=entry['late_state_sha256']:raise ValueError('physical boundary SHA')
        receipts=row['camera_receipts']
        if len(receipts)!=len(a['captured_replan_steps']) or [{c:v['sha256'] for c,v in f.items()} for f in receipts[100]]!=entry['late_camera_sha256']:raise ValueError('camera pairing/count')
        for frames in receipts:
            for f in frames:
                for info in f.values():
                    if not info['healthy'] or info['std']<cfg['camera_health']['min_std_uint8'] or info['zero_fraction']>cfg['camera_health']['max_zero_fraction']:raise ValueError('served camera invalid')
        successes=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5))
        if bool(len(successes))!=row['success'] or (len(successes) and int(successes[0])!=row['steps']):raise ValueError('physical success/termination mismatch')
        rows.append(row)
    result=common.read_json(run/'RESULT.json');reading=config.decide(cfg,rows)
    if reading!=result['reading'] or result['teacher_action_queries']!=0:raise ValueError('registered result/query mismatch')
    budgets={}
    for name,item in state['stages'].items():
        b=common.read_json(Path(item['run'])/'budget_ledger.json')
        expected=cfg['caps_hours']['train_each'] if name.startswith('candidate_') else cfg['caps_hours'][name]
        if b['cap_seconds']!=expected*3600 or b['spent_seconds']>b['cap_seconds']:raise ValueError('stage cap mismatch')
        budgets[name]=b
    report={'status':'PASS','run':str(run),'contract_digest':cfg['digest'],'endpoints':endpoints,'rows':rows,'fit':fit,
        'reading':reading,'budgets':budgets,'teacher_action_queries':0,'new_reset_states':0,'candidate_extra_updates':400,
        'controls_extra_updates':0,'sampler_source_and_history_verified':True,'scope':cfg['scope']}
    out=common.ROOT/'reports/matched_terminal_20261012';common.write_json(out/'N23_RAW_AUDIT.json',report)
    lines=['# N23: matched terminal-supervision comparison','','The N18 full-window controls were used directly with unchanged checkpoint bytes. Two masked candidates cloned the original N8 model/AdamW/RNG state and original-data sampler cursor; all four final optimizer histories reach 3200 steps. The terminal mask supervises only the five genuinely executed lanes.','','| Endpoint | Success | Steps | Final distance (mm) | Final yaw (deg) | Legal-label MAE (mm) |','|---|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['model']} | {r['success']} | {r['steps']} | {r['final_dxy']*1000:.2f} | {r['final_yaw_error_deg']:.2f} | {fit[r['model']]['legal_coordinate_mae_mm']:.3f} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}.",'',f"Stage-active time {sum(b['spent_seconds'] for b in budgets.values()):.2f}/900 seconds; 400 new candidate updates, zero extra control updates, teacher action queries, or fresh reset states.",'',
        '## Validity and limits','','Source head and optimizer digests, actual AdamW counters, dense and late sampler state histories, full/terminal feature identities and legal masks, four endpoint/trajectory SHAs, paired prefix dynamics/state/camera, healthy serving receipts, action provenance and budgets passed audit. This is a known supervised-state comparison. Offline label fit is not success; any recovery here is local, not independent confirmation, generalization or novelty. Prior N20 design deviations remain immutable and are not pooled into this decision. N21/N22 deployment rules remain closed.','']
    (out/'N23_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print({'status':'PASS','reading':reading});return report

if __name__=='__main__':audit()
