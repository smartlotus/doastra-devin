"""Saved-evidence audit of both fixed R3M endpoints and all200 retained-state tests."""
from pathlib import Path
import json
import hashlib
import zipfile
import numpy as np
import torch
from audit_sampler import physical_hash,unit,require
from audit_evidence import sha,wilson,paired,write

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
RUN=ROOT/'runs/paper_robot_prior_20261012'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def audit():
    cfg=read(ROOT/'plans/20261012_paper_robot_prior/CONTRACT.json')
    canonical=json.dumps({k:v for k,v in cfg.items() if k!='digest'},sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    require(hashlib.sha256(canonical.encode()).hexdigest()==cfg['digest'],'R3M scientific digest changed')
    state=read(RUN/'PIPELINE_STATE.json')
    require(state['status']=='COMPLETE','R3M scientific stages are not complete')
    require(state['contract_digest']==cfg['digest'] and sha(RUN/'RESULT.json')==state['result_sha256'],'R3M parent receipt drift')
    for stage in state['stages'].values():
        require(stage['status']=='COMPLETE' and sha(Path(stage['run'])/'RESULT.json')==stage['sha256'],'R3M stage receipt drift')
    archive_root=ROOT/'reports/paper_robot_prior_20261012'
    archive_manifest=read(archive_root/'SOURCE_SNAPSHOT.json')
    archive=archive_root/'SOURCE_SNAPSHOT.zip'
    require(sha(archive)==archive_manifest['archive_sha256'],'completed R3M source archive drift')
    archived_sources=[]
    with zipfile.ZipFile(archive) as z:
        for p,h in cfg['sources'].items():
            if sha(ROOT/p)==h:continue
            require(state['status']=='COMPLETE','active R3M frozen runtime source drift:'+p)
            key=p.replace('\\','/')
            require(hashlib.sha256(z.read(key)).hexdigest()==h,'archived completed R3M source drift:'+p)
            archived_sources.append(p)
    for p,h in cfg['inputs'].items():require(sha(p)==h,'R3M registered input drift:'+p)
    public=torch.load(cfg['backbone_path'],map_location='cpu',weights_only=True)
    sources={};rows_by_model={};costs={};training={}
    def pin(p):sources[Path(p).relative_to(ROOT).as_posix()]=sha(p)
    reference=ROOT/'reports/paper_robot_prior_20261012/PREPROCESSING_REFERENCE_CUDA.json'
    proof=read(reference)
    require(proof['status']=='PASS' and proof['contexts']==8 and proof['max_same_cuda_feature_error']<=1e-5 and proof['joint_normalization_exact'],'official same-CUDA preprocessing not qualified')
    pin(reference);pin(ROOT/'reports/paper_robot_prior_20261012/PREPROCESSING_REFERENCE_CPU.json')
    pin(RUN/'PIPELINE_STATE.json');pin(RUN/'RESULT.json')
    serving={}
    expected={r['seed']:r for r in cfg['resets']}
    for seed in (6101,6102):
        tr=RUN/'training'/str(seed);pointer=read(tr/'CHECKPOINT.json');checkpoint=tr/pointer['current']['file']
        require(pointer['current']['step']==3000 and sha(checkpoint)==pointer['current']['sha256'],'R3M selected endpoint drift')
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
        require(payload['step']==3000,'actual R3M update count differs')
        require(all(torch.equal(payload['model']['backbone.'+k],v) for k,v in public.items()),'frozen R3M visual weights changed')
        require(all(torch.isfinite(v).all() for v in payload['model'].values()),'nonfinite R3M endpoint')
        pin(tr/'RESULT.json');pin(tr/'CHECKPOINT.json');pin(checkpoint)
        training[str(seed)]={'updates':3000,'endpoint_sha256':sha(checkpoint),'frozen_backbone_unchanged':True,'result':read(tr/'RESULT.json')}
        er=RUN/'evaluation'/str(seed);rows={};generations=0
        for p in (er/'units/evaluation').glob('*.json'):
            r=read(p);row,a,rp,npz=unit(p.parent,r['key']);reset=row['reset_seed'];n=row['steps']
            require(reset in expected and reset not in rows and row['valid'],'R3M reset/validity differs')
            require(all(np.isfinite(v).all() for v in a.values() if np.issubdtype(v.dtype,np.number)),'R3M nonfinite saved trajectory')
            require(row['contract_digest']==cfg['digest'] and not row.get('native_banked_input',True),'formal R3M used wrong/native banked inputs')
            require(row['initial_state_sha256']==expected[reset]['initial_state_sha256'],'R3M physical pairing differs')
            d=np.linalg.norm(a['block_xy']-a['target_xy'],axis=1);y=a['yaw_error_deg'];hits=np.flatnonzero((d<=.015)&(y<=5.))
            require(np.allclose(d,a['dxy'],atol=1e-12,rtol=0) and bool(len(hits))==row['success'],'R3M saved physical success differs')
            require((len(hits) and hits[0]==n) or (not len(hits) and n==1000),'R3M first attainment/horizon differs')
            require(np.array_equal(a['replan_steps'],np.arange(0,n,6)) and len(a['replan_steps'])==row['generations'],'R3M H6 cadence differs')
            require(np.array_equal(a['raw_chunks6'].reshape(-1,2)[:n],a['action_xy']),'R3M raw neural-action provenance differs')
            require(len(row['camera_receipts'])==row['generations'] and all(v['std']>=2 for frames in row['camera_receipts'] for f in frames for v in f.values()),'R3M camera receipt/health differs')
            initial=er/'initial_states'/f'{reset}.npz'
            with np.load(initial,allow_pickle=False) as q:require(physical_hash({k:q[k] for k in q.files})==expected[reset]['initial_state_sha256'],'R3M full initial physics differs')
            rows[reset]=row;generations+=row['generations'];pin(rp);pin(npz);pin(initial)
        require(set(rows)==set(expected),'R3M full100-state membership required')
        er_result=read(er/'RESULT.json');calls=read(er/'CALLS.json')['attempted']
        require(er_result['summary']['count']==100 and er_result['summary']['successes']==sum(r['success'] for r in rows.values()),'R3M result summary differs from raw outcomes')
        require(calls>=generations and calls<=16900 and calls-generations<=200,'R3M eval attempt/replay counters differ')
        pin(er/'RESULT.json');pin(er/'CALLS.json')
        cr=RUN/'cost'/str(seed);cost=read(cr/'RESULT.json');cost_attempts=read(cr/'CALLS.json')['attempted']
        require(cost_attempts>=111 and calls-generations+cost_attempts-111<=200 and calls+cost_attempts<=17011,'R3M combined serving/replay work exceeds registration')
        require(len(cost['warm_raw_ms'])==100 and cost['protocol']==cfg['cost'],'R3M timing scope differs')
        require(np.isclose(np.median(cost['warm_raw_ms']),cost['warm_ms_p50']) and np.isclose(np.percentile(cost['warm_raw_ms'],95),cost['warm_ms_p95']),'R3M timing arithmetic differs')
        require(cost['parameters_total']==11773516 and cost['torch']=='2.10.0+cu128','R3M architecture/software differs')
        serving[str(seed)]={'episode_generations':generations,'evaluation_attempted':calls,'cost_attempted':cost_attempts,'recomputed_attempts':calls-generations+cost_attempts-111}
        pin(cr/'RESULT.json');pin(cr/'CALLS.json');rows_by_model[f'r3m_{seed}']=rows;costs[f'r3m_{seed}']=cost
    original=read(ROOT/'runs/p1_closeout_20261008/ANALYSIS.json');contrasts={}
    for seed in (6101,6102):
        for reference in (f'fte_{seed}',f'imagenet_frozen_{seed}'):
            contrasts[f'r3m_{seed}_vs_{reference}']=paired({r['reset_seed']:r for r in original['rows'][reference]},rows_by_model[f'r3m_{seed}'])
    prev=0
    for i,key in enumerate(sorted(contrasts,key=lambda k:contrasts[k]['mcnemar_p'])):
        prev=max(prev,min(1.,(4-i)*contrasts[key]['mcnemar_p']));contrasts[key]['holm_four_followup_p']=prev
    summaries={k:{'n':100,'successes':sum(r['success'] for r in v.values()),'wilson_95':wilson(sum(r['success'] for r in v.values()),100)} for k,v in rows_by_model.items()}
    out={'status':'PASS','contract_digest':cfg['digest'],'episodes':200,'summary':summaries,'contrasts':contrasts,
         'costs':costs,'training':training,'rows':{k:[{f:r[f] for f in ('reset_seed','success','steps')} for r in v.values()] for k,v in rows_by_model.items()},'source_sha256':sources,
         'scope':'later retained-pool frozen robot-prior recipe comparison, no new independent confirmation',
         'camera_limit':'All window hashes/health retained; not every R3M serving pixel array archived.',
         'teacher_queries':0,'training_updates':6000,'native_bank_in_science':False}
    out['serving_counts']=serving
    out['preprocessing_reference']=proof
    out['completed_archived_sources']=archived_sources
    write(HERE/'ROBOT_PRIOR_AUDIT.json',out)
    print('R3M raw audit PASS: two exact3000-update frozen endpoints,200episodes,allrawlanes and costs.')
    return out


if __name__=='__main__':audit()
