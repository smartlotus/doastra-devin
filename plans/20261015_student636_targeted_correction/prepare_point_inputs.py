"""Bind two saved point labels and unchanged historical control caches, CPU only."""
import json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
plan=root/'plans/20261015_student636_targeted_correction'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg=read(root/'plans/20261012_recovery_learning/CONTRACT.json')
inputs={str(Path(n).resolve()):h for n,h in cfg['inputs'].items()}
required=[Path(cfg['dense_cache'])/'MANIFEST.json',Path(cfg['action_stats'])]
required += [Path(cfg[name])/'FEATURES.npz' for name in ('old_features','angular_features','coupled_features')]
bindings={}
for p in required:
    assert sha(p)==inputs[str(p.resolve())],str(p)
    bindings[p.relative_to(root).as_posix()]=sha(p)
dense=read(required[0]);dense_groups=0
for group in dense['groups'].values():
    if group['split']!='train':continue
    p=Path(cfg['dense_cache'])/group['file'];assert sha(p)==group['sha256']
    dense_groups+=1;bindings[p.relative_to(root).as_posix()]=group['sha256']
recovery=root/'runs/recovery_learning_20261012/features';proof=read(recovery/'RESULT.json')
assert proof['status']=='COMPLETE' and sha(recovery/'FEATURES.npz')==proof['feature_sha256']
bindings[(recovery/'FEATURES.npz').relative_to(root).as_posix()]=proof['feature_sha256']
stats=read(cfg['action_stats']);minimum=np.asarray(stats['action']['min'],dtype=np.float32)
span=np.asarray(stats['action']['max'],dtype=np.float32)-minimum
span=np.where(span==0,np.float32(1e-8),span)
run=root/'runs/student636_teacher_20261015';audit=root/'reports/student636_teacher_20261015/SAVED_ARRAY_AUDIT.json'
assert read(audit)['status']=='PASS_SAVED_TEACHER_CONTINUATION_AUDIT'
rows=[]
for model in ('candidate_6101','candidate_6102'):
    key=model+'|636';stem=run/'units/teacher_queries'/hashlib.sha256(key.encode()).hexdigest()
    receipt=read(stem.with_suffix('.json'));q=receipt['row'];path=stem.with_suffix('.npz')
    assert receipt['key']==key and sha(path)==receipt['arrays_sha256'] and q['step']==636
    result=read(run/'RESULT.json');trial=next(x for x in result['rows'] if x['model']==model)
    assert trial['query_executions'][0]['key']==key and trial['query_executions'][0]['executed_lanes']==6
    with np.load(path,allow_pickle=False) as z:
        raw=z['teacher_raw_chunk'];label=raw[1:7].copy()
        assert raw.dtype==np.float32 and raw.shape==(16,2) and np.isfinite(raw).all()
        assert np.array_equal(label,z['proposed_h6'])
        assert all(z[c].shape==(2,224,224,3) and z[c].dtype==np.uint8 for c in ('cam_top','cam_side'))
        assert z['joint_state'].shape==(2,5) and z['pre_integration'].shape==(130,)
        normalized=(2.0*(label-minimum)/span-1.0).astype(np.float32)
    rows.append(dict(id=model+'|student636',query_key=key,source_query=path.relative_to(root).as_posix(),
        source_query_sha256=sha(path),source_receipt=stem.with_suffix('.json').relative_to(root).as_posix(),
        source_receipt_sha256=sha(stem.with_suffix('.json')),input_sha256=q['input_sha256'],native_sha256=q['native_sha256'],
        reset_id=20300005,step=636,valid_lanes=6,label_xy_m=label.tolist(),label_normalized=normalized.tolist(),
        supervision_mask=np.ones((6,2),dtype=np.float32).tolist()))
cache=dict(status='PASS_CONTROL_REUSE_CACHE_IDENTITIES',bindings=bindings,dense_train_episode_files=dense_groups,
    historical_contract_sha256=sha(root/'plans/20261012_recovery_learning/CONTRACT.json'),
    scope='Required dense-manifest/groups, late/angular/coupled features and action normalization match the original frozen inputs; unused recovery sampler source matches its original feature-stage receipt.')
with (plan/'CONTROL_REUSE_CACHE_BINDINGS.json').open('x',encoding='utf-8') as f:json.dump(cache,f,indent=2)
point=dict(status='PASS_SAVED_POINT_LABEL_INPUTS_ONLY',teacher_run='runs/student636_teacher_20261015',
    teacher_contract_digest='a1cd9cd4117a9f3855bc9a790de53833709b237eb7f62dee32a05541f053d17b',
    saved_audit_sha256=sha(audit),action_stats_sha256=sha(Path(cfg['action_stats'])),normalization='original train-only minmax to[-1,1], no clipping',
    contexts=2,executed_lanes=12,independent_resets=1,samples=rows,
    excluded_teacher_induced_windows=20,new_model_forward=0,new_training=0,new_query=0,
    launch_authorized=False,scope='Two point inputs with actually executed H6 targets. No new encoder features have been computed; no training or scientific launch authorized.')
with (plan/'POINT_LABEL_MANIFEST.json').open('x',encoding='utf-8') as f:json.dump(point,f,indent=2)
print(json.dumps(dict(cache_status=cache['status'],bound_cache_files=len(bindings),point_status=point['status'],contexts=2,labels=12)))
