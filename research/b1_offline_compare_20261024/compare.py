"""Compare saved per-frame actions; no scientific independence claim."""
from pathlib import Path
import numpy as np
from research.b1_cloud_eval_20261021.adapter import read,sha
from .worker import SCOPE_SHA


def rows(folder,model,scope):
    folder=Path(folder);result=read(folder/'RESULT.json')
    if (result['status']!='OFFLINE_TEACHER_PREFIX16_COMPLETE_NOT_CLOSED_LOOP_EVIDENCE'
            or result['root']!=944001 or result['model_id']!=model or result['model_queries']!=16
            or result['generated_H16_chunks']!=16 or result['native_calls']!=0
            or result['optimizer_updates']!=0 or result['frames']!=list(range(16))
            or result['stats_sha256']!=scope['model']['shared_stats_sha256']
            or result['contract_sha256']!=scope['teacher_contract_sha256']):
        raise ValueError('Actual fixed model/teacher/memory scope required')
    values=[]
    for frame in range(16):
        path=folder/f'FRAME_{frame:02d}_RESULT.json'
        if sha(path)!=result['row_sha256'][str(frame)]:raise ValueError('Saved row bytes differ')
        row=read(path)
        if row['frame']!=frame or row['generated_H16_chunks']!=1:raise ValueError('Frame/query identity differs')
        values.append(row)
    return result,values


def compare(root,candidate):
    root=Path(root)
    if sha(root/'SCOPE.json')!=SCOPE_SHA:raise ValueError('Registered comparison required')
    scope=read(root/'SCOPE.json')
    if sha(root/'baseline30/RESULT.json')!=scope['baseline_result_sha256']:
        raise ValueError('Original saved baseline differs')
    old,a=rows(root/'baseline30','dose30_seed886101',scope)
    new,b=rows(candidate,'dose120_seed886101',scope)
    if new['model_sha256']!=scope['model']['model_sha256']:raise ValueError('Actual120 weights differ')
    environment_path=Path(candidate)/'EXECUTION_ENVIRONMENT.json'
    if not environment_path.is_file() or sha(environment_path)!=new.get('execution_environment_sha256'):
        raise ValueError('Candidate execution environment evidence required')
    environment=read(environment_path)
    if (environment.get('scope_sha256')!=SCOPE_SHA
            or environment.get('inference_seed')!=scope['inference_seed']
            or not all(environment.get(k) for k in ('torch','cuda','device','platform'))):
        raise ValueError('Candidate CUDA environment/scope differs')
    for x,y in zip(a,b):
        if x['teacher']!=y['teacher'] or x['memory_before']!=y['memory_before']:
            raise ValueError('Paired teacher observations/memory differ')
    teacher=np.asarray([x['teacher'] for x in a]);p30=np.asarray([x['raw_action'] for x in a]);p120=np.asarray([x['raw_action'] for x in b])
    if any(v.shape!=(16,4) or not np.isfinite(v).all() for v in (teacher,p30,p120)):
        raise ValueError('Finite original four-channel predictions required')
    positive=teacher[:,0]>0
    if not positive.any():raise ValueError('Registered positive dx contrast absent')
    mae30=np.abs(p30-teacher).mean(axis=0);mae120=np.abs(p120-teacher).mean(axis=0)
    dx30=float(np.abs(p30[positive,0]-teacher[positive,0]).mean())
    dx120=float(np.abs(p120[positive,0]-teacher[positive,0]).mean())
    signs={}
    for label,channel in [('dx',0),('dy',1),('gripper',3)]:
        mask=teacher[:,channel]!=0
        signs[label]=dict(nonzero_teacher_count=int(mask.sum()),
            matching_sign_count30=int((np.sign(p30[mask,channel])==np.sign(teacher[mask,channel])).sum()),
            matching_sign_count120=int((np.sign(p120[mask,channel])==np.sign(teacher[mask,channel])).sum()))
    return dict(status='PAIRED_TRAINING_PREFIX_FIT_NOT_GENERALIZATION',scope_sha256=SCOPE_SHA,
        positive_dx_frames=np.flatnonzero(positive).tolist(),positive_dx_mae_30=dx30,positive_dx_mae_120=dx120,
        primary_delta=dx120-dx30,mae30=mae30.tolist(),mae120=mae120.tolist(),
        nonzero_teacher_sign_agreement=signs,
        candidate_environment=environment,baseline_environment='UNKNOWN_NOT_RECORDED_IN_SAVED_OFFLINE_RESULT',
        environment_equivalence='NOT_ESTABLISHED',
        positive_dx_magnitude_ratio30=float(p30[positive,0].sum()/teacher[positive,0].sum()),
        positive_dx_magnitude_ratio120=float(p120[positive,0].sum()/teacher[positive,0].sum()),
        baseline_sha256=sha(root/'baseline30/RESULT.json'),candidate_sha256=sha(Path(candidate)/'RESULT.json'),
        interpretation_limits=scope['interpretation_limits'])
