"""Prospective dose120-only16 queries; original teacher-memory algorithm retained."""
from pathlib import Path
import numpy as np
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,digest,atomic,inside

CONTRACT_SHA='0967a4c2c52b4d70cd20fc3e8369c1d7d9415393fa57661155e1dbfeb7742ec8'


def inputs(root,contract_path):
    if sha(contract_path)!=CONTRACT_SHA:raise ValueError('Original registered offline16 contract required')
    contract=read(contract_path)
    if contract['root']!=944001 or contract['frames']!=list(range(16)):
        raise ValueError('Exact registered teacher prefix required')
    arrays={}
    for key,row in contract['source_files'].items():
        path=inside(Path(root).resolve(),row['path'])
        if sha(path)!=row['sha256']:raise ValueError('Original teacher array differs')
        arrays[key]=np.load(path,mmap_mode='r',allow_pickle=False)
    if len(contract['rows'])!=16:raise ValueError('Exactly16 registered rows required')
    for frame,row in enumerate(contract['rows']):
        if row['frame']!=frame or row['past_accepted_actions']!=list(range(frame)):
            raise ValueError('Strictly past teacher actions required')
        if (not np.array_equal(arrays['observation.state'][frame],np.asarray(row['joints'],dtype=np.float32))
                or not np.array_equal(arrays['action'][frame],row['teacher_action'])):
            raise ValueError('Original contract/array alignment differs')
    return contract,arrays


def diagnose(root,contract_path,destination,student,*,model_sha256,stats_sha256,boundary,execution_environment=None):
    contract,arrays=inputs(root,contract_path)
    if (student.identity['model_id']!='dose120_seed886101' or student.identity['model_sha256']!=model_sha256
            or digest(student.stats)!=stats_sha256 or sha(student.memory_module.__file__)!=contract['memory_module_sha256']):
        raise ValueError('Actual next120 model/shared base30 stats/original memory required')
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    binding=dict(root=944001,frames=list(range(16)),model_sha256=model_sha256,stats_sha256=stats_sha256,
                 contract_sha256=CONTRACT_SHA,model_id='dose120_seed886101')
    atomic(destination/'OPENED.json',binding)
    if execution_environment is not None:
        atomic(destination/'EXECUTION_ENVIRONMENT.json',execution_environment)
    results=[];chunks=0
    try:
        for row in contract['rows']:
            boundary.ensure();frame=row['frame']
            student.reset(row['known_goal_xy'])
            for past in row['past_accepted_actions']:student.memory.commit(arrays['action'][past])
            if not np.array_equal(student.memory.channel(),np.asarray(row['memory_channel_before_action'],dtype=np.float32)):
                raise ValueError('Teacher accepted-memory reconstruction differs')
            observation={key:arrays[key][frame] for key in ('observation.state','observation.images.cam_top','observation.images.cam_side')}
            atomic(destination/('FRAME_'+str(frame).zfill(2)+'_STARTED.json'),dict(frame=frame,model_sha256=model_sha256))
            output=student.propose(observation)
            raw=np.asarray(output['raw_action'],dtype=np.float64)
            if raw.shape!=(4,) or not np.isfinite(raw).all() or student.generated_H16_chunks!=1:
                raise ValueError('Exactly one immediate-action query per reset frame required')
            chunks+=student.generated_H16_chunks
            result=dict(frame=frame,teacher=arrays['action'][frame].tolist(),raw_action=raw.tolist(),
                        teacher_sign=np.sign(arrays['action'][frame]).astype(int).tolist(),
                        predicted_sign=np.sign(raw).astype(int).tolist(),
                        memory_before=np.asarray(output['memory_before']).tolist(),generated_H16_chunks=1)
            atomic(destination/('FRAME_'+str(frame).zfill(2)+'_RESULT.json'),result);results.append(result)
            # Never call student.accepted(): predictions cannot enter teacher memory.
    finally:
        student.policy.reset();student.memory.reset();student.pending=None;student.goal=None
        student.rejected=False;student.generated_H16_chunks=0
    teacher=np.asarray([r['teacher'] for r in results]);prediction=np.asarray([r['raw_action'] for r in results])
    signs={}
    for name,channel in [('dx',0),('dy',1),('gripper',3)]:
        mask=teacher[:,channel]!=0
        signs[name]=dict(nonzero_teacher_count=int(mask.sum()),
            matching_sign_count=int((np.sign(teacher[mask,channel])==np.sign(prediction[mask,channel])).sum()))
    final=dict(binding,status='OFFLINE_TEACHER_PREFIX16_COMPLETE_NOT_CLOSED_LOOP_EVIDENCE',
        raw_action_mae=np.abs(prediction-teacher).mean(axis=0).tolist(),raw_action_mse=((prediction-teacher)**2).mean(axis=0).tolist(),
        nonzero_teacher_sign_agreement=signs,model_queries=16,generated_H16_chunks=chunks,native_calls=0,optimizer_updates=0,
        row_sha256={str(i):sha(destination/('FRAME_'+str(i).zfill(2)+'_RESULT.json')) for i in range(16)},release_eligible=False)
    if execution_environment is not None:
        final['execution_environment_sha256']=sha(destination/'EXECUTION_ENVIRONMENT.json')
    atomic(destination/'RESULT.json',final)
    return final
