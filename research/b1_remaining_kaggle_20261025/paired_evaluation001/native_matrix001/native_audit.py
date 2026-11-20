"""Independent raw-array and native-call audit; no policy or simulation calls."""
from pathlib import Path
import hashlib
import json

def require_model_identity(row,scope):
    if row.get('engineering_checkpoint') is not False:
        raise ValueError('Formal final10000 model required')
    for key in ('checkpoint_sha256','model_sha256','stats_sha256'):
        if not scope.get(key) or row.get(key)!=scope[key]:
            raise ValueError('Student model provenance differs: '+key)

def audit(directory,scope,calls):
    import numpy as np
    from manipulation_lab.specs import Truth,TaskSpec,SuccessTracker
    from cubeplace_unit.control_memory import ControlMemory
    d=Path(directory);row=json.loads((d/'episode.json').read_text())
    require_model_identity(row,scope)
    if row['root']!=scope['root'] or row['split']!=scope['phase'] or row['model_id']!=scope['model_id'] or row['source']!='student':raise ValueError('Student root/source differs')
    if hashlib.sha256((d/'trace.npz').read_bytes()).hexdigest()!=row['trace_sha256']:raise ValueError('Trace hash differs')
    with np.load(d/'trace.npz',allow_pickle=False) as a:
        n=len(a['action']);attempts=n+int(row['rejected'] is not None)
        if not 0<=n<=240 or row['step_attempts']!=attempts or row['student_selects']!=attempts or row['accepted_controls']!=n:raise ValueError('Student attempt conservation')
        for k in ('action','raw_action'):
            if a[k].shape!=(n,4) or not np.isfinite(a[k]).all():raise ValueError('Action array')
        np.testing.assert_array_equal(a['action'],np.clip(a['raw_action'],-1,1))
        for k in ('time','command_target','memory_channel','observation.state',*Truth.__dataclass_fields__):
            if len(a[k])!=n+1 or not np.isfinite(a[k]).all():raise ValueError('N+1 finite array '+k)
        for camera in ('cam_top','cam_side'):
            k='observation.images.'+camera
            if a[k].shape!=(n+1,128,128,3) or a[k].dtype!=np.uint8:raise ValueError('RGB ABI')
        np.testing.assert_allclose(np.diff(a['time']),.1,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(a['queue_before'],[0 if i%4==0 else 4-i%4 for i in range(n)])
        np.testing.assert_array_equal(a['queue_after'],[3-i%4 for i in range(n)])
        memory=ControlMemory('executed_target_v1',max_delta=.008);channels=[memory.channel().copy()]
        target=np.array([.22,-.04,.09]);targets=[target.copy()]
        for action in a['action']:
            memory.commit(action);channels.append(memory.channel().copy());target=target+action[:3]*.008;targets.append(target.copy())
        np.testing.assert_array_equal(a['memory_channel'],channels);np.testing.assert_array_equal(a['command_target'],targets)
        tracker=SuccessTracker(TaskSpec(**scope['task_spec']))
        for t in range(1,n+1):tracker.update(Truth(**{k:a[k][t].tolist() for k in Truth.__dataclass_fields__}))
        if bool(tracker.success)!=row['full_success']:raise ValueError('Original success differs')
        if row['termination']=='SUCCESS' and not tracker.success:raise ValueError('Invalid success')
        if row['termination'] in ('TIMEOUT','CONTROL_CAP') and n!=240:raise ValueError('Early timeout')
        if row['rejected']:
            if row['termination']!='POLICY_FAILURE' or row['rejected']['memory_before']!=memory.state():raise ValueError('Rejected memory committed')
    actual=calls['confirmed']
    expected={'resets':1,'accepted_controls':n,'step_attempts':attempts,'student_select_action':attempts+1,'generated_H16_chunks':(attempts+3)//4+1,'neural_policy_allocations':1,'checkpoint_loads':1,'optimizer_updates':0,'sim_model_allocations':2,'persistent_MjData_allocations':3,'renderer_allocations':2,'renderer_close':2,'mj_step':250+50*n,'RGB_render_calls':3+2*n,'renderer_update_scene':3+2*n}
    for key,value in expected.items():
        if actual.get(key)!=value:raise ValueError('Native/student accounting differs: '+key)
    if calls['unknown']:raise ValueError('Unknown native reservation')
    return dict(status='INDEPENDENT_STUDENT_ARRAY_AND_CALL_AUDIT_PASS',root=scope['root'],accepted_controls=n,termination=row['termination'],full_success=row['full_success'],optimizer_updates=0,qualification_selects=1,student_selects=attempts)
