"""Full native-state copying and at most six controls, with no policy call."""
import copy
import numpy as np

def integration(backend,data=None):
    signature=backend.mj.mjtState.mjSTATE_INTEGRATION
    a=np.empty(backend.mj.mj_stateSize(backend.env.model,signature),dtype=np.float64)
    backend.mj.mj_getState(backend.env.model,backend.env.data if data is None else data,a,signature)
    if not np.isfinite(a).all():raise ValueError('nonfinite integration state')
    return a

def snapshot(backend):
    env=backend.env
    # MjData.__copy__ is supported by the actual project MuJoCo binding.
    data=copy.copy(env.data)
    original=integration(backend)
    if not np.array_equal(original,integration(backend,data)):raise ValueError('native snapshot differs')
    return {'data':data,'integration':original,'current_step':env.current_step,
        'target_xy':copy.deepcopy(env.target_xy),'obs':copy.deepcopy(env._obs),
        'body_pos':env.model.body_pos.copy(),'body_quat':env.model.body_quat.copy(),
        'rng':copy.deepcopy(env.np_random.bit_generator.state)}

def verify_snapshot(backend,saved):
    env=backend.env
    if not np.array_equal(integration(backend,saved['data']),saved['integration']):raise ValueError('snapshot mutated')
    if not np.array_equal(env.model.body_pos,saved['body_pos']) or not np.array_equal(env.model.body_quat,saved['body_quat']):raise ValueError('model target changed')
    if env.np_random.bit_generator.state!=saved['rng']:raise ValueError('branch advanced reset RNG')

def truth(backend,obs):
    a=backend.truth(obs)
    angle=(float(a['block_yaw'])-float(a['target_yaw'])+np.pi)%(2*np.pi)-np.pi
    return {**a,'signed_yaw_error_deg':float(np.degrees(angle))}

def execute_branch(backend,saved,proposal,tick):
    p=np.asarray(proposal,dtype=np.float32)
    if p.shape!=(6,2) or not np.isfinite(p).all():raise ValueError('exact finite H6 physical targets required')
    verify_snapshot(backend,saved)
    env=backend.env;env.data=copy.copy(saved['data'])
    env.current_step=saved['current_step'];env.max_steps=env.current_step+6
    env.target_xy=copy.deepcopy(saved['target_xy']);env._obs=copy.deepcopy(saved['obs'])
    if not np.array_equal(integration(backend),saved['integration']):raise ValueError('branch starts from different full state')
    initial=truth(backend,env._obs)
    if initial['dxy']<=.015 and initial['yaw_error_deg']<=5:raise ValueError('common start already succeeds')
    states=[initial];controls=[];mocap=[];native=[integration(backend)];success=False
    for action in p:
        obs,_,terminated,truncated,_=env.step(action)
        state=truth(backend,obs);success=state['dxy']<=.015 and state['yaw_error_deg']<=5
        if bool(terminated)!=bool(success):raise ValueError('original success predicate differs')
        controls.append(action.copy());states.append(state);native.append(integration(backend))
        mocap.append(env.data.mocap_pos[env.mocap_id,:2].copy())
        if not np.array_equal(np.asarray(mocap[-1],dtype=np.float32),action):raise ValueError('mocap physical target differs')
        if success or truncated:break
    count=len(controls)
    if not 1<=count<=6 or (count!=6 and not success):raise ValueError('unexpected partial branch')
    if env.current_step!=saved['current_step']+count:raise ValueError('control counter mismatch')
    verify_snapshot(backend,saved);tick()
    arrays={k:np.asarray([s[k] for s in states]) for k in ('block_xy','target_xy','ee_xy','joint_state','dxy','yaw_error_deg','signed_yaw_error_deg')}
    arrays.update(action_xy=np.asarray(controls),mocap_xy=np.asarray(mocap),integration=np.asarray(native))
    block=arrays['block_xy'];initial_xy=block[0]
    row={'controls':count,'short_branch_task_success':bool(success),
        'block_signed_delta_xy_m':(block[-1]-initial_xy).tolist(),
        'block_net_mm':float(np.linalg.norm(block[-1]-initial_xy)*1000),
        'block_path_mm':float(np.linalg.norm(np.diff(block,axis=0),axis=1).sum()*1000),
        'initial_dxy_mm':float(states[0]['dxy']*1000),'final_dxy_mm':float(states[-1]['dxy']*1000),
        'initial_yaw_deg':float(states[0]['yaw_error_deg']),'final_yaw_deg':float(states[-1]['yaw_error_deg']),
        'scope':'six-control component effect at a teacher-induced development state; not autonomous episode recovery'}
    return row,arrays
