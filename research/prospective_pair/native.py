"""Known-case qualification before any proposed unseen-state collection."""
import copy
import time
from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout
from research.action_effect.data import progress_value
from research.local_policy_edit.model import Server
from research.late_supervision.data import query_window
from research.rotation_reference.runner import arrays_digest, query_data
from research.shared_cut.runner import dedicated_backends
from research.perception_lifecycle.probe import bound_release, camera_stats
from research.angular_supervision.runtime import Budget

ROOT = common.ROOT
REPORT = ROOT / 'reports/prospective_pair_20261014'
RUN = ROOT / '.runtime/prospective_pair_native_20261014_v2'


def integration(backend, data=None):
    signature = backend.mj.mjtState.mjSTATE_INTEGRATION
    result = np.empty(backend.mj.mj_stateSize(backend.env.model, signature), dtype=np.float64)
    backend.mj.mj_getState(backend.env.model, data or backend.env.data, result, signature)
    if not np.isfinite(result).all():raise ValueError('Nonfinite integration snapshot')
    return result


def truth(backend, observation):
    value = backend.truth(observation)
    return {**value, 'signed_yaw': rollout._signed(value['block_yaw'],value['target_yaw'])}


def first_motion(traces):
    start = max(0,len(traces)-7)
    block = np.asarray([x['block_xy'] for x in traces[start:]])
    yaw = np.asarray([x['signed_yaw'] for x in traces[start:]])
    path = np.linalg.norm(np.diff(block,axis=0),axis=1).sum()
    delta = np.diff(yaw)
    yaw_path = np.abs((delta+180)%360-180).sum()
    return bool(path>.0005 or yaw_path>.5)


def eligible_cut(step, traces, stratum):
    if not 0<step<=150 or step%6 or traces[-1]['yaw_error_deg']<=5:return False
    near = traces[-1]['dxy']<=.03
    if stratum=='near_rotation':return near
    if stratum=='early_motion':return not near and first_motion(traces)
    raise ValueError('Unknown fixed stratum')


def bounded_branch(backend, snapshot, observation, cut, proposal, budget):
    # Python binding implements MjData.__copy__; no nonexistent mj_copyData call.
    target_before=backend.env.model.body_pos[backend.env.sign_body].copy()
    target_option=copy.deepcopy(backend.env.target_xy)
    backend.env.data = copy.copy(snapshot)
    backend.env.current_step = cut
    backend.env.max_steps = cut+6
    backend.env._obs = {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in observation.items()}
    before = integration(backend)
    assert np.array_equal(before,integration(backend,snapshot))
    states=[truth(backend,backend.env._obs)];integrations=[before.copy()];controls=[];contacts=[];success=False
    for action in proposal:
        obs,_,terminated,truncated,_ = backend.env.step(action)
        state=truth(backend,obs);states.append(state);controls.append(np.asarray(action).copy())
        integrations.append(integration(backend))
        contacts.append(any(rollout._contact_flags(backend,backend.env.model.body('T_block').id,backend.ee)))
        success=state['dxy']<=.015 and state['yaw_error_deg']<=5
        assert bool(terminated)==bool(success)
        if success or truncated:break
    budget.tick()
    assert 1<=len(controls)<=6 and (success or len(controls)==6)
    assert np.array_equal(integration(backend,snapshot),before), 'Snapshot aliases mutable working data'
    assert backend.env.current_step==cut+len(controls)
    assert np.array_equal(backend.env.model.body_pos[backend.env.sign_body],target_before)
    assert (target_option is None and backend.env.target_xy is None) or np.array_equal(target_option,backend.env.target_xy)
    label=float(progress_value(states[-1]['dxy'],states[-1]['yaw_error_deg'])-progress_value(states[0]['dxy'],states[0]['yaw_error_deg']))
    return {'length':len(controls),'success':bool(success),'label':label}, {
        'integration':np.asarray(integrations),'action_xy':np.asarray(controls),
        'block_xy':np.asarray([x['block_xy'] for x in states]),'dxy':np.asarray([x['dxy'] for x in states]),
        'yaw_error_deg':np.asarray([x['yaw_error_deg'] for x in states]),'signed_yaw_error_deg':np.asarray([x['signed_yaw'] for x in states]),
        'sampled_fixed_jaw_contact':np.asarray(contacts)}


def online_prefix(cfg, run, seed, actor_seed, stratum, budget):
    from spatial.backend import RealBackend
    backend=None;server=None;start=time.perf_counter()
    try:
        backend=RealBackend('cuda:0');server=Server(cfg,f'base_{actor_seed}',run,'cuda:0')
        # Recompute the old action recipe on its actual archived RGB/state input.
        old=common.read_json(ROOT/'plans/20261013_paired_action/CONTRACT.json')
        cell=next(c for c in old['cells'] if c['seed']==seed and c['actor_seed']==actor_seed)
        collection=ROOT/'runs/paired_action_20261013/collection'
        _,bank=common.episode_unit(collection/'banks'/cell['id'],'bank',cell['id'])
        _,cached=common.episode_unit(collection,'proposals',cell['id'])
        rebuilt=server.chunk(query_window(bank));trace=server.trace[-1]
        assert np.array_equal(trace['z'],cached['z']) and np.array_equal(trace['base'],cached['base'])
        delta,_=server.patch.apply(trace['z'],trace['base'],'ungated')
        assert np.array_equal(delta,cached['residual']) and np.array_equal(rebuilt,cached['base_out'])
        assert np.array_equal(server.stats.unnormalize(delta).astype(np.float32),cached['residual_out'])
        reproduced={'cell_id':cell['id'],'conditioning_and_both_normalized_physical_proposals':'bitwise identical to archived cache','conditioning_calls':1}
        server.trace.clear()
        backend.env.max_steps=150
        obs=backend.reset(common.condition_for_cell('home'),seed)
        traces=[truth(backend,obs)];history=[copy.deepcopy(obs)];actions=[]
        if traces[0]['dxy']<=.015 or traces[0]['yaw_error_deg']<=5:raise ValueError('Known native reset not qualified')
        for step in range(0,151,6):
            budget.tick()
            if eligible_cut(step,traces,stratum):
                window=[history[-2],history[-1]] if len(history)>1 else [history[0],history[0]]
                raw=query_data(window);base_out=server.chunk(window);cache=server.trace[-1]
                residual,info=server.patch.apply(cache['z'],cache['base'],'ungated')
                residual_out=server.stats.unnormalize(residual).astype(np.float32)
                assert np.array_equal(base_out,server.stats.unnormalize(cache['base']).astype(np.float32))
                snapshot=copy.copy(backend.env.data)
                obs=copy.deepcopy(history[-1]);common_state=integration(backend)
                rows=[];arrays=[]
                for arm,proposal in [('base',base_out),('residual',residual_out)]:
                    row,a=bounded_branch(backend,snapshot,obs,step,proposal,budget);rows.append({'arm':arm,**row});arrays.append(a)
                common.atomic_npz(run/'ONLINE_NATIVE.npz',**raw,prefix_action_xy=np.asarray(actions),
                    pre_integration=common_state,z=cache['z'],base=cache['base'],residual=residual,
                    base_out=base_out,residual_out=residual_out,**{f'{arm}__{k}':v for arm,a in zip(['base','residual'],arrays) for k,v in a.items()})
                healthy=[{c:camera_stats(f[c],cfg['camera_health']) for c in ['cam_top','cam_side']} for f in window]
                assert all(v['healthy'] for f in healthy for v in f.values())
                return {'status':'KNOWN_CASE_CUT_CAPTURED','reset':seed,'actor_seed':actor_seed,'stratum':stratum,'cut':step,
                    'prefix_controls':len(actions),'conditioning_calls':len(server.trace),'rows':rows,'raw_input_sha256':arrays_digest(raw),
                    'wall_seconds':time.perf_counter()-start,'residual_info':info,'archived_recipe_reproduction':reproduced}
            if step>=150:raise ValueError('Known native case has no prospective cut; do not replace it')
            window=[history[-2],history[-1]] if len(history)>1 else [history[0],history[0]]
            chunk=server.chunk(window)
            for action in chunk:
                obs,_,terminated,truncated,_=backend.env.step(action);state=truth(backend,obs)
                history.append(copy.deepcopy(obs));traces.append(state);actions.append(np.asarray(action).copy())
                if terminated:raise ValueError('Known-case task completed before the prospective cut')
            budget.tick()
        raise AssertionError('unreachable')
    finally:
        if server is not None:server.close()
        if backend is not None:bound_release(backend)


def main():
    from spatial.backend import RealBackend
    from research.fte_followup.recovery_validation import physical_initial_state
    from spatial.core import source_files
    from research.action_effect.model import require_gpu
    if (REPORT/'NATIVE_ACCEPTANCE.json').exists():raise ValueError('Completed native qualification retained')
    REPORT.mkdir(parents=True,exist_ok=True)
    old=common.read_json(ROOT/'plans/20261013_paired_action/CONTRACT.json')
    cfg={k:copy.deepcopy(old[k]) for k in ['base','action_stats','patch_file','camera_health']};cfg['max_forward_attempts']=64
    cell=next(c for c in old['cells'] if c['id']=='20310019_6102_48')
    collection=ROOT/'runs/paired_action_20261013/collection'
    _,source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])
    bank_row,bank=common.episode_unit(collection/'banks'/cell['id'],'bank',cell['id'])
    _,cache=common.episode_unit(collection,'proposals',cell['id'])
    files=[Path(__file__),ROOT/'research/p1_closeout/pipeline.py',source_files()['xml'],source_files()['env_source']/'env_gym_ee.py',
           ROOT/'research/local_policy_edit/model.py',ROOT/'research/skill_recovery/teacher_feature_bridge.py',
           ROOT/'research/skill_recovery/rollout.py',ROOT/'src/spatial/backend.py']
    for p in [cfg['action_stats'],cfg['patch_file']]:
        path=Path(p);assert common.sha256_file(path)==old['inputs'][str(path)];files.append(path)
    frozen={str(p):common.sha256_file(p) for p in files}
    budget=Budget(RUN,.25);backend=None
    with common.worker_session(RUN,stage='known-case complete-state native qualification',device='cuda:0'):
        gpu=require_gpu()
        with dedicated_backends() as receipts:
            try:
                backend=RealBackend('cuda:0');backend.env.max_steps=1000
                obs=backend.reset(common.condition_for_cell('home'),cell['seed'])
                assert physical_initial_state(backend)[0]==cell['initial_state_sha256']
                for index,action in enumerate(source['action_xy'][:cell['cut_step']]):
                    obs,_,terminated,truncated,_=backend.env.step(action)
                    assert not terminated and not truncated
                    if index%6==5:budget.tick()
                physical_sha,physical=physical_initial_state(backend)
                assert physical_sha==bank_row['physical_sha256']
                for k,v in physical.items():assert np.array_equal(v,bank['physical__'+k])
                snapshot=copy.copy(backend.env.data);state=integration(backend);rows=[];saved=[]
                for arm in ['base','base','residual']:
                    row,a=bounded_branch(backend,snapshot,obs,cell['cut_step'],cache[arm+'_out'],budget);rows.append({'arm':arm,**row});saved.append(a)
                assert rows[0]==rows[1] and all(np.array_equal(saved[0][k],saved[1][k]) for k in saved[0])
                for row,a,arm in [(rows[0],saved[0],'base'),(rows[2],saved[2],'residual')]:
                    historical,raw=common.episode_unit(collection,'paired',cell['id']+'|'+arm)
                    assert row['length']==historical['continuation_controls'] and row['success']==historical['success']
                    assert abs(row['label']-historical['label'])<1e-10
                    for k in ['block_xy','dxy','yaw_error_deg','signed_yaw_error_deg']:
                        assert np.array_equal(a[k],raw[k][cell['cut_step']:])
                assert rows[0]['length']==5 and rows[2]['length']==6
                common.atomic_npz(RUN/'RESTORATION_NATIVE.npz',pre_integration=state,**{f'{name}__{k}':v for name,a in zip(['base1','base2','residual'],saved) for k,v in a.items()})
            finally:
                if backend is not None:bound_release(backend);backend=None
            online=online_prefix(cfg,RUN/'online',20310002,6101,'near_rotation',budget)
        budget.account()
        for path,value in frozen.items():assert common.sha256_file(path)==value
        out={'status':'PASS','gpu':gpu,'renderers':receipts,'mujoco_version':'3.3.7','integration_signature':8191,
             'integration_state_size':len(state),'known_cached_case':cell['id'],'cached_branch_rows':rows,'online_prefix':online,
             'elapsed_seconds':budget.state['spent_seconds'],'sources':frozen,
             'checks':['complete integration snapshot plus wrapper/target state unchanged','independent MjData copies; snapshot unchanged after working steps',
                       'same action continuation reproduced bitwise','original5/6 early-success endpoint labels reproduced without padding',
                       'old frozen conditioning/base/patch recipe reproduced bitwise from saved real input',
                       'known-reset online frozen actor prefix and both cached alternatives on NVIDIA compute/render'],
             'scope':'engineering and cost qualification on previously inspected resets; zero unseen-reset collection,actor/encoder/optimizer update or teacher action query'}
        common.write_json(REPORT/'NATIVE_ACCEPTANCE.json',out);print({'status':'PASS','online_cut':online['cut'],'online_seconds':online['wall_seconds'],'total_seconds':out['elapsed_seconds']})


if __name__=='__main__':main()
