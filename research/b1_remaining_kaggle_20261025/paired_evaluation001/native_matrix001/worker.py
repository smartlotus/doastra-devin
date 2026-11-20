"""One registered student rollout, preceded by root-free renderer/model checks."""
import argparse
import importlib.metadata
import io
import os
from pathlib import Path
import sys
import time
import signal
from research.b1_cloud_eval_20261021.adapter import FreshStudent, read, sha
from research.b1_formal30_20261024.runtime import create,prepare_child,verify_integration_sources
from research.b1_formal30_20261024.offline_prefix import inputs
from .contract import validate_case
from .native_audit import require_model_identity

def require_checkpoint_source(inference,scope):
    """Called after FreshStudent verifies the complete inference package."""
    training=read(Path(inference)/'TRAINING_CONTRACT.json')
    if training['checkpoint_sha256']!=scope['checkpoint_sha256']:
        raise ValueError('Native scope recovery checkpoint differs from verified model')

def install_signal_handlers():
    def interrupted(signum,frame): raise RuntimeError('SIGNAL_INTERRUPTED_UNKNOWN_NO_REPLAY_'+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)

def main(base):
    base=Path(base).resolve();source=base/'deployment/native_source';scope=read(base/'NATIVE_CONTRACT.json')
    if sys.platform!='linux' or os.environ.get('MUJOCO_GL')!='osmesa': raise RuntimeError('Linux OSMesa required')
    validate_case(base,scope)
    if sys.version_info[:2]!=(3,13): raise RuntimeError('CPython3.13 required')
    for name,version in scope['required_native_packages'].items():
        if importlib.metadata.version(name)!=version: raise RuntimeError('Native package differs: '+name)
    binding=read(base/'STUDENT_BINDING.json')
    if binding['contract_sha256']!=sha(base/'NATIVE_CONTRACT.json'): raise ValueError('Execution contract differs')
    dispatch=read(base/'STUDENT_DISPATCH.json');provider=read(base/'STUDENT_DISPATCH_PROVIDER.json')
    if (dispatch.get('root')!=scope['root'] or dispatch.get('model_sha256')!=binding['model']['model_sha256']
            or dispatch.get('contract_sha256')!=binding['contract_sha256'] or dispatch.get('state')!='RESERVED_NOT_OPENED'
            or provider.get('sha256')!=sha(base/'STUDENT_DISPATCH.json')
            or provider.get('bytes')!=(base/'STUDENT_DISPATCH.json').stat().st_size
            or provider.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not provider.get('file_id')):
        raise ValueError('Exact provider-persisted student dispatch required')
    for name,ref in scope['source_files'].items():
        p=(source/name).resolve();p.relative_to(source)
        if p.stat().st_size!=ref['bytes'] or sha(p)!=ref['sha256']: raise ValueError('Frozen source differs: '+name)
    if scope['worker_sha256']!=sha(__file__):raise ValueError('Actual native worker source differs')
    from . import native_audit
    if scope['audit_sha256']!=sha(native_audit.__file__):raise ValueError('Actual native audit source differs')
    from . import deployment_binding
    if scope['deployment_verifier_sha256']!=sha(deployment_binding.__file__):
        raise ValueError('Actual deployment verifier differs')
    package=base/'deployment'
    outer=deployment_binding.verify_deployment(package,read(base/'MATRIX_CONTRACT.json'),binding['model'])
    verify_integration_sources(package,outer)
    _,boundary=create(package,outer);prepare_child(boundary)
    expected=binding['model'];inference=base/'first_inference'
    if (expected['item']['id']!=scope['model_id'] or expected['model_sha256']!=scope['model_sha256']
            or expected['shared_stats_sha256']!=scope['stats_sha256']):raise ValueError('New first-model binding differs')
    out=base/'native';out.mkdir(exist_ok=False)
    sys.path[:0]=[str(source),str(source/'lab/src')]
    from runtime_support import Store,Journal,NativeHooks
    from semantics import WorkspaceActionRejected,IKActionRejected,translate_step_error
    import numpy as np
    import torch
    import mujoco as mj
    from manipulation_lab.env import CubeEnv
    from manipulation_lab.specs import TaskSpec,Truth,SuccessTracker
    store=Store(out,cap=128*1024**2,floor=1024**3);journal=Journal(store,scope['caps'])
    error=None;env=None;opened=False;row=None;started=time.monotonic()
    install_signal_handlers()
    def commit_frame(history):
        n=len(history['action'])
        values={k:np.asarray(v[-1]) for k,v in history.items() if k not in ('action','raw_action','queue_before','queue_after')}
        if n:
            values.update({k:np.asarray(history[k][-1]) for k in ('action','raw_action','queue_before','queue_after')})
        buffer=io.BytesIO();np.savez_compressed(buffer,**values)
        store.write('prefix/frame_'+str(n).zfill(3)+'.npz',buffer.getvalue())
    def tick(stage):
        store.write('STATE.json',dict(stage=stage,epoch=time.time()),replace=True)
        if (base/'STOP').exists(): raise RuntimeError('STOP_NO_REPLAY')
        boundary.controlled.raw.require(1)
        if time.monotonic()-started>=scope['technical_native_seconds_cap']:raise TimeoutError('Registered native technical bound reached')
    try:
        tick('LOAD_FIRST_FORMAL_FINAL10000')
        with journal.group('load',{'neural_policy_allocations':1,'checkpoint_loads':1}):
            journal.hit('neural_policy_allocations');journal.hit('checkpoint_loads')
            student=FreshStudent(inference,expected,source/'lab/src/manipulation_lab/env.py',device='cuda')
        require_checkpoint_source(inference,scope)
        teacher_contract=base/'offline_inputs/OFFLINE_TEACHER_PREFIX_CONTRACT.json'
        # No repeated offline16 diagnostic. Reserve the whole finite native
        # phase before root opening; no credential transaction inside a root.
        prepare_child(boundary);started=time.monotonic()
        old=student.policy.predict_action_chunk
        def chunk(*args,**kwargs): journal.hit('generated_H16_chunks');return old(*args,**kwargs)
        student.policy.predict_action_chunk=chunk
        with NativeHooks(mj,journal):
            tick('ROOT_FREE_NATIVE_QUALIFICATION')
            with journal.group('tiny_render',scope['qualification_caps']):
                model=mj.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size="0.05"/></worldbody></mujoco>')
                data=mj.MjData(model);mj.mj_forward(model,data);renderer=mj.Renderer(model,height=128,width=128)
                try:
                    renderer.update_scene(data);pixels=renderer.render()
                    if pixels.shape!=(128,128,3) or pixels.dtype!=np.uint8: raise ValueError('Renderer ABI')
                finally: renderer.close()
            teacher,teacher_arrays=inputs(base/'offline_inputs',teacher_contract)
            obs={k:teacher_arrays[k][0] for k in teacher['source_files'] if k.startswith('observation.')}
            student.reset(teacher['rows'][0]['known_goal_xy'])
            with journal.group('known_training_frame_forward',{'student_select_action':1,'generated_H16_chunks':1}):
                journal.hit('student_select_action');student.propose(obs);student.reject()
            store.write('NATIVE_QUALIFICATION.json',dict(status='TINY_OSMESA_AND_FIXED_INPUT_CUDA_INFERENCE_PASS',scientific_roots=0,physics_steps=0,checkpoint_sha256=scope['checkpoint_sha256']))
            tick('OPEN_ROOT')
            store.write('OPENED.json',dict(root=scope['root'],contract_sha256=sha(base/'NATIVE_CONTRACT.json'),epoch=time.time()))
            opened=True;history={k:[] for k in ('action','raw_action','queue_before','queue_after','time','command_target','memory_channel','observation.state','observation.images.cam_top','observation.images.cam_side',*Truth.__dataclass_fields__)}
            def append(observation):
                truth=env.truth()
                for k in Truth.__dataclass_fields__: history[k].append(getattr(truth,k))
                for k,v in observation.items(): history[k].append(v.copy())
                history['time'].append(float(env.data.time));history['command_target'].append(env.target.copy());history['memory_channel'].append(student.memory.channel().copy())
            with journal.group('root_reset',scope['reset_caps']):
                env=CubeEnv(TaskSpec(**scope['task_spec']),render=True);old_ik=env.solve_ik
                def ik(*args,**kwargs):
                    journal.hit('IK_calls');q,res=old_ik(*args,**kwargs)
                    if not np.isfinite(q).all() or not np.isfinite(res): raise ValueError('Nonfinite IK')
                    return q,res
                env.solve_ik=ik;journal.hit('resets');obs=env.reset(scope['root'])
            goal=env.model.body_pos[env.goal_body][:2].copy()
            np.testing.assert_allclose(goal,scope['initial_goal_xy'],rtol=0,atol=1e-12)
            student.model_module.seed_all(scope['inference_seed']);student.reset(goal);append(obs);commit_frame(history)
            store.write('INITIAL_STATE.json',dict(root=scope['root'],requested_object_xy=scope['initial_object_xy'],actual_object_pose=history['object_pose'][0],actual_goal_pose=history['goal_pose'][0],joints=obs['observation.state'].tolist()))
            rejected=None;reason=None;attempts=0
            for index in range(240):
                tick('STUDENT_CONTROL');qb=len(student.policy._action_queue)
                if qb!=(0 if index%4==0 else 4-index%4): raise ValueError('H4 before')
                limits={'student_select_action':1}
                if qb==0: limits['generated_H16_chunks']=1
                with journal.group('select_'+str(index),limits):
                    journal.hit('student_select_action');proposal=student.propose(obs)
                qa=len(student.policy._action_queue)
                if qa!=3-index%4: raise ValueError('H4 after')
                action=proposal['action'];attempts+=1
                try:
                    with journal.group('control_'+str(index),scope['step_caps'],known=(WorkspaceActionRejected,IKActionRejected)):
                        journal.hit('step_attempts')
                        try: newobs,_,done,truncated,_=env.step(action)
                        except ValueError as exc: translate_step_error(exc)
                        journal.hit('accepted_controls')
                except (WorkspaceActionRejected,IKActionRejected) as exc:
                    rejected=dict(error=str(exc),action=action.tolist(),raw_action=proposal['raw_action'].tolist(),memory_before=student.memory.state());student.reject();reason='POLICY_FAILURE';break
                student.accepted(action)
                for k,v in (('action',action),('raw_action',proposal['raw_action']),('queue_before',qb),('queue_after',qa)): history[k].append(np.array(v,copy=True))
                obs=newobs;append(obs);commit_frame(history)
                if done or truncated: reason='SUCCESS' if done else 'TIMEOUT';break
            arrays={k:np.asarray(v) for k,v in history.items()};n=len(arrays['action'])
            for k in ('action','raw_action'): arrays[k]=arrays[k].reshape(-1,4)
            tracker=SuccessTracker(TaskSpec(**scope['task_spec']))
            for t in range(1,n+1): tracker.update(Truth(**{k:arrays[k][t].tolist() for k in Truth.__dataclass_fields__}))
            for k in history:
                if k not in ('action','raw_action','queue_before','queue_after') and len(arrays[k])!=n+1: raise ValueError('N+1 '+k)
            np.testing.assert_allclose(np.diff(arrays['time']),.1,rtol=0,atol=1e-9)
            if bool(tracker.success)!=bool(env.tracker.success): raise ValueError('Success replay differs')
            buffer=io.BytesIO();np.savez_compressed(buffer,**arrays);store.write('trace.npz',buffer.getvalue())
            row=dict(root=scope['root'],source='student',split=scope['phase'],model_id=scope['model_id'],engineering_checkpoint=False,model_sha256=scope['model_sha256'],stats_sha256=scope['stats_sha256'],accepted_controls=n,step_attempts=attempts,student_selects=attempts,rejected=rejected,termination=reason or 'CONTROL_CAP',full_success=bool(tracker.success),lifted=bool(tracker.lifted),trace_sha256=sha(out/'trace.npz'),checkpoint_sha256=scope['checkpoint_sha256'],contract_sha256=sha(base/'NATIVE_CONTRACT.json'))
            require_model_identity(row,scope)
            store.write('episode.json',row)
            with journal.group('close',{'renderer_close':1}): env.close();env=None
        from .native_audit import audit
        store.write('AUDIT.json',audit(out,scope,journal.state()))
        store.write('COMMITTED.json',dict(episode_sha256=sha(out/'episode.json'),trace_sha256=sha(out/'trace.npz')))
    except Exception as exc: error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if env is not None:
            try:
                with journal.group('cleanup_after_failure',{'renderer_close':1}):env.close()
            except Exception as exc:
                if error is None:error=dict(type=type(exc).__name__,message=str(exc))
        from prefix import preserve
        prefix=preserve(out)
        store.write('PREFIX_RECEIPT.json',prefix)
    result=dict(status='STUDENT_TRACE_COMMITTED' if error is None else ('TECHNICAL_UNKNOWN_NO_REPLAY' if opened else 'QUALIFICATION_FAILED_ROOT_NOT_RUN'),root=scope['root'],opened=opened,error=error,calls=journal.state(),elapsed=time.monotonic()-started,optimizer_updates=0,success=row['full_success'] if row else None)
    store.write('WORKER_RESULT.json',result)
    return 0 if error is None else 2

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);raise SystemExit(main(p.parse_args().base))
