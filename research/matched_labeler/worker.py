"""One engineering qualification; never starts the prospective scientific prefixes."""
import copy
import hashlib
import os
import random
import shutil
import threading
import time
import numpy as np
from .budget import ROOT, PLAN, RUN, REPORT, Budget, read, write
from .prepare import load_contract
from .packet import dump, load
from . import snapshot


def check_authority(c):
    a=read(PLAN/'EXECUTION_SCOPE.json')
    if a.get('contract_digest')!=c['digest'] or a.get('scope')!='ENGINEERING_QUALIFICATION_ONLY' or a.get('authorized') is not True:
        raise PermissionError('Current human standing authority/scoped continuation receipt missing')


def execute():
    c=load_contract()
    check_authority(c)
    from spatial.runtime import check_runtime
    check_runtime()
    import psutil
    if psutil.virtual_memory().available<2*1024**3 or shutil.disk_usage(ROOT).free<c['disk_floor_bytes']+c['output_cap_bytes']:
        raise RuntimeError('RAM/disk admission denied; native not started')
    from research.q1_sync.admission import check_admission
    capacity=check_admission()
    if min(sample['free_mib'] for sample in capacity['samples'])<2048:
        raise RuntimeError('Teacher/render reservation needs at least2048MiB free')
    token=dict(pid=os.getpid(),created=psutil.Process().create_time(),run=str(RUN),contract_digest=c['digest'])
    lock=ROOT/'.runtime/campaign.lock'
    acquired=reserved=False
    backend=None
    patches=[]
    hooks=[]
    timer=None
    ledger=None
    def patch(obj,name,wrapper):
        old=getattr(obj,name)
        setattr(obj,name,wrapper(old))
        patches.append((obj,name,old))
    try:
        write(lock,token)
        acquired=True
        if ROOT.resolve() not in RUN.resolve().parents:
            raise ValueError('Run path escapes project')
        RUN.mkdir(parents=True,exist_ok=False)
        reserved=True
        write(RUN/'owner.json',token)
        ledger=Budget(RUN,c)
        write(RUN/'RESOURCE_ADMISSION.json',capacity)
        def deadline():
            try:write(RUN/'DEADLINE.json',dict(status='INCOMPLETE_WALL_CAP_NO_REPLAY',owner=token))
            finally:os._exit(124)
        timer=threading.Timer(c['qualification_wall_s'],deadline)
        timer.daemon=True
        timer.start()
        import torch
        import mujoco as mj
        if mj.__version__!='3.3.7' or not torch.cuda.is_available():
            raise RuntimeError('Pinned native/CUDA runtime unavailable')
        def counted(field):
            def wrap(old):
                def call(*args,**kwargs):
                    ledger.charge(field)
                    return old(*args,**kwargs)
                return call
            return wrap
        def physics(old):
            def call(*args,**kwargs):
                ledger.charge('trial_physics' if ledger.stage.startswith('trial') else 'live_physics')
                return old(*args,**kwargs)
            return call
        patch(mj,'mj_step',physics)
        patch(mj,'mj_forward',counted('explicit_forward'))
        patch(torch,'randn',counted('torch_randn_calls'))
        # The original backend's constructor has one model/data/renderer and no reset/forward.
        for field in ('environment_constructors','model_constructors','data_constructors','renderer_constructors'):
            ledger.charge(field)
        from spatial.backend import RealBackend
        backend=RealBackend('cuda:0')
        if backend.env.model.nplugin!=0:
            raise ValueError('Plugin state unqualified')
        callbacks={name:getattr(mj,name)() is None for name in dir(mj) if name.startswith('get_mjcb_')}
        if not callbacks or not all(callbacks.values()):
            raise ValueError('Callback state unqualified')
        from research.shared_cut.gpu import require_discrete
        write(RUN/'GPU_IDENTITY.json',require_discrete(backend))
        patch(backend.env.renderer,'render',counted('renders'))
        patch(backend.env.renderer,'update_scene',counted('scene_updates'))
        patch(backend.env,'reset',counted('resets'))
        patch(backend.env,'step',counted('live_controls'))
        import lerobot.policies.diffusion.modeling_diffusion as diffusion_module
        patch(diffusion_module,'get_output_shape',counted('constructor_cnn_shape_forwards'))
        constructor_rng_before=snapshot.rng_state(backend)
        ledger.charge('teacher_loads')
        backend.load('diffusion')
        dump(RUN/'teacher_constructor_rng',dict(before=constructor_rng_before,after=snapshot.rng_state(backend)),torch)
        policy,pre,post,_=backend.bundle
        if policy.config.horizon!=16 or policy.config.n_action_steps!=6 or policy.config.n_obs_steps!=2 or policy.training:
            raise ValueError('Original teacher contract differs')
        hooks.append(policy.diffusion.rgb_encoder.register_forward_pre_hook(lambda *args:ledger.charge('cnn_forwards')))
        hooks.append(policy.diffusion.unet.register_forward_pre_hook(lambda *args:ledger.charge('unet_forwards')))
        patch(policy.diffusion.noise_scheduler,'step',counted('denoising_steps'))
        patch(policy.diffusion.noise_scheduler,'set_timesteps',counted('scheduler_set_timesteps'))
        metadata=dict(query_count=0,action_cursor=0,raw16=None,served6=None)
        def sampling(old):
            def call(*args,**kwargs):
                ledger.charge('generations')
                raw=old(*args,**kwargs)
                if tuple(raw.shape)!=(1,16,2):raise ValueError('Raw horizon shape changed')
                metadata['raw16']=raw.detach().clone()
                metadata['query_count']+=1
                return raw
            return call
        patch(policy.diffusion,'conditional_sample',sampling)
        def predicting(old):
            def call(*args,**kwargs):
                served=old(*args,**kwargs)
                if tuple(served.shape)!=(1,6,2) or not torch.equal(served,metadata['raw16'][:,1:7]):
                    raise ValueError('Original served[1:7] differs')
                metadata['served6']=served.detach().clone()
                metadata['action_cursor']=0
                return served
            return call
        patch(policy,'predict_action_chunk',predicting)
        # Charge actual outer pipeline invocations, including no-generation queued actions.
        for cls in {type(pre),type(post)}:
            def processor(old):
                def call(self,*args,**kwargs):
                    if self is pre or self is post:ledger.charge('processor_forward_calls')
                    return old(self,*args,**kwargs)
                return call
            patch(cls,'__call__',processor)
        def action(old):
            def call(*args,**kwargs):
                ledger.charge('action_calls')
                value=old(*args,**kwargs)
                metadata['action_cursor']+=1
                return value
            return call
        patch(backend,'action',action)
        seed=c['technical_seed']+c['seed_offset']
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        policy.reset()
        obs=backend.reset(dict(id='home',kind='home',delta=[0.,0.]),c['technical_seed'])
        if float(backend.env.model.opt.timestep)!=.002 or int(.1/backend.env.model.opt.timestep)!=50:
            raise ValueError('Compiled timestep differs')
        names=list(snapshot.JOINTS)
        jids=[int(backend.env.model.joint(name).id) for name in names]
        if backend.env.model.jnt_qposadr[jids].tolist()!=backend.env.act_ids:
            raise ValueError('Original qpos/actuator shortcut changed')
        for name in ('T_sign_anchor','T_block_anchor'):
            if not np.array_equal(backend.env.model.site(name).pos,np.zeros(3)):
                raise ValueError('Predicate body/site origin equality not qualified')
        history=[copy.deepcopy(obs),copy.deepcopy(obs)]
        initial=snapshot.capture(backend,history,metadata,ledger.charge)
        dump(RUN/'initial_packet',initial,torch)
        initial,_=load(RUN/'initial_packet',torch)
        reference=[];restored=[];after_one=None
        def record_state(observation):
            return dict(integration=snapshot.integration(backend),observation=copy.deepcopy(observation),
                        controller=snapshot.controller_state(backend,metadata),rng=snapshot.rng_state(backend),
                        truth=backend.truth(observation))
        def six(label):
            nonlocal obs,history,after_one
            ledger.stage=label
            rows=[]
            for index in range(6):
                physical,_=backend.action(obs)
                before=snapshot.integration(backend)
                obs,_,done,_,_=backend.env.step(physical)
                truth=backend.truth(obs)
                if bool(done)!=bool(truth['dxy']<=.015 and truth['yaw_error_deg']<=5):
                    raise ValueError('Original joint predicate differs')
                history=[history[-1],copy.deepcopy(obs)]
                rows.append(dict(action=physical.copy(),before=before,after=record_state(obs)))
                if label=='reference' and index==0:
                    after_one=snapshot.capture(backend,history,metadata,ledger.charge)
                    dump(RUN/'after_one_packet',after_one,torch)
            dump(RUN/(label+'_trace'),rows,torch)
            return rows
        reference=six('reference')
        def trial(label,rows):
            ledger.stage='trial_'+label
            ledger.charge('native_copies')
            # Independent starting data are reconstructed from the captured native bytes.
            ledger.charge('native_data_decodes')
            data=type(backend.env.data).__new__(type(backend.env.data))
            data.__setstate__(initial['native_bytes'])
            if not np.array_equal(snapshot.integration(backend,data),initial['integration']):
                raise ValueError('Trial initial native state differs')
            live_before=snapshot.integration(backend)
            saved=[]
            for row in rows:
                ledger.charge('trial_controls')
                data.mocap_pos[backend.env.mocap_id,:2]=row['action']
                for _ in range(50):
                    data.ctrl[backend.env.act_ids]=data.qpos[backend.env.act_ids]
                    mj.mj_step(backend.env.model,data)
                current=snapshot.integration(backend,data)
                saved.append(current)
                if not np.array_equal(current,row['after']['integration']):
                    raise ValueError('Actual trial/live transition differs')
            if not np.array_equal(snapshot.integration(backend),live_before):
                raise ValueError('Trial advanced live state')
            dump(RUN/('trial_'+label),saved)
        trial('reference',reference)
        ledger.stage='restore_initial'
        counter=[0]
        def record_actual(value):
            dump(RUN/('actual_restore_observation_'+str(counter[0])),value)
            counter[0]+=1
        history,new_metadata=snapshot.restore(backend,initial,ledger.charge,record_actual)
        metadata.clear();metadata.update(new_metadata)
        obs=history[-1]
        restored=six('restored')
        if snapshot.identity(reference,torch)!=snapshot.identity(restored,torch):
            raise ValueError('Continuous/reference versus restored teacher trajectory differs')
        trial('restored',restored)
        ledger.stage='restore_nonempty_queue'
        after_one,_=load(RUN/'after_one_packet',torch)
        history,new_metadata=snapshot.restore(backend,after_one,ledger.charge,record_actual)
        metadata.clear();metadata.update(new_metadata)
        before_rng=snapshot.identity(snapshot.rng_state(backend),torch)
        before_native=snapshot.integration(backend)
        queued,_=backend.action(history[-1])
        if not np.array_equal(queued,reference[1]['action']):raise ValueError('Nonempty restored queue next action differs')
        if not np.array_equal(before_native,snapshot.integration(backend)) or before_rng!=snapshot.identity(snapshot.rng_state(backend),torch):
            raise ValueError('Queued select advanced native state or RNG')
        dump(RUN/'queued_action_check',dict(action=queued,reference=reference[1]['action'],native=before_native,
                                         remaining_controller=snapshot.controller_state(backend,metadata)),torch)
        expected=dict(live_controls=12,live_physics=600,trial_controls=12,trial_physics=600,generations=2,
                      denoising_steps=200,action_calls=13,cnn_forwards=2,unet_forwards=200,packet_restores=2,
                      packet_captures=2,environment_constructors=1,resets=1,constructor_cnn_shape_forwards=1)
        if any(ledger.actual[key]!=value for key,value in expected.items()):raise ValueError('Native call ledger differs from qualification plan')
        ledger.tick()
        write(RUN/'CALL_EVENTS.json',ledger.events)
        write(RUN/'RAW_QUALIFICATION.json',dict(status='CAPTURE_COMPLETE_PENDING_INDEPENDENT_CPU_VERIFY',
            owner=token,contract_digest=c['digest'],expected=expected,actual=ledger.actual,callbacks=callbacks,
            reference_equals_restored=True,nonempty_queue_check=True,scientific_prefixes=0,training=0,
            files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in RUN.iterdir() if p.is_file() and p.name not in ('owner.json','BUDGET.json')}))
        ledger.persist('CAPTURE_COMPLETE')
    except BaseException as exc:
        if reserved:
            write(RUN/'ERROR.json',dict(type=type(exc).__name__,message=str(exc),status='INCOMPLETE_NO_REPLAY'))
            if ledger:
                write(RUN/'PARTIAL_CALL_EVENTS.json',ledger.events)
                ledger.persist('INCOMPLETE')
        else:
            write(REPORT/('INITIALIZATION_REFUSAL_'+str(time.time_ns())+'.json'),dict(type=type(exc).__name__,message=str(exc),native_experiment_started=False))
        raise
    finally:
        for hook in hooks:hook.remove()
        for obj,name,old in reversed(patches):setattr(obj,name,old)
        try:
            if backend is not None:
                from research.perception_lifecycle.probe import bound_release
                bound_release(backend)
        finally:
            if acquired:
                if lock.exists() and read(lock)==token:lock.unlink()
                if (RUN/'owner.json').exists() and read(RUN/'owner.json')==token:(RUN/'owner.json').unlink()
            if timer is not None:timer.cancel()
