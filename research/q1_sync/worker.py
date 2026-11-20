"""Native imports occur only after exact contract and human-scope authorization."""
import copy
import importlib.util
import os
import random
import shutil
import sys
import time
import threading
from pathlib import Path
import numpy as np
from .common import ROOT,RUN,JOINTS,OFFSETS,PHASES,Budget,load_contract,authorization,write,sha,array_sha,digest,canonical,predicate

def rng_state(generator):
    legacy=np.random.get_state()
    return dict(python=random.getstate(),numpy_legacy=[legacy[0],legacy[1].tolist(),*legacy[2:]],environment=generator.bit_generator.state)

def execute():
    entered=time.monotonic()
    c=load_contract();authorization(c)  # Before import, lock, construction, RNG or experimental output.
    from spatial.runtime import check_runtime
    check_runtime()
    from .admission import check_admission
    admission=check_admission()
    if (RUN/'RESULT.json').exists() or (RUN/'BUDGET.json').exists():raise RuntimeError('Q1 run is immutable; no replay')
    if (ROOT/'STOP').exists() or (RUN/'STOP').exists():raise RuntimeError('STOP present')
    if shutil.disk_usage(ROOT).free<c['caps']['free_floor_bytes']+c['caps']['output_bytes']:raise RuntimeError('Disk admission failed')
    import psutil
    token=dict(pid=os.getpid(),created=psutil.Process().create_time(),run=str(RUN),contract_digest=c['digest'])
    lock=ROOT/'.runtime/campaign.lock';owner=RUN/'owner.json';lease=False;renderer=None
    if ROOT.resolve() not in RUN.resolve().parents:raise ValueError('Run destination escapes project')
    budget=Budget(RUN,c);budget.start=entered;run_reserved=False
    arrays={};events=[];frames=[];checkpoints=[];operations=[];timer=None
    def output_size():
        size=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())
        if size>c['caps']['output_bytes'] or shutil.disk_usage(ROOT).free<c['caps']['free_floor_bytes']:raise RuntimeError('Output/disk cap')
    def store(key,value):
        a=np.asarray(value).copy()
        if a.dtype.kind not in 'biuf' or not np.isfinite(a).all():raise ValueError('Invalid raw snapshot: '+key)
        if sum(x.nbytes for x in arrays.values())+a.nbytes>12*1024**2:raise RuntimeError('Snapshot allocation cap')
        arrays[key]=a
        return dict(key=key,sha256=array_sha(a),shape=list(a.shape),dtype=a.dtype.str)
    try:
        write(lock,token);lease=True  # Atomic ownership before consuming the run identity.
        RUN.mkdir(parents=True,exist_ok=False);run_reserved=True;write(owner,token)
        write(RUN/'RESOURCE_ADMISSION.json',admission)
        def deadline():
            try:write(RUN/'DEADLINE.json',dict(status='INCOMPLETE_WALL_CAP',pid=os.getpid(),contract_digest=c['digest'],charged_calls=dict(budget.used)))
            finally:os._exit(124)  # Exact self-process only; outer supervisor also bounds native blocking calls.
        timer=threading.Timer(max(.001,180-(time.monotonic()-entered)),deadline);timer.daemon=True;timer.start()
        # No policy/RealBackend/helper import. helper.py imports torchvision.
        import mujoco as mj
        from PIL import Image
        if mj.__version__!=c['expected_mujoco']:raise RuntimeError('Pinned MuJoCo version mismatch')
        callbacks={n:getattr(mj,n)() is None for n in dir(mj) if n.startswith('get_mjcb_')}
        if not callbacks or not all(callbacks.values()):raise RuntimeError('Unqualified callback state')
        budget.charge('model');model=mj.MjModel.from_xml_path(c['scene'])
        if model.nplugin!=0:raise RuntimeError('Plugin state not qualified')
        if abs(model.opt.timestep-.002)>1e-15 or int(.1/model.opt.timestep)!=50:raise RuntimeError('Compiled timestep/substep mismatch')
        budget.charge('data_or_copy');data=mj.MjData(model)
        blob=model.__getstate__()
        if not isinstance(blob,bytes):raise RuntimeError('Compiled model byte codec unavailable')
        if len(blob)>24*1024**2:raise RuntimeError('Compiled model retention cap')
        with (RUN/'compiled_model.bin').open('xb') as f:f.write(blob)
        output_size()
        model_blob_sha=sha(RUN/'compiled_model.bin')
        joint_ids=[int(model.joint(n).id) for n in JOINTS];qadr=[int(model.jnt_qposadr[j]) for j in joint_ids]
        aids=[int(model.actuator(n).id) for n in JOINTS]
        if not all(int(model.actuator_trnid[a,0])==j for a,j in zip(aids,joint_ids)):raise RuntimeError('Actuator/joint mismatch')
        if qadr!=aids:raise RuntimeError('Pinned legacy actuator/qpos shortcut not equivalent; no silent repair')
        body_names=['Fixed_Jaw','T_block','T_sign'];body_ids=[int(model.body(n).id) for n in body_names]
        ee,block,goal=body_ids;sites=[int(model.site(n).id) for n in ['T_sign_anchor','T_block_anchor']]
        site_bodies=[int(model.site_bodyid[s]) for s in sites]
        mocap=int(model.body('target_mocap').mocapid[0]);block_qadr=int(model.jnt_qposadr[model.body_jntadr[block]])
        model_arrays={k:store('model/'+k,getattr(model,k)) for k in ['jnt_qposadr','actuator_trnid','site_bodyid','body_pos','body_quat','body_mocapid',
            'name_jntadr','name_actuatoradr','name_bodyadr','name_siteadr','name_camadr']}
        model_arrays['names']=store('model/names',np.frombuffer(model.names,dtype=np.uint8))
        mapping=dict(joint_names=list(JOINTS),joint_ids=joint_ids,qpos_addresses=qadr,actuator_ids=aids,body_names=body_names,body_ids=body_ids,
            site_names=['T_sign_anchor','T_block_anchor'],site_ids=sites,site_body_ids=site_bodies,mocap_id=mocap,
            mocap_body_id=int(model.body('target_mocap').id),block_qpos_address=block_qadr)
        spec=int(mj.mjtState.mjSTATE_INTEGRATION);state_size=mj.mj_stateSize(model,spec)
        if spec!=8191:raise RuntimeError('Version-pinned complete integration mask differs')
        def integration(d):
            v=np.empty(state_size,dtype=np.float64);mj.mj_getState(model,d,v,spec);return v
        def truth(d):
            return dict(ee=d.xpos[ee].copy(),body_xy=d.xpos[body_ids,:2].copy(),
                body_xmat=d.xmat[body_ids].copy(),site_xy=d.site_xpos[sites,:2].copy(),
                predicate_xmat=d.xmat[site_bodies].copy())
        def clone(d,arm,index,role):
            t0=time.perf_counter_ns()
            before=integration(d).copy();raw=d.__getstate__()
            budget.charge('data_or_copy');v=copy.copy(d)
            if not np.array_equal(before,integration(v)) or v.__getstate__()!=raw:raise RuntimeError('Native copy differs from full source data')
            if not np.array_equal(before,integration(d)):raise RuntimeError('Copy mutated live state')
            prefix='operation/'+str(len(operations))
            operations.append(dict(kind='copy',arm=arm,index=index,role=role,ordinal=len(operations),start_ns=t0,end_ns=time.perf_counter_ns(),
                source=store(prefix+'/source',before),copied=store(prefix+'/copied',integration(v)),source_after=store(prefix+'/source_after',integration(d)),
                source_ee=store(prefix+'/source_ee',d.xpos[ee]),copied_ee=store(prefix+'/copied_ee',v.xpos[ee])))
            return v
        def refresh(d,arm,index):
            before=integration(d).copy();t0=time.perf_counter_ns()
            before_ee=d.xpos[ee].copy()
            budget.charge('kinematics');mj.mj_kinematics(model,d)
            budget.charge('camlight');mj.mj_camlight(model,d)
            prefix='operation/'+str(len(operations))
            operations.append(dict(kind='clone_refresh',arm=arm,index=index,role='canonical_copy',ordinal=len(operations),start_ns=t0,end_ns=time.perf_counter_ns(),
                before=store(prefix+'/before',before),after=store(prefix+'/after',integration(d)),before_ee=store(prefix+'/before_ee',before_ee),after_ee=store(prefix+'/after_ee',d.xpos[ee])))
            if not np.array_equal(before,integration(d)):raise RuntimeError('Clone refresh changed integration')
        spec_fk=importlib.util.spec_from_file_location('q1_pinned_fk',ROOT/'reports/20261019_l1_route_decision/observed_fk.py')
        module=importlib.util.module_from_spec(spec_fk);spec_fk.loader.exec_module(module);fk=module.ObservedFK(c['robot_xml'])
        budget.charge('renderer');renderer=mj.Renderer(model,height=224,width=224)
        (RUN/'frames').mkdir(exist_ok=True)
        def render_one(d,arm,index,path,cam,phase_callback=None):
            fid=f'{arm}_{index}_{path}_{cam}';fkey='frame/'+fid
            before=truth(d);before_state=integration(d)
            start=time.perf_counter_ns();renderer.update_scene(d,camera=cam+'_view')
            if phase_callback:phase_callback(cam+'_scene',start)
            start=time.perf_counter_ns();budget.charge('renders');img=renderer.render().copy()
            file=RUN/'frames'/(fid+'.png')
            with file.open('xb') as f:Image.fromarray(img).save(f,format='PNG')
            after=truth(d)
            frame=dict(id=fid,path=str(file.relative_to(RUN)).replace('\\','/'),arm=arm,index=index,observation_path=path,camera=cam,
                data_role='canonical_copy' if path=='canonical' else 'live' if arm=='U' else 'raw_copy',
                ordinal=len(frames),start_ns=start,end_ns=time.perf_counter_ns(),sim_time=float(d.time),sha256=sha(file),pixel_sha256=array_sha(img),
                arrays={n:store(fkey+'/'+n,v) for n,v in dict(before_integration=before_state,after_integration=integration(d),before_ee=before['ee'],after_ee=after['ee'],
                    before_body_xy=before['body_xy'],after_body_xy=after['body_xy'],before_body_xmat=before['body_xmat'],after_body_xmat=after['body_xmat'],
                    before_site_xy=before['site_xy'],after_site_xy=after['site_xy']).items()})
            frames.append(frame);output_size()
            if phase_callback:phase_callback(cam+'_render',start)
            return frame
        for arm in ['U','S']:
            # Exactly one seeded reset per branch. No hidden rendered reset or warmup.
            generator=np.random.default_rng(c['seed']);random.seed(c['seed']);np.random.seed(c['seed'])
            mj.mj_resetDataKeyframe(model,data,0)
            data.qpos[block_qadr:block_qadr+2]=[generator.uniform(.20,.30),generator.uniform(-.05,.05)]
            data.qpos[block_qadr+2]=.01;rad=generator.uniform(-.5,.5)
            data.qpos[block_qadr+3:block_qadr+7]=[np.cos(rad),0,0,np.sin(rad)]
            budget.charge('reset_forward');mj.mj_forward(model,data)
            base=data.mocap_pos[mocap,:2].copy()
            store(arm+'/initial_mocap',base)
            for index in range(7):
                budget.tick()
                if index:
                    if (RUN/'STOP').exists() or (ROOT/'STOP').exists():raise InterruptedError('STOP at complete checkpoint; Q1 closes incomplete')
                    action=(base+OFFSETS[index-1]).astype(np.float32)
                    if not np.isfinite(action).all() or np.abs(action).max()>1:raise ValueError('Physical action bounds')
                    store(f'{arm}/{index}/action',action);budget.charge('controls');data.mocap_pos[mocap,:2]=action
                    for _ in range(50):
                        data.ctrl[aids]=data.qpos[qadr];budget.charge('physics');mj.mj_step(model,data)
                key=f'{arm}/{index}';start_state=integration(data).copy();start_rng=rng_state(generator);raw_start=truth(data)
                canonical_data=clone(data,arm,index,'canonical_copy');refresh(canonical_data,arm,index);canonical_truth=truth(canonical_data)
                raw_comparison=data if arm=='U' else clone(data,arm,index,'raw_copy')
                observed=data if arm=='U' else canonical_data
                observation_joints=observed.qpos[qadr].copy()
                def phase(name,start=None):
                    if name not in PHASES:raise ValueError('Measurement phase')
                    budget.tick();t0=time.perf_counter_ns() if start is None else start
                    live=integration(data);obs=integration(observed);raw=truth(data);can=truth(canonical_data)
                    if not np.array_equal(start_state,live) or not np.array_equal(start_state,obs) or canonical(rng_state(generator))!=canonical(start_rng):
                        raise RuntimeError('Observation mutated live/paired integration or RNG')
                    prefix=key+'/'+name
                    record=dict(arm=arm,index=index,phase=name,ordinal=len(events),start_ns=t0,end_ns=time.perf_counter_ns(),
                        sim_time=float(data.time),branch_physics=index*50,total_physics=budget.used['physics'],
                        rng_state=start_rng,rng_sha256=digest(start_rng),model_sha256=model_blob_sha,arrays={})
                    record['callbacks']={n:getattr(mj,n)() is None for n in callbacks}
                    if not all(record['callbacks'].values()):raise RuntimeError('Callback identity changed')
                    values=dict(live_integration=live,observation_integration=obs,qpos=data.qpos,qvel=data.qvel,joints=observation_joints,
                        raw_ee=raw['ee'],canonical_ee=can['ee'],raw_body_xy=raw['body_xy'],canonical_body_xy=can['body_xy'],
                        raw_body_xmat=raw['body_xmat'],canonical_body_xmat=can['body_xmat'],raw_site_xy=raw['site_xy'],canonical_site_xy=can['site_xy'],
                        raw_predicate_xmat=raw['predicate_xmat'],canonical_predicate_xmat=can['predicate_xmat'])
                    values['time_state']=np.asarray([data.time])
                    for field in ['act','qacc_warmstart','ctrl','qfrc_applied','xfrc_applied','eq_active','mocap_pos','mocap_quat','userdata','plugin_state']:
                        values[field]=np.asarray(getattr(data,field))
                    record['arrays']={n:store(prefix+'/'+n,v) for n,v in values.items()}
                    events.append(record)
                phase('pre_render')
                primary=[]
                for cam in ['top','side']:primary.append(render_one(observed,arm,index,'raw' if arm=='U' else 'canonical',cam,phase))
                phase('truth')
                comparison=canonical_data if arm=='U' else raw_comparison
                for cam in ['top','side']:render_one(comparison,arm,index,'canonical' if arm=='U' else 'raw',cam)
                if not np.array_equal(integration(data),start_state) or canonical(rng_state(generator))!=canonical(start_rng):raise RuntimeError('Comparison renderer mutated live state')
                checkpoint=dict(arm=arm,index=index,primary_frame_ids=[f['id'] for f in primary],raw_pre_predicate=predicate(raw_start['site_xy'],raw_start['predicate_xmat']),
                    canonical_predicate=predicate(canonical_truth['site_xy'],canonical_truth['predicate_xmat']),
                    numpy_fk_xy=fk(data.qpos[qadr][None,:])[0].tolist(),complete=True)
                checkpoints.append(checkpoint)
                write(RUN/'STATUS.json',dict(status='RUNNING',arm=arm,checkpoint=index,completed_checkpoints=len(checkpoints),expected=14),True)
        if any(x in sys.modules for x in ['torch','lerobot','torchvision']):raise RuntimeError('Forbidden neural dependency imported')
        # Recheck compiled model and complete paired branch states after capture.
        if hashlib_bytes(model.__getstate__())!=model_blob_sha:raise RuntimeError('Compiled model changed')
        for index in range(7):
            for name in ['live_integration']:
                if not np.array_equal(arrays[f'U/{index}/pre_render/{name}'],arrays[f'S/{index}/pre_render/{name}']):raise RuntimeError('U/S transition differs')
        with (RUN/'snapshots.npz').open('xb') as f:np.savez_compressed(f,**arrays)
        write(RUN/'events.json',events);write(RUN/'frames.json',frames);write(RUN/'checkpoints.json',checkpoints);write(RUN/'operations.json',operations)
        budget.tick();output_size()
        manifest=dict(status='RAW_CAPTURE_COMPLETE_NOT_INDEPENDENTLY_VERIFIED',evidence_origin='NATIVE_Q1_CAPTURE',worker_identity=token,contract_digest=c['digest'],mask=spec,state_size=state_size,
            mujoco_version=mj.__version__,callbacks=callbacks,plugin_count=int(model.nplugin),mapping=mapping,model_arrays=model_arrays,
            renderer_device_identity='NOT_QUERIED; board-capacity telemetry is not an OpenGL device identity claim',
            compiled_model_sha256=model_blob_sha,actual=budget.used,wall_s=time.monotonic()-budget.start,
            source_sha256={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},
            files_sha256={n:sha(RUN/n) for n in ['snapshots.npz','events.json','frames.json','checkpoints.json','operations.json','compiled_model.bin']},
            teacher_qualified=False,old_gates_changed=False)
        write(RUN/'Q1_RAW_MANIFEST.json',manifest);budget.persist('CAPTURE_COMPLETE');write(RUN/'STATUS.json',dict(status='CAPTURE_COMPLETE_AWAITING_VERIFIER'),True)
    except BaseException as e:
        if not run_reserved:
            refusal=ROOT/'.runtime/q1_sync_diagnostic_20261019_v1'/('INITIALIZATION_REFUSAL_'+str(time.time_ns())+'.json')
            write(refusal,dict(status='NON_EXPERIMENTAL_INITIALIZATION_REFUSAL',type=type(e).__name__,message=str(e),
                caller=token,lease_acquired=lease,run_reserved=False,native_calls=0))
        if lease and run_reserved:
            # Retain every partial raw array/event/frame and charged attempt; never replay.
            if arrays and not (RUN/'snapshots.npz').exists():
                with (RUN/'partial_snapshots.npz').open('xb') as f:np.savez_compressed(f,**arrays)
            write(RUN/'PARTIAL_RECORDS.json',dict(events=events,frames=frames,checkpoints=checkpoints))
            write(RUN/'ERROR.json',dict(type=type(e).__name__,message=str(e)));budget.persist('INCOMPLETE')
            write(RUN/'STATUS.json',dict(status='INCOMPLETE_NO_REPLAY',error=str(e)),True)
        raise
    finally:
        if renderer is not None:renderer.close()
        if lease:
            if owner.exists() and __import__('json').loads(owner.read_text())==token:owner.unlink()
            if lock.exists() and __import__('json').loads(lock.read_text())==token:lock.unlink()
        if timer is not None:timer.cancel()

def hashlib_bytes(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()
