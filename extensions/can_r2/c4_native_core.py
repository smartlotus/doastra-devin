"""C1 prerequisite C: six state/RGB cases and14 independent command cases.

This file is not a launcher. A source-bound contract, environment restore,
resource authority and actual Drive probe are required before main().
"""
from contextlib import ExitStack
from pathlib import Path
import gc
import hashlib
import io
import inspect
import json
import os
import sys
import time
import tarfile
import traceback
import types

import numpy as np

from extensions.can_r2.calibration import conditions,expected,check
from extensions.can_r2.camera_direction import compare_landmarks,project
from extensions.can_r2.native_accounting import NativeCalls,function_hooks


class StopPrerequisite(RuntimeError):pass


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def fingerprint(value, references=None, callable_sources=None):
    """Bounded typed signatures, never pickle or assume unknown state is safe."""
    if isinstance(value,np.ndarray):
        if value.dtype.hasobject:raise ValueError('Object array cannot qualify a reset')
        return dict(type='array',dtype=value.dtype.str,shape=list(value.shape),sha256=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
    references=references or {};callable_sources=callable_sources or {}
    for role,object_ref in references.items():
        if value is object_ref:return dict(admitted_bound_reference=role,class_name=type(value).__module__+'.'+type(value).__qualname__)
    recurse=lambda item:fingerprint(item,references,callable_sources)
    if isinstance(value,np.generic):return recurse(value.item())
    if isinstance(value,bytes):return dict(type='bytes',bytes=len(value),sha256=hashlib.sha256(value).hexdigest())
    if value is None or type(value) in (str,bool,int):return value
    if type(value) is float:
        if not np.isfinite(value):raise ValueError('Nonfinite reset state')
        return dict(type='float64',hex=value.hex())
    if isinstance(value,(list,tuple)):return [recurse(v) for v in value]
    if isinstance(value,dict):return {str(k):recurse(v) for k,v in sorted(value.items(),key=lambda x:str(x[0]))}
    if callable(value):
        function=value.__func__ if isinstance(value,types.MethodType) else value
        if not isinstance(function,types.FunctionType):raise ValueError('Unknown mutable callable type')
        file=Path(inspect.getsourcefile(function)).resolve();key=str(file)
        if key not in callable_sources or sha(file)!=callable_sources[key]:raise ValueError('Callable source not in explicit frozen inventory')
        closure={name:recurse(cell.cell_contents) for name,cell in zip(function.__code__.co_freevars,function.__closure__ or ())}
        return dict(callable=function.__qualname__,source_sha256=callable_sources[key],line=function.__code__.co_firstlineno,
                    code_sha256=hashlib.sha256(function.__code__.co_code).hexdigest(),defaults=recurse(function.__defaults__),kwdefaults=recurse(function.__kwdefaults__),closure=closure,
                    bound_self=recurse(value.__self__) if isinstance(value,types.MethodType) else None)
    if type(value).__module__=='robosuite.utils.buffers':return dict(type=type(value).__name__,fields=recurse(vars(value)))
    raise ValueError('Unsupported reset state type: '+type(value).__module__+'.'+type(value).__name__)


def digest(value,references=None,callable_sources=None):
    return hashlib.sha256(json.dumps(fingerprint(value,references,callable_sources),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def canonical_xml(raw,asset_root,asset_manifest):
    import xml.etree.ElementTree as ET
    root=ET.fromstring(raw)
    for node in root.find('asset'):
        old=node.get('file')
        if old is None:continue
        if '/robosuite/models/assets/' not in old:raise ValueError('Unexpected raw asset source')
        rel=old.rsplit('/robosuite/models/assets/',1)[1]
        target=(asset_root/rel).resolve();target.relative_to(asset_root.resolve())
        normalized=target.relative_to(asset_root.resolve()).as_posix()
        row=asset_manifest[normalized]
        if target.stat().st_size!=row['bytes'] or sha(target)!=row['sha256']:raise ValueError('Asset byte drift')
        node.set('file',str(target))
    return ET.tostring(root,encoding='unicode')


def main(base):
    base=Path(base).resolve();c=json.loads((base/'NATIVE_CONTRACT.json').read_text())
    if sha(base/'NATIVE_CONTRACT.json')!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256'):raise ValueError('External contract anchor required')
    if c['status']!='FROZEN_CAN_C4_LOCAL_PREREQUISITE' or c['job']!='CAN_C4_LOCAL_PREREQUISITE_V1' or c['controls']!=14 or c['teacher_controls'] or c['free_replay_controls']:raise ValueError('Only prerequisite C is admitted')
    if c['conditions']!=conditions():raise ValueError('Condition schedule drift')
    for rel,h in c['source_files'].items():
        if sha(base/'source'/rel)!=h:raise ValueError('Native source drift: '+rel)
    if not (base/'ENVIRONMENT_RESTORED.json').exists() or not (base/'STORAGE_PROBE.json').exists():raise ValueError('Actual fresh restore/write-readback receipts required')
    probe=json.loads((base/'STORAGE_PROBE.json').read_text())
    if probe.get('status')!='CURRENT_VM_PROVIDER_STORAGE_PROBE_PASS' or probe['receipt'].get('provider_readback') is not True:raise ValueError('Own actual provider proof required')
    from extensions.can_r2.public_drive_adapter import PublicDrive
    from extensions.can_r2.c4_provider import system_runner
    from extensions.can_r2 import c3_local_loader as local
    restored=json.loads((base/'ENVIRONMENT_RESTORED.json').read_text())
    transfer=PublicDrive(base,c,runner=system_runner(base,c,restored['provider_python_executable']))
    output=base/'run';output.mkdir(exist_ok=False)
    started=time.monotonic();phase='G0';env=None;direct=None;contexts=[];counter=None
    records=[];completed=[];requests=[];cloud_confirmed=[];last_cloud_tx=0
    old_unraisable=sys.unraisablehook;unraisable=[]
    def capture_unraisable(event):
        unraisable.append(dict(type=getattr(event.exc_type,'__name__',str(event.exc_type)),error=str(event.exc_value)))
        old_unraisable(event)
    sys.unraisablehook=capture_unraisable
    def guard():
        if (base/'STOP').exists():raise StopPrerequisite('Scoped STOP at a native API/condition boundary')
        if time.monotonic()-started>c['native_wall_seconds'] or time.time()>c['stop_new_native_epoch']:raise StopPrerequisite('Finite native deadline')
    try:
        # Import and hook installation must precede the first model construction.
        guard()
        import mujoco as mj
        import mujoco.osmesa as mosmesa
        from OpenGL import osmesa
        # /proc maps identifies the actual mapped library rather than trusting
        # an environment variable or a discoverable-but-unused .so file.
        restored=json.loads((base/'ENVIRONMENT_RESTORED.json').read_text())
        loaded=sorted({line.split(None,5)[-1].strip() for line in Path('/proc/self/maps').read_text().splitlines() if 'libOSMesa.so' in line and '/' in line})
        expected_library=Path(restored['library_map'][c['original_osmesa_library_path']]).resolve()
        if {str(Path(path).resolve()) for path in loaded}!={str(expected_library)}:raise ValueError('Loaded OSMesa path differs from restored isolated library')
        if sha(expected_library)!=c['osmesa_library_sha256']:raise ValueError('Loaded OSMesa bytes differ')
        with (output/'LOADED_OSMESA.json').open('x') as f:json.dump(dict(paths=loaded,expected=str(expected_library),sha256=sha(expected_library)),f,indent=2)
        local.verify_local('G0_REAL_BINDINGS_LOCAL')
        counter=NativeCalls(output,c['call_caps'],c['owner'],output_bytes=c['output_bytes'],ledger_bytes=c['ledger_bytes'],free_floor_bytes=c['disk_floor_bytes'])
        original_call=counter.call
        def guarded_call(*args,**kwargs):guard();return original_call(*args,**kwargs)
        counter.call=guarded_call
        store=counter.store
        module_keys={
            'mj_step':'physics','mj_step1':'split_step','mj_step2':'split_step',
            'mj_forward':'forward','mj_fullM':'mass_matrix','mj_resetData':'reset_data',
            'mj_getState':'state_get','mj_setState':'state_set','mj_stateSize':'state_size',
            'mj_jacSite':'jacobian','mj_jacBody':'jacobian','mj_jacGeom':'jacobian',
            'mj_name2id':'name_query','mj_id2name':'name_query',
            'mjr_render':'render','mjr_readPixels':'pixels','mjv_updateScene':'scene_update',
            'mjr_setBuffer':'render_setup',
        }
        specifications=[(mj,name,key,'module') for name,key in module_keys.items()]
        specifications += [(mj.MjModel,'from_xml_string','model_factory','static'),(mj.MjModel,'from_xml_path','model_factory','static'),
                           (mj.MjData,'__init__','data_factory','method'),(mj.MjrContext,'__init__','mjr_context','method'),
                           (mj.MjvScene,'__init__','scene_factory','method'),(osmesa,'OSMesaCreateContextExt','gl_context','module')]
        with ExitStack() as stack:
            stack.enter_context(function_hooks(counter,specifications))
            import robosuite as rs
            import robosuite.macros as macros
            from robosuite.utils import binding_utils as binding
            from robosuite.models.grippers.panda_gripper import PandaGripper
            if macros.SIMULATION_TIMESTEP!=.002 or macros.IMAGE_CONVENTION!='opengl':raise ValueError('Timing/image convention drift')
            if os.environ.get('MUJOCO_GL')!='osmesa' or os.environ.get('PYOPENGL_PLATFORM')!='osmesa':raise ValueError('Fixed CPU OSMesa only')
            for name in sorted(n for n in dir(mj) if n.startswith('get_mjcb_')):
                if counter.call('callback_query',getattr(mj,name)) is not None:raise ValueError('Unexpected Python native callback: '+name)
            stack.enter_context(function_hooks(counter,[(binding.MjSim,'set_state_from_flattened','flat_set','method'),(binding.MjSim,'get_state','flat_get','method')]))
            def write(name,value):store.write(output/name,value,replace=name=='CURRENT_UNIT.json')
            def commit_stage(name,measurements):
                nonlocal last_cloud_tx
                if counter.state['pending'] is not None:raise ValueError('Cannot checkpoint an open native call')
                if time.time()>c['sync_deadline_epoch']:raise StopPrerequisite('Checkpoint synchronization deadline')
                folder=output/'checkpoints'/name;folder.mkdir(parents=True,exist_ok=False)
                top=counter.state['last_committed_transaction_id']
                rows=[json.loads(body) for (body,) in counter.tx.db.execute('SELECT body FROM tx WHERE id>? AND id<=? ORDER BY id',(last_cloud_tx,top))]
                store.write(folder/'CALL_DELTA.json',dict(after=last_cloud_tx,through=top,rows=rows))
                store.write(folder/'CHECKPOINT.json',dict(name=name,epoch=time.time(),completed=list(completed),native_counts=counter.state,measurements=measurements,scope='Evidence checkpoint only; does not authorize replay/resume'))
                files=[folder/'CALL_DELTA.json',folder/'CHECKPOINT.json']
                for measurement in measurements:
                    for key in ('images','repeat','before','after'):
                        for image_row in measurement.get(key,{}).values():files.append(output/image_row['path'])
                    for check_row in measurement.get('camera_direction',[]):files.append(output/check_row['labels']['path'])
                files=sorted(set(files))
                if sum(p.stat().st_size for p in files)>c['checkpoint_max_bytes']//2:raise ValueError('Evidence checkpoint source cap')
                buffer=io.BytesIO()
                with tarfile.open(fileobj=buffer,mode='w') as archive:
                    for path in files:archive.add(path,arcname=path.relative_to(output).as_posix())
                payload=buffer.getvalue()
                if len(payload)>c['checkpoint_max_bytes']:raise ValueError('Evidence checkpoint archive cap')
                h=hashlib.sha256(payload).hexdigest()
                # Keep original native delta/array archive; transport alone changes.
                local.verify_local('BEFORE_COMMIT_'+name)
                target=folder/(h+'.tar')
                with store.atomic(target,len(payload)) as f:f.write(payload)
                receipt=transfer.put(target,'can-c4-local-v1-'+name,c['sync_deadline_epoch'])
                receipt.update(name=name,transaction_through=top,completed=list(completed))
                store.write(folder/'DRIVE_RECEIPT.json',receipt)
                last_cloud_tx=top;cloud_confirmed[:]=completed
            def state_event(label):
                write(label+'.json',dict(phase=phase,epoch=time.time(),counts=counter.state,completed=list(completed)))
            def delta(before,expected_counts,zero=()):
                after=counter.state['confirmed'];difference={key:after[key]-before[key] for key in after}
                if any(difference[key]!=number for key,number in expected_counts.items()) or any(difference[key] for key in zero):raise ValueError('Per-unit native count mismatch: '+json.dumps(difference))
                return difference
            state_event('G0_HOOKS_INSTALLED')
            np.random.seed(c['engineering_seed'])
            tiny=mj.MjModel.from_xml_string(c['tiny_xml']);tiny_data=mj.MjData(tiny);mj.mj_forward(tiny,tiny_data)
            if (tiny.nq,tiny.nv)!=(1,1):raise ValueError('Tiny model dimension mismatch')
            phase='G1'
            asset_root=Path(rs.__file__).parent/'models/assets'
            xml=(base/'inputs/demo_1/MODEL_ORIGINAL.xml').read_text()
            if sha(base/'inputs/demo_1/MODEL_ORIGINAL.xml')!=c['raw_xml_sha256']:raise ValueError('Raw XML drift')
            compiled_xml=canonical_xml(xml,asset_root,c['assets'])
            direct=binding.MjSim.from_xml_string(compiled_xml)
            def model_check(sim):
                if (sim.model.nq,sim.model.nv,sim.model.na)!=(37,33,0):raise ValueError('Actual Can model dimensions differ')
                if sim.model.opt.timestep!=.002:raise ValueError('Actual physics timestep differs')
                for name in c['cameras']:sim.model.camera_name2id(name)
            model_check(direct)
            def context(sim):
                ctx=binding.MjRenderContextOffscreen(sim,device_id=-1,max_width=84,max_height=84)
                ctx.vopt.geomgroup[0]=0;ctx.vopt.geomgroup[1]=1;contexts.append(ctx);return ctx
            context(direct)
            phase='G2'
            def image(sim,stem):
                result={}
                for camera in c['cameras']:
                    img=sim.render(84,84,camera_name=camera,depth=False)
                    store.append(output/'IMAGE_FORMAT_AUDIT.jsonl',dict(stem=stem,camera=camera,shape=list(img.shape),dtype=str(img.dtype),finite=bool(np.isfinite(img).all()),minimum=float(np.min(img)) if np.isfinite(img).all() else None,maximum=float(np.max(img)) if np.isfinite(img).all() else None))
                    if img.shape!=(84,84,3) or img.dtype!=np.uint8 or np.ptp(img)==0:raise ValueError('Invalid/constant RGB')
                    target=output/'frames'/(stem+'_'+camera+'.npy')
                    with store.atomic(target,84*84*3+1024) as f:np.save(f,img,allow_pickle=False)
                    result[camera]=dict(path=target.relative_to(output).as_posix(),sha256=sha(target),pixel_sha256=hashlib.sha256(img.tobytes()).hexdigest())
                return result
            def camera_direction(sim,camera,rgb_record):
                camera_id=sim.model.camera_name2id(camera)
                labels=sim.render(84,84,camera_name=camera,depth=False,segmentation=True)
                store.append(output/'IMAGE_FORMAT_AUDIT.jsonl',dict(kind='segmentation',camera=camera,shape=list(labels.shape),dtype=str(labels.dtype),finite=bool(np.isfinite(labels).all())))
                if labels.shape!=(84,84,2):raise ValueError('Camera label shape')
                target=output/'frames'/('orientation_'+camera+'_labels.npy')
                with store.atomic(target,84*84*2*4+1024) as f:np.save(f,labels,allow_pickle=False)
                landmarks=[]
                for name in c['orientation_landmarks']:
                    if name not in sim.model.geom_names:continue
                    ident=sim.model.geom_name2id(name)
                    mask=(labels[:,:,0]==int(mj.mjtObj.mjOBJ_GEOM))&(labels[:,:,1]==ident)
                    yy,xx=np.where(mask)
                    if len(xx)<c['orientation_minimum_pixels']:continue
                    pred=project(sim.data.geom_xpos[ident],sim.data.cam_xpos[camera_id],sim.data.cam_xmat[camera_id],sim.model.cam_fovy[camera_id])
                    if not (xx.min()-1<=pred[0]<=xx.max()+1 and yy.min()-1<=pred[1]<=yy.max()+1):continue
                    landmarks.append(dict(name=name,predicted=pred.tolist(),measured=[float(xx.mean()),float(yy.mean())],visible_pixels=len(xx)))
                pairs=compare_landmarks(landmarks,c['orientation_minimum_separation_pixels'])
                return dict(camera=camera,rgb=rgb_record,labels=dict(path=target.relative_to(output).as_posix(),sha256=sha(target)),camera_position=sim.data.cam_xpos[camera_id].tolist(),camera_rotation=sim.data.cam_xmat[camera_id].reshape(3,3).tolist(),fovy=float(sim.model.cam_fovy[camera_id]),landmarks=landmarks,pairs=pairs,convention='OpenGLrawarrayrowincreasesup',scene_changed=False)
            states={name:np.load(base/'inputs'/name/'raw_state_audit_only.npy',allow_pickle=False) for name in ('demo_1','demo_2')}
            actions={name:np.load(base/'inputs'/name/'raw_action.npy',allow_pickle=False) for name in states}
            def legal(sim):
                return {name:dict(qpos=float(sim.data.qpos[sim.model.get_joint_qpos_addr(name)]),qvel=float(sim.data.qvel[sim.model.get_joint_qvel_addr(name)])) for name in c['joint_whitelist']}
            for episode,indices in c['rgb_indices'].items():
                for index in indices:
                    guard();raw=states[episode][index]
                    direct.set_state_from_flattened(raw)
                    if direct.get_state().flatten().tobytes()!=raw.tobytes():raise ValueError('Pre-forward direct-copy mismatch')
                    direct.forward()
                    if direct.get_state().flatten().tobytes()!=raw.tobytes():raise ValueError('Post-forward raw state changed; no tolerance relaxation')
                    one=image(direct,episode+'_'+str(index)+'_repeat0');two=image(direct,episode+'_'+str(index)+'_repeat1')
                    if any(one[n]['pixel_sha256']!=two[n]['pixel_sha256'] for n in one):raise ValueError('Same-context RGB repeat mismatch')
                    record=dict(kind='state_rgb',episode=episode,index=index,legal_proprio=legal(direct),images=one,repeat=two,convention='opengl_no_flip')
                    if episode=='demo_1' and index==0:
                        record['camera_direction']=[camera_direction(direct,camera,one[camera]) for camera in c['cameras']]
                    records.append(record);store.append(output/'MEASUREMENTS.jsonl',record)
            completed.append('G2_SIX_STATE_RGB_SAMPLES');state_event('G2_COMPLETE')
            commit_stage('G2_SIX_STATE_RGB',records)
            # Finish the first context before constructing the controlled env.
            direct.free();direct=None;contexts.clear()
            phase='CALIBRATION_SETUP'
            kwargs=json.loads((base/'inputs/env_args.json').read_text())['env_kwargs']
            kwargs.update(has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,hard_reset=False)
            env=rs.make('PickPlaceCan',**kwargs)
            # Already qualified seed correction from the closed continuation/C3.
            env.seed=c['engineering_seed'];env.rng=np.random.default_rng(c['engineering_seed'])
            env.reset_from_xml_string(compiled_xml);model_check(env.sim)
            if env.action_dim!=7 or env.lite_physics or env.control_freq!=20:raise ValueError('Actual control interface differs')
            robot=env.robots[0]
            if list(robot.arms)!=['right'] or len(robot.part_controllers)!=2:raise ValueError('Expected one arm and one gripper part')
            arm=robot.part_controllers['right'];gripper_name=robot.get_gripper_name('right')
            if arm.input_ref_frame!='world' or arm.input_type!='delta' or arm._goal_update_mode!='achieved' or arm.impedance_mode!='fixed':raise ValueError('OSC mode differs')
            if arm.interpolator_pos is not None or arm.interpolator_ori is not None:raise ValueError('Unregistered interpolation')
            context(env.sim)
            spec=mj.mjtState.mjSTATE_INTEGRATION
            integration=np.empty(mj.mj_stateSize(env.sim.model._model,spec),dtype=np.float64)
            goal_events=[];format_events=[]
            from robosuite.controllers.composite.composite_controller import CompositeController
            original_goal=CompositeController.set_goal;original_format=PandaGripper.format_action
            def capture_goal(self,action):
                value=original_goal(self,action)
                goal_events.append(dict(action=np.asarray(action).tolist(),position=self.part_controllers['right'].goal_pos.copy(),orientation=self.part_controllers['right'].goal_ori.copy()))
                return value
            def capture_format(self,action):
                before=self.current_action.copy();value=original_format(self,action)
                format_events.append(dict(action=np.asarray(action).tolist(),before=before,after=np.asarray(value).copy()))
                return value
            # These Python observation hooks do not wrap a native transaction;
            # nested native API calls remain independently precharged.
            original_pair=[(CompositeController,'set_goal',original_goal),(PandaGripper,'format_action',original_format)]
            CompositeController.set_goal=capture_goal;PandaGripper.format_action=capture_format
            try:
                def reset_recipe(label):
                    guard();requests.append(label)
                    before_counts=counter.state['confirmed']
                    write('CURRENT_UNIT.json',dict(status='RESET_RECIPE_PENDING',label=label,completed=completed,requests=requests))
                    mj.mj_resetData(env.sim.model._model,env.sim.data._data)
                    env.deterministic_reset=True
                    try:env._reset_internal()
                    finally:env.deterministic_reset=False
                    env.sim.set_state_from_flattened(states['demo_1'][0]);env.sim.forward()
                    for part in robot.part_controllers.values():part.update(force=True)
                    robot.composite_controller.update_state();robot.composite_controller.reset()
                    env._obs_cache={};env._reset_observables()
                    env.cur_time=float(states['demo_1'][0,0]);env.timestep=0;env.done=False
                    robot.composite_controller.set_goal(np.zeros(7))
                    arm=robot.part_controllers['right'];grip=robot.gripper['right']
                    if np.any(grip.current_action):raise ValueError('New-stack zero-memory reset failed')
                    if not check(arm.goal_pos,arm.ref_pos) or not check(arm.goal_ori,arm.ref_ori_mat,'rotation'):raise ValueError('Zero command algebra failed')
                    mj.mj_getState(env.sim.model._model,env.sim.data._data,integration,spec)
                    controllers={name:{k:v for k,v in vars(part).items() if k not in ('sim','model')} for name,part in robot.part_controllers.items()}
                    observables={name:vars(value) for name,value in env._observables.items()}
                    buffers={name:value for name,value in vars(robot).items() if name.startswith('recent_')}
                    model_state=counter.call('model_state_get',env.sim.model._model.__getstate__)
                    task_state={name:getattr(env,name) for name in ('objects_in_bins','obj_to_use','object_id','deterministic_reset') if hasattr(env,name)}
                    callable_sources={str((Path(rs.__file__).parent.parent/rel).resolve()):h for rel,h in c['installed_source_files'].items() if rel.startswith('robosuite/')}
                    signature=digest(dict(model=model_state,integration=integration,controllers=controllers,gripper=grip.current_action,observables=observables,buffers=buffers,task_state=task_state,obs_cache=env._obs_cache,time=env.cur_time,timestep=env.timestep,done=env.done,numpy_rng=np.random.get_state(),env_rng=env.rng.bit_generator.state),references={'environment':env,'robot0':robot},callable_sources=callable_sources)
                    changes=delta(before_counts,{'reset_data':1,'flat_set':1,'flat_get':1,'state_get':1,'model_state_get':1},zero=('physics','split_step','model_factory','data_factory','mjr_context','gl_context','scene_factory'))
                    store.append(output/'RESET_DELTAS.jsonl',dict(label=label,counts=changes,start_signature=signature))
                    return signature,arm.ref_pos.copy(),arm.ref_ori_mat.copy(),grip.current_action.copy()
                signature,p,R,g=reset_recipe('baseline');baseline_images=image(env.sim,'baseline')
                again,_,_,_=reset_recipe('baseline_repeat');repeat_images=image(env.sim,'baseline_repeat')
                if signature!=again:raise ValueError('Full canonical new-stack start is not repeatable')
                if any(baseline_images[n]['pixel_sha256']!=repeat_images[n]['pixel_sha256'] for n in baseline_images):raise ValueError('Canonical baseline RGB differs')
                completed.append('CANONICAL_START_REPEATABLE');phase='CALIBRATION'
                baseline_record=dict(kind='canonical_baseline',start_signature=signature,repeat_signature=again,before=baseline_images,after=repeat_images)
                commit_stage('CANONICAL_BASELINES',[baseline_record])
                for condition in c['conditions']:
                    guard();start_hash,p,R,g=reset_recipe(condition['id'])
                    if start_hash!=signature:raise ValueError('Independent calibration start drift')
                    before=image(env.sim,condition['id']+'_before')
                    action=np.asarray(condition['action'],dtype=np.float64);want=expected(action,p,R,g)
                    # Pure scale_action clipping query: no extra goal/control or
                    # gripper-memory update is introduced by this check.
                    scaled=robot.part_controllers['right'].scale_action(action[:6]*2)
                    if not check(scaled,want['scaled_arm']):raise ValueError('Input clipping/scaling algebra differs')
                    gi=len(goal_events);fi=len(format_events);t0=float(env.sim.data.time)
                    control_counts=counter.state['confirmed']
                    write('CURRENT_UNIT.json',dict(status='CONTROL_PENDING',condition=condition['id'],completed=completed))
                    env.step(action)
                    control_delta=delta(control_counts,{'physics':25,'split_step':0},zero=('reset_data','flat_set','model_factory','data_factory','mjr_context','gl_context','scene_factory'))
                    if len(goal_events)!=gi+1 or len(format_events)!=fi+1:raise ValueError('Gripper/goal update frequency differs from one per policy control')
                    event=goal_events[-1];formatted=format_events[-1]
                    if not check(event['position'],want['position']) or not check(event['orientation'],want['orientation'],'rotation') or not check(formatted['after'],want['formatted_gripper'],'gripper'):raise ValueError('Control command algebra failed')
                    dt=float(env.sim.data.time)-t0
                    dt_bound=64*np.finfo(np.float64).eps*max(1.,abs(t0)+.05)
                    if abs(dt-.05)>dt_bound:raise ValueError('20Hz clock mismatch')
                    # Synchronize the derived post-step kinematics explicitly;
                    # controller.ref_pos was cached before the final physics step.
                    env.sim.forward()
                    after=image(env.sim,condition['id']+'_after')
                    post_ee=env.sim.data.get_site_xpos(robot.gripper['right'].important_sites['grip_site']).copy()
                    post_can=env.sim.data.get_body_xpos('Can_main').copy()
                    record=dict(kind='calibration',condition=condition['id'],action=action.tolist(),start_signature=start_hash,control_native_delta=control_delta,dt=dt,position_goal_error=float(np.max(np.abs(event['position']-want['position']))),rotation_goal_error=float(np.max(np.abs(event['orientation']-want['orientation']))),gripper_before=formatted['before'].tolist(),gripper_after=formatted['after'].tolist(),goal_updates=1,format_updates=1,before=before,after=after,post_ee_world=post_ee.tolist(),post_can_world=post_can.tolist(),physical_displacement_diagnostic_only=(post_ee-p).tolist())
                    records.append(record);store.append(output/'MEASUREMENTS.jsonl',record)
                    completed.append(condition['id']);write('CURRENT_UNIT.json',dict(status='CONTROL_LOCAL_COMPLETE_UNSYNCED',condition=condition['id'],completed=completed))
                    commit_stage(condition['id'],[record])
                    write('CURRENT_UNIT.json',dict(status='CONTROL_DRIVE_CONFIRMED',condition=condition['id'],completed=completed,cloud_confirmed=cloud_confirmed))
                if counter.state['confirmed']['physics']!=350:raise ValueError('Expected exactly350 Python-visible mj_step calls')
                write('MEASUREMENTS.json',records)
                result=dict(status='C1_PREREQUISITE_DIAGNOSTIC_PASS',completed=completed,cloud_confirmed=cloud_confirmed,controls_completed=14,state_rgb_cases=6,native_counts=counter.state,scope='New-stack reset/RGB/command semantics only; no historical action alignment or student qualification',action_alignment='UNQUALIFIED',student='NOT_MEASURED')
            finally:
                for target,name,original in reversed(original_pair):setattr(target,name,original)
    except BaseException as exc:
        result=dict(status='C1_PREREQUISITE_CLOSED_FAILED_OR_UNKNOWN',phase=phase,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),completed=completed,cloud_confirmed=cloud_confirmed,controls_completed=sum(1 for item in completed if item in {r['id'] for r in conditions()}),native_counts=counter.state if counter else None,action_alignment='UNQUALIFIED',student='NOT_MEASURED')
    finally:
        # Instrumentation is restored before destructor cleanup; cleanup is not
        # additional experiment work and is explicitly outside API-call totals.
        cleanup=[]
        for obj in (env,direct):
            if obj is not None:
                try:obj.close() if hasattr(obj,'close') else obj.free()
                except BaseException as exc:cleanup.append(repr(exc))
        contexts.clear();gc.collect();sys.unraisablehook=old_unraisable
        if cleanup or unraisable:
            result['status']='C1_PREREQUISITE_CLOSED_CLEANUP_UNKNOWN'
            result['unraisable_cleanup_errors']=unraisable
        if counter:
            counter.store.write(output/'FINAL_RESULT.json',dict(result,epoch=time.time(),elapsed_seconds=time.monotonic()-started,cleanup_errors=cleanup,cleanup_native_calls_separately_observed=False))
            counter.close()
        else:
            with (output/'FINAL_RESULT.json').open('x') as f:json.dump(dict(result,epoch=time.time(),cleanup_errors=cleanup),f,indent=2)
    print(json.dumps(dict(status=result['status'],phase=phase,elapsed_seconds=time.monotonic()-started)),flush=True)


if __name__=='__main__':main(sys.argv[1])
