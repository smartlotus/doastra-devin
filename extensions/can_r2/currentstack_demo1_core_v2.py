"""One current-stack execution of the fixed train demo1 action tape.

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
class ResetDriftObserved(RuntimeError):pass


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



def persist_then_canonical_gate(store,output,label,components,tree,pre_tree,*,references,persister,component_digest,ordered_names_sha256,target_bound_signature,observation_paths):
    """The actual production gate persists its complete failing inputs first."""
    paths=persister(store,output,label+'_final',components,tree,references=references)
    component_sha256=hashlib.sha256(json.dumps(tree,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    bound=hashlib.sha256(json.dumps(dict(component_sha256=component_sha256,ordered_names_sha256=ordered_names_sha256),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    nonobs=lambda value:{k:v for k,v in value.items() if k not in ('observables','obs_cache')}
    reason=None
    if component_sha256!=component_digest:reason='Original digest algebra changed'
    elif nonobs(tree)!=nonobs(pre_tree):reason='Forced sampling mutated complete non-observation state'
    elif bound!=target_bound_signature:reason='Rendered-context canonical differs from qualified C2 signature'
    if reason:
        observed=[]
        for relative in observation_paths:
            path=Path(output)/relative
            observed.append(dict(path=relative,bytes=path.stat().st_size,sha256=sha(path)))
        from extensions.can_r2.min_path_snapshot_v2 import changed_paths
        store.write(Path(output)/'components'/(label+'_FAILED_CANONICAL_GATE.json'),dict(status='FAILED_NOT_QUALIFIED',reason=reason,component_sha256=component_sha256,bound_signature=bound,expected_bound_signature=target_bound_signature,non_observation_differences=changed_paths(nonobs(pre_tree),nonobs(tree)),component_files=paths,observation_files=observed,old_gate_not_relaxed=True))
        raise ResetDriftObserved(reason)
    return component_sha256,bound,paths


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


def load_audit_states(base,contract):
    """Read the two exact frozen audit arrays before importing native simulation."""
    base=Path(base)
    states={}
    for name in ('demo_1',):
        relative=name+'/raw_state_audit_only.npy'
        path=base/'inputs'/relative
        if sha(path)!=contract['input_files'][relative]['sha256']:
            raise ValueError('Frozen audit-state input bytes differ: '+relative)
        states[name]=np.load(path,allow_pickle=False)
    return states


def inject_audit_start_state(sim,states):
    """Unchanged demo_1 state0 selection and original two native boundaries."""
    raw=states['demo_1'][0]
    sim.set_state_from_flattened(raw)
    sim.forward()


def main(base):
    base=Path(base).resolve();c=json.loads((base/'NATIVE_CONTRACT.json').read_text())
    if sha(base/'NATIVE_CONTRACT.json')!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256'):raise ValueError('External contract anchor required')
    if c['status']!='FROZEN_CAN_CURRENTSTACK_DEMO1_V1' or c['job']!='CAN_CURRENTSTACK_DEMO1_EPISODE_V1' or c['controls']!=118 or c['teacher_controls'] or c['free_replay_controls']:raise ValueError('Only frozen current-stack one-episode scope is admitted')
    from extensions.can_r2.currentstack_episode_data_v2 import load_tape,EpisodeWriter
    tape=load_tape(base,c)
    if c['episode_input']['new_observations_planned']!=119 or c['episode_input']['new_actions_planned']!=118:raise ValueError('One exact current-stack episode only')
    for rel,h in c['source_files'].items():
        if sha(base/'source'/rel)!=h:raise ValueError('Native source drift: '+rel)
    for rel,item in c['reference_files'].items():
        path=base/'source'/rel
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:raise ValueError('Closed reference bytes differ')
    model_reference=json.loads((base/'source'/c['model_reference_path']).read_text())
    if model_reference!=c['baseline_model_reference']:raise ValueError('Model reference metadata mismatch')
    if not (base/'ENVIRONMENT_RESTORED.json').exists() or not (base/'STORAGE_PROBE.json').exists():raise ValueError('Actual fresh restore/write-readback receipts required')
    probe=json.loads((base/'STORAGE_PROBE.json').read_text())
    if probe.get('status')!='CURRENT_VM_PROVIDER_STORAGE_PROBE_PASS' or probe['receipt'].get('provider_readback') is not True:raise ValueError('Own actual provider proof required')
    from extensions.can_r2.min_path_drive_v2 import PublicDrive
    from extensions.can_r2.c4_provider import system_runner
    from extensions.can_r2 import scoped_local_loader_v1 as local
    restored=json.loads((base/'ENVIRONMENT_RESTORED.json').read_text())
    transfer=PublicDrive(base,c,runner=system_runner(base,c,restored['provider_python_executable']))
    output=base/'run';output.mkdir(exist_ok=False)
    started=time.monotonic();phase='G0';env=None;direct=None;contexts=[];counter=None
    records=[];completed=[];requests=[];cloud_confirmed=[];last_cloud_tx=0;observation=None;episode_writer=None
    native_boundaries={}
    old_unraisable=sys.unraisablehook;unraisable=[]
    def capture_unraisable(event):
        unraisable.append(dict(type=getattr(event.exc_type,'__name__',str(event.exc_type)),error=str(event.exc_value)))
        old_unraisable(event)
    sys.unraisablehook=capture_unraisable
    def guard():
        if (base/'STOP').exists():raise StopPrerequisite('Scoped STOP at a native API/condition boundary')
        if time.time()>c['stop_new_native_epoch']:raise StopPrerequisite('Actual credential/provider closeout boundary')
    try:
        # Import and hook installation must precede the first model construction.
        guard()
        states=load_audit_states(base,c)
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
        from extensions.can_r2.min_path_artifacts import native_storage_limits,archive_files
        limits=native_storage_limits(output,c['call_caps'])
        with (output/'ACTUAL_STORAGE_ADMISSION.json').open('x') as f:json.dump(limits,f,indent=2)
        counter=NativeCalls(output,c['call_caps'],c['owner'],output_bytes=limits['output_bytes'],ledger_bytes=limits['ledger_bytes'],free_floor_bytes=limits['free_floor_bytes'])
        original_call=counter.call
        def guarded_call(*args,**kwargs):
            guard();value=original_call(*args,**kwargs)
            if args[0] in ('forward','physics','split_step','reset_data','flat_set'):
                native_boundaries[args[0]]=dict(count=counter.state['confirmed'][args[0]],transaction=counter.state['last_committed_transaction_id'],physics_time=None if env is None else float(env.sim.data.time))
            return value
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
                    files.extend(output/path for path in measurement.get('component_files',[]))
                files=sorted(set(files))
                # Stream actual raw model bytes into an immutable stage TAR.
                # No fixed64MiB/output/checkpoint user cap and no BytesIO copy.
                local.verify_local('BEFORE_COMMIT_'+name)
                target=folder/'CHECKPOINT_PAYLOAD.tar'
                archive_files(target,files,output,store=store)
                receipt=transfer.put(target,'can-currentstack-demo1-ep1-'+name,c['sync_deadline_epoch'])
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
            asset_root=Path(rs.__file__).parent/'models/assets'
            xml=(base/'inputs/demo_1/MODEL_ORIGINAL.xml').read_text()
            if sha(base/'inputs/demo_1/MODEL_ORIGINAL.xml')!=c['raw_xml_sha256']:raise ValueError('Raw XML drift')
            compiled_xml=canonical_xml(xml,asset_root,c['assets'])
            phase='VISUAL_FIXED_MODEL'
            direct=binding.MjSim.from_xml_string(compiled_xml)
            def model_check(sim):
                if (sim.model.nq,sim.model.nv,sim.model.na)!=(37,33,0):raise ValueError('Actual Can model dimensions differ')
                if sim.model.opt.timestep!=.002:raise ValueError('Actual physics timestep differs')
                for name in c['cameras']:sim.model.camera_name2id(name)
            model_check(direct)
            def context(sim):
                if sim.model.vis.global_.offwidth<84 or sim.model.vis.global_.offheight<84:raise ValueError('Unregistered framebuffer resize would alter model/context budget')
                ctx=binding.MjRenderContextOffscreen(sim,device_id=-1,max_width=84,max_height=84)
                ctx.vopt.geomgroup[0]=0;ctx.vopt.geomgroup[1]=1;contexts.append(ctx);return ctx
            context(direct)
            phase='G2'
            def image(sim,stem):
                result={}
                for camera in c['cameras']:
                    img=sim.render(84,84,camera_name=camera,depth=False)
                    store.append(output/'IMAGE_FORMAT_AUDIT.jsonl',dict(stem=stem,camera=camera,physics_time=float(sim.data.time),sim_role='direct' if sim is direct else 'controlled_env',existing_native_boundaries=dict(native_boundaries),shape=list(img.shape),dtype=str(img.dtype),finite=bool(np.isfinite(img).all()),minimum=float(np.min(img)) if np.isfinite(img).all() else None,maximum=float(np.max(img)) if np.isfinite(img).all() else None))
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
            def legal(sim):
                return {name:dict(qpos=float(sim.data.qpos[sim.model.get_joint_qpos_addr(name)]),qvel=float(sim.data.qvel[sim.model.get_joint_qvel_addr(name)]),qpos_index=int(sim.model.get_joint_qpos_addr(name)),qvel_index=int(sim.model.get_joint_qvel_addr(name))) for name in c['joint_whitelist']}
            # Preserve the original renderer-before-controller initialization
            # order with only one2-view warmup, not a repeated six-state gate.
            guard();raw=states['demo_1'][0]
            direct.set_state_from_flattened(raw)
            if direct.get_state().flatten().tobytes()!=raw.tobytes():raise ValueError('Warmup pre-forward state identity differs')
            direct.forward()
            if direct.get_state().flatten().tobytes()!=raw.tobytes():raise ValueError('Warmup post-forward state identity differs')
            warmup=image(direct,'renderer_warmup')
            record=dict(kind='renderer_warmup',episode='demo_1',index=0,images=warmup,legal_proprio=legal(direct),new_visual_qualification=False,reused_parent_visual_cases=6)
            records.append(record);store.append(output/'MEASUREMENTS.jsonl',record)
            completed.append('RENDERER_WARMUP_ONLY');state_event('RENDERER_WARMUP_COMPLETE')
            commit_stage('RENDERER_WARMUP',[record])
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
            write('INTEGRATION_LAYOUT.json',dict(spec=int(spec),vector_length=int(integration.size),dtype=integration.dtype.str,flags={name:int(value) for name,value in getattr(mj.mjtState,'__members__',{}).items()},layout_scope='Named bit flags, not claimed per-field vector offsets'))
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
                from extensions.can_r2.visual_action_snapshot_v1 import persist as persist_payload,changed_paths
                def persist(store,output,name,values,tree,*,references):
                    return persist_payload(store,output,name,values,tree,references=references,model_reference=c['baseline_model_reference'])
                baseline_tree=None
                callable_sources={str((Path(rs.__file__).parent.parent/rel).resolve()):h for rel,h in c['installed_source_files'].items() if rel.startswith('robosuite/')}
                refs={'environment':env,'robot0':robot}
                phase_files=[]
                from extensions.can_r2.canonical_observation_v1 import ObservationLedger
                from extensions.can_r2.canonical_oracle_v2 import evaluate as observation_oracle
                cfg=c['observation_contract'];emitted_paths=[]
                old_tree=json.loads((base/'source'/cfg['old_baseline_path']).read_text())['fingerprint']
                body_id=env.sim.model.body_name2id(robot.robot_model.eef_name['right'])
                can_id=env.obj_body_id['Can'];site_id=robot.eef_site_id['right']
                def arrays_at_sensor(name):
                    d=env.sim.data
                    return dict(joint_pos=np.array(d.qpos[robot._ref_joint_pos_indexes]),joint_vel=np.array(d.qvel[robot._ref_joint_vel_indexes]),gripper_pos=np.array(d.qpos[robot._ref_gripper_joint_pos_indexes['right']]),gripper_vel=np.array(d.qvel[robot._ref_gripper_joint_vel_indexes['right']]),eef_site_pos=np.array(d.site_xpos[site_id]),eef_body_wxyz=np.array(d.body_xquat[body_id]),eef_site_matrix=np.array(d.site_xmat[site_id]).reshape(3,3),Can_pos=np.array(d.body_xpos[can_id]),Can_wxyz=np.array(d.body_xquat[can_id]))
                def emit_observation(record):
                    audits=[];failure=None
                    try:
                        for event in record['events']:
                            if event['kind']=='_sensor':audits.append(observation_oracle(event['name'],event['value'],event['arrays_read_boundary']))
                    except Exception as exc:failure=dict(error_type=type(exc).__name__,error=str(exc))
                    record.update(independent_legacy_oracle=audits,oracle_failure=failure)
                    relative=Path('observations')/('update_'+str(record['update'])+'.json')
                    store.write(output/relative,record);emitted_paths.append(relative.as_posix())
                    if failure:raise ValueError('Observation oracle failed; original callback evidence saved')
                observation=ObservationLedger(env,cfg,emit_observation,arrays_at_sensor,lambda:dict(native_boundaries))
                write('OBSERVATION_ORDER.json',dict(original_order=cfg['original_order'],order=observation.order,sha256=observation.order_sha256,semantics=cfg['semantics']))
                def read_components():
                    mj.mj_getState(env.sim.model._model,env.sim.data._data,integration,spec)
                    controllers={name:{k:v for k,v in vars(part).items() if k not in ('sim','model')} for name,part in robot.part_controllers.items()}
                    observables={name:vars(value) for name,value in env._observables.items()}
                    buffers={name:value for name,value in vars(robot).items() if name.startswith('recent_')}
                    model_state=counter.call('model_state_get',env.sim.model._model.__getstate__)
                    task_state={name:getattr(env,name) for name in ('objects_in_bins','obj_to_use','object_id','deterministic_reset') if hasattr(env,name)}
                    return dict(model=model_state,integration=integration.copy(),controllers=controllers,gripper=robot.gripper['right'].current_action,observables=observables,buffers=buffers,task_state=task_state,obs_cache=env._obs_cache,time=env.cur_time,timestep=env.timestep,done=env.done,numpy_rng=np.random.get_state(),env_rng=env.rng.bit_generator.state)
                def non_observation(tree):return {k:v for k,v in tree.items() if k not in ('observables','obs_cache')}
                def python_point(label,point):
                    values=dict(controllers={name:{k:v for k,v in vars(part).items() if k not in ('sim','model')} for name,part in robot.part_controllers.items()},observables={name:vars(value) for name,value in env._observables.items()},buffers={name:value for name,value in vars(robot).items() if name.startswith('recent_')},numpy_rng=np.random.get_state(),env_rng=env.rng.bit_generator.state,time=env.cur_time,timestep=env.timestep,done=env.done,gripper=robot.gripper['right'].current_action)
                    from extensions.can_r2.min_path_diagnostic_v3 import diagnostic_values
                    exceptions=[]
                    observed=diagnostic_values(values,refs,exceptions=exceptions)
                    tree=fingerprint(observed,refs,callable_sources)
                    note=output/'components'/(label+'_'+point)/'DIAGNOSTIC_SCOPE.json'
                    store.write(note,dict(qualification=False,scope='Pre-reset diagnostic only; not canonical signature',object_array_observations=exceptions))
                    phase_files.append(note.relative_to(output).as_posix())
                    phase_files.extend(persist(store,output,label+'_'+point,observed,tree,references=refs))
                def reset_recipe(label):
                    nonlocal baseline_tree
                    phase_files.clear()
                    guard();requests.append(label)
                    before_counts=counter.state['confirmed']
                    write('CURRENT_UNIT.json',dict(status='RESET_RECIPE_PENDING',label=label,completed=completed,requests=requests))
                    python_point(label,'entry')
                    mj.mj_resetData(env.sim.model._model,env.sim.data._data)
                    env.deterministic_reset=True
                    try:env._reset_internal()
                    finally:env.deterministic_reset=False
                    python_point(label,'rebuilt')
                    inject_audit_start_state(env.sim,states)
                    python_point(label,'injected_forward')
                    for part in robot.part_controllers.values():part.update(force=True)
                    robot.composite_controller.update_state();robot.composite_controller.reset()
                    env._obs_cache={};env._reset_observables()
                    env.cur_time=float(states['demo_1'][0,0]);env.timestep=0;env.done=False
                    robot.composite_controller.set_goal(np.zeros(7))
                    arm=robot.part_controllers['right'];grip=robot.gripper['right']
                    if np.any(grip.current_action):raise ValueError('New-stack zero-memory reset failed')
                    if not check(arm.goal_pos,arm.ref_pos) or not check(arm.goal_ori,arm.ref_ori_mat,'rotation'):raise ValueError('Zero command algebra failed')
                    pre_values=read_components();pre_tree=fingerprint(pre_values,refs,callable_sources)
                    pre_path=Path('components')/(label+'_pre_force.json');store.write(output/pre_path,dict(fingerprint=pre_tree,scope='Complete pre-force fingerprint; matching model/integration raw retained in post-force payload'))
                    phase_files.append(pre_path.as_posix())
                    old_difference=changed_paths(non_observation(old_tree),non_observation(pre_tree))
                    write(label+'_OLD_NONOBS_COMPARE.json',dict(changed_paths=old_difference))
                    if old_difference:
                        persist(store,output,label+'_failed_pre_force',pre_values,pre_tree,references=refs)
                        raise ResetDriftObserved('Non-observation reset state differs from frozen old baseline')
                    # _reset_internal above already reset all26 observables once.
                    # No second reset, flag assignment or timer correction here.
                    observation.initialize_after_existing_reset(label)
                    components=read_components()
                    tree=fingerprint(components,refs,callable_sources)
                    component_signature,signature,persisted_paths=persist_then_canonical_gate(store,output,label,components,tree,pre_tree,references=refs,persister=persist,component_digest=digest(components,references=refs,callable_sources=callable_sources),ordered_names_sha256=observation.order_sha256,target_bound_signature=c['qualified_c2_bound_signature'],observation_paths=list(emitted_paths))
                    phase_files.extend(persisted_paths)
                    store.append(output/'BOUND_SIGNATURES.jsonl',dict(label=label,component_sha256=component_signature,ordered_names_sha256=observation.order_sha256,bound_signature=signature,old_signature_reference='3a1ef6050092beae2de08929c79e7d86b01ef008fbebae4c58f1f910d29f2210',qualified_parent_bound_signature=c['qualified_c2_bound_signature']))
                    phase_files.extend(emitted_paths);emitted_paths.clear()

                    differences=changed_paths(baseline_tree,tree) if baseline_tree is not None else []
                    if baseline_tree is None:baseline_tree=tree
                    component_record=dict(kind='component_reset',label=label,component_signature=component_signature,bound_signature=signature,ordered_names_sha256=observation.order_sha256,changed_paths=differences,component_files=list(phase_files))
                    changes=delta(before_counts,{'reset_data':1,'flat_set':1,'flat_get':1,'state_get':2,'model_state_get':2},zero=('physics','split_step','model_factory','data_factory','mjr_context','gl_context','scene_factory'))
                    store.append(output/'RESET_DELTAS.jsonl',dict(label=label,counts=changes,start_signature=signature))
                    commit_stage('RESET_'+label,[component_record])
                    return signature,arm.ref_pos.copy(),arm.ref_ori_mat.copy(),grip.current_action.copy()
                # Qualified renderer/controller/canonical order above is retained.
                signature,p,R,g=reset_recipe('baseline')
                indexes=np.asarray([env.sim.model.get_joint_qpos_addr(name) for name in c['joint_whitelist']],dtype=int)
                velocity_indexes=np.asarray([env.sim.model.get_joint_qvel_addr(name) for name in c['joint_whitelist']],dtype=int)
                if indexes.tolist()!=list(range(9)) or velocity_indexes.tolist()!=list(range(9)):raise ValueError('Named current9D joint mapping differs')
                write('EPISODE_JOINT_MAPPING.json',dict(names=c['joint_whitelist'],qpos=indexes.tolist(),qvel=velocity_indexes.tolist(),raw71D_policy_feature=False))
                low,high=env.action_spec
                if np.asarray(low).shape!=(7,) or np.asarray(high).shape!=(7,) or np.any(tape<low) or np.any(tape>high):raise ValueError('Original tape outside actual interface; no clipping allowed')
                if bool(env._check_success()):raise ValueError('Initial task already successful; not a new complete demonstration')
                episode_writer=EpisodeWriter(store,output,tape,c)
                predicate_source=Path(inspect.getsourcefile(type(env)._check_success)).resolve()
                predicate_key='robosuite/environments/manipulation/pick_place.py'
                if sha(predicate_source)!=c['installed_source_files'][predicate_key]:raise ValueError('Original task predicate source changed')
                def task_geometry():
                    original=bool(env._check_success())
                    return dict(original_success=original,predicate_source_sha256=sha(predicate_source),predicate_qualname=type(env)._check_success.__qualname__,single_object_mode=int(env.single_object_mode),object_id=int(env.object_id),active_object=env.obj_to_use,object_names=[obj.name for obj in env.objects],object_positions=[np.array(env.sim.data.body_xpos[env.obj_body_id[obj.name]]).tolist() for obj in env.objects],eef_site_positions=[np.array(env.sim.data.site_xpos[robot.eef_site_id[arm]]).tolist() for arm in robot.arms],bin2_pos=np.asarray(env.bin2_pos).tolist(),bin_size=np.asarray(env.bin_size).tolist(),objects_in_bins=np.asarray(env.objects_in_bins,dtype=int).tolist())
                def observe(index):
                    t=float(env.sim.data.time);images=image(env.sim,'observation_'+str(index).zfill(3))
                    if float(env.sim.data.time)!=t:raise ValueError('Rendering advanced physical clock')
                    return episode_writer.observation(index,np.array(env.sim.data.qpos[indexes],dtype=np.float64),images,t,task_geometry()),images
                initial_paths,initial_images=observe(0)
                completed.append('EPISODE_OBSERVATION_000')
                record=dict(kind='episode_initial',index=0,physics_time=float(env.sim.data.time),images=initial_images,component_files=initial_paths+['episode/STARTED.json','EPISODE_JOINT_MAPPING.json'],start_signature=signature)
                commit_stage('EPISODE_INITIAL',[record]);episode_writer.cloud_confirmed(-1)
                for index in range(118):
                    guard();phase='EPISODE_ACTION_'+str(index).zfill(3)
                    action=np.array(tape[index],copy=True);before_time=float(env.sim.data.time)
                    opened=episode_writer.begin(index,action,before_time)
                    gi=len(goal_events);fi=len(format_events);before_counts=counter.state['confirmed']
                    write('CURRENT_UNIT.json',dict(status='ACTION_OPENED_NO_REPLAY',index=index,completed_actions=len(episode_writer.actions),observations=len(episode_writer.observations)))
                    _,reward,done,info=env.step(action)
                    change=delta(before_counts,{'physics':25,'split_step':0},zero=('reset_data','flat_set','state_get','model_state_get','model_factory','data_factory','mjr_context','gl_context','scene_factory'))
                    if len(goal_events)!=gi+1 or len(format_events)!=fi+1:raise ValueError('Exactly one command and gripper update per applied action required')
                    if np.asarray(goal_events[-1]['action'],dtype=np.float64).tobytes()!=tape[index].tobytes():raise ValueError('Composite received altered original command')
                    env.sim.forward()  # Explicit derived-state boundary; ledger charged.
                    paths,images=observe(index+1)
                    record_path=episode_writer.complete(index,action,float(env.sim.data.time),change,bool(done))
                    record=dict(kind='episode_transition',index=index,action=action.tolist(),before_time=before_time,after_time=float(env.sim.data.time),native_control_delta=change,images=images,component_files=[opened,record_path]+paths+list(emitted_paths),original_reward=float(reward),goal_updates=1,format_updates=1)
                    emitted_paths.clear();completed.append('ACTION_'+str(index).zfill(3));store.append(output/'MEASUREMENTS.jsonl',record)
                    write('CURRENT_UNIT.json',dict(status='ACTION_LOCAL_COMPLETE_UNSYNCED',index=index,completed_actions=len(episode_writer.actions),observations=len(episode_writer.observations)))
                    commit_stage('ACTION_'+str(index).zfill(3),[record]);episode_writer.cloud_confirmed(index)
                    write('CURRENT_UNIT.json',dict(status='ACTION_DRIVE_CONFIRMED',index=index,completed_actions=len(episode_writer.actions),observations=len(episode_writer.observations)))
                success=bool(env._check_success())
                episode,paths=episode_writer.finish(success)
                completed.append('FULL_EPISODE_LOCAL_COMPLETE')
                commit_stage('EPISODE_FINAL',[dict(kind='episode_final',episode=episode,component_files=paths)])
                if counter.state['confirmed']['physics']!=2950:raise ValueError('Exactly118x25 physical steps required')
                for key in ('render','pixels','scene_update'):
                    if counter.state['confirmed'][key]!=240:raise ValueError('Exactly238 dataRGB plus2 independent startupRGB required')
                result=dict(status='CURRENTSTACK_DEMO1_ENGINEERING_EPISODE_QUALIFIED' if success else 'CURRENTSTACK_DEMO1_COMPLETE_TASK_FAILURE',completed=completed,cloud_confirmed=cloud_confirmed,controls_completed=118,observations=119,dataset_RGB=238,diagnostic_RGB=2,episode_result=episode,original_task_success=success,native_counts=counter.state,new_independent_sources=0,historical_action_alignment='UNQUALIFIED',full_C1='UNQUALIFIED',student='NOT_MEASURED',training_updates=0)
            finally:
                if observation is not None:observation.close()
                for target,name,original in reversed(original_pair):setattr(target,name,original)
    except ResetDriftObserved as exc:
        result=dict(status='RESET_COMPONENT_DRIFT_CAPTURED',phase=phase,error_type=type(exc).__name__,error=str(exc),completed=completed,cloud_confirmed=cloud_confirmed,controls_completed=0 if episode_writer is None else len(episode_writer.actions),native_counts=counter.state,action_alignment='UNQUALIFIED',student='NOT_MEASURED',scope='New visual/command prerequisite stopped at canonical mismatch; prior completed visual/control units remain recorded')
    except BaseException as exc:
        result=dict(status='C1_PREREQUISITE_CLOSED_FAILED_OR_UNKNOWN',phase=phase,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),completed=completed,cloud_confirmed=cloud_confirmed,controls_completed=0 if episode_writer is None else len(episode_writer.actions),native_counts=counter.state if counter else None,action_alignment='UNQUALIFIED',student='NOT_MEASURED')
    finally:
        # Instrumentation is restored before destructor cleanup; cleanup is not
        # additional experiment work and is explicitly outside API-call totals.
        if episode_writer is not None and result.get('status')!='CURRENTSTACK_DEMO1_ENGINEERING_EPISODE_QUALIFIED':episode_writer.close_prefix(result.get('error_type',result.get('status')))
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
