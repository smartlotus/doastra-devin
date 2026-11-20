"""C006: at most three zero-action native restores with evidence before strict checks."""
from pathlib import Path
from copy import deepcopy
from contextlib import contextmanager
import argparse,ast,hashlib,json,os,shutil,subprocess,sys,time
import numpy as np
from research.skill_recovery import common,cycle_control
from research.synchronized_visual_capture.ledger import Ledger as BaseLedger,Paused,Exhausted,UnknownWork
from research.synchronized_visual_capture.worker import make_backend,release
from research.privileged_native_cut import native
from research.teacher_state_effect.branch import integration
from research.rotation_reference.runner import query_data,arrays_digest
from research.synchronized_visual_capture.control import same_process

ROOT=common.ROOT;PLAN=ROOT/'plans/20261016_restore_observation';RUN=ROOT/'runs/restore_observation_20261016'
REPORT=ROOT/'reports/restore_observation_20261016';FROZEN=PLAN/'CONTRACT_FROZEN.json'
OLD=ROOT/'runs/multiroot_correction_20261016';LABEL='原生恢复观测诊断'
CASES=[dict(key='F_fresh_A',source_key='6102|visit|2306101612',backend='A'),
       dict(key='P_fresh_B',source_key='6101|visit|2306101608',backend='B'),
       dict(key='F_reused_B',source_key='6102|visit|2306101612',backend='B')]
CAPS=dict(backends=2,restores=3,observations=3,renders=6,controls=0,substeps=0,resets=0,policy_forwards=0,neural_models=0,search=0,new_roots=0)
BYTE_CAP=256*1024*1024;NATIVE_SAVE_LIMIT=24*1024*1024
MISMATCH='genuinely rerendered current input differs; no bank-pixel substitution'
ENV_SITE=Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/Lib/site-packages')

class StoppedPartial(RuntimeError):pass

def check_backend_prefix(state):
    n=sum(state['committed'].values());expected=min(n,2)
    used=state['used']['backends'];actual=state['actual']['backends']
    if used>expected or actual>expected:raise StoppedPartial('released backend reservation without committed observation; reconstruction refused')
    if used!=expected or actual!=expected:raise UnknownWork('backend counts disagree with committed prefix')

def terminal_partial(run,c,state,reason):
    rows=[checked_unit(run,c,x['key']) for x in CASES if state['committed'][x['key']]]
    common.write_json(Path(run)/'RESULT.json',dict(status='STOPPED_PARTIAL',contract_digest=c['digest'],reason=reason,
        rows=rows,budget=state,protocol_complete=False,automatic_resume=False))
    common.write_json(Path(run)/'PIPELINE_STATE.json',dict(status='STOPPED_PARTIAL',contract_digest=c['digest'],reason=reason))

def unit_paths(run,stage,key):
    stem=Path(run)/'units'/stage/hashlib.sha256(key.encode()).hexdigest()
    return stem.with_suffix('.json'),stem.with_suffix('.npz')

def checked_unit(run,c,key):
    pairs={stage:unit_paths(run,stage,key) for stage in ('outcomes','observation_payload')}
    for stage,paths in pairs.items():
        if any(p.exists() for p in paths) and not all(p.is_file() for p in paths):raise UnknownWork('orphan '+stage+'; no replay')
    try:done=common.episode_unit(run,'outcomes',key);payload=common.episode_unit(run,'observation_payload',key)
    except (ValueError,KeyError,OSError) as exc:raise UnknownWork('invalid durable evidence; no replay') from exc
    if done is None:
        if payload is not None:raise UnknownWork('raw observation without closed outcome; no replay')
        return None
    if payload is None:raise UnknownWork('outcome without raw observation; no replay')
    row,a=payload
    if (done[0].get('contract_digest')!=c['digest'] or row.get('contract_digest')!=c['digest'] or row.get('case_key')!=key
        or done[0].get('key')!=key or done[0].get('strict') not in ('MATCH','MISMATCH')
        or done[0].get('payload_receipt_sha256')!=common.sha256_file(pairs['observation_payload'][0])
        or not row.get('actual_saved_before_original_assertion')
        or not {'raw_current__cam_top','raw_current__cam_side','raw_current__joint_state'}<=set(a)):
        raise UnknownWork('outcome/raw observation identity disagreement; no replay')
    return done[0]

def record_failure(run,c,key,exc,stage):
    path=Path(run)/'failures'/(hashlib.sha256(key.encode()).hexdigest()+'.json')
    if path.exists():return
    payload=unit_paths(run,'observation_payload',key)[0]
    common.write_json(path,dict(contract_digest=c['digest'],case_key=key,exception_type=type(exc).__name__,message=str(exc),
        stage=stage,payload_receipt=str(payload) if payload.exists() else None,
        payload_receipt_sha256=common.sha256_file(payload) if payload.exists() else None,automatic_replay=False))

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x
def info(a):
    a=np.asarray(a);return dict(dtype=str(a.dtype),shape=list(a.shape),sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
def difference(expected,actual):
    e=np.asarray(expected);a=np.asarray(actual);out=dict(expected=info(e),actual=info(a),shape_equal=e.shape==a.shape,dtype_equal=e.dtype==a.dtype)
    if e.shape!=a.shape:return dict(out,exact_equal=False,differing_elements=None,first_difference=None)
    values=e.astype(np.float64)-a.astype(np.float64);delta=np.abs(values)
    changed=(e!=a)
    if e.dtype==a.dtype:
        eb=np.ascontiguousarray(e).view(np.uint8).reshape(e.shape+(e.dtype.itemsize,))
        ab=np.ascontiguousarray(a).view(np.uint8).reshape(a.shape+(a.dtype.itemsize,));changed=np.any(eb!=ab,axis=-1)
    where=np.argwhere(changed);out.update(exact_equal=e.dtype==a.dtype and not bool(changed.any()),
        differing_elements=int(changed.sum()),first_difference=where[0].tolist() if len(where) else None,
        max_abs=float(delta.max()) if delta.size else 0.,mean_abs=float(delta.mean()) if delta.size else 0.)
    if e.ndim==3 and e.shape[-1] in (3,4):out.update(differing_pixels=int(np.any(changed,axis=-1).sum()),
        max_abs_per_channel=delta.max(axis=(0,1)).tolist(),mean_abs_per_channel=delta.mean(axis=(0,1)).tolist())
    return out

class Ledger(BaseLedger):
    def __init__(self,run,c):
        super().__init__(run,c);self.state.setdefault('actual',{n:0 for n in CAPS});self.state.setdefault('forbidden_attempts',[]);self.save()
    def begin_unit(self,key):
        self.boundary();s=self.state;amounts=dict(restores=1,observations=1,renders=2)
        for n,v in amounts.items():
            if s['used'][n]+v>self.c['caps'][n]:raise Exhausted(n+' cap')
        for n,v in amounts.items():s['used'][n]+=v
        s['pending']=dict(key=key,kind='restore_observation');self.save()
    def finish_unit(self,key):
        done=checked_unit(self.run,self.c,key)
        if done is None:raise UnknownWork('observation not durably closed; no rerender')
        if self.state['pending']!={'key':key,'kind':'restore_observation'}:raise UnknownWork('outcome has no matching pending reservation')
        self.state['pending']=None;self.state['committed'][key]=1;self.save()
    def reconcile(self):
        p=self.state['pending']
        if p:self.finish_unit(p['key'])
        seen_gap=False
        for case in self.c['cases']:
            key=case['key'];done=checked_unit(self.run,self.c,key);committed=self.state['committed'][key]
            if bool(done)!=(committed==1) or committed not in (0,1):raise UnknownWork('ledger/outcome disagreement; no replay')
            if done and seen_gap:raise UnknownWork('out-of-order outcome; no replay')
            if not done:seen_gap=True
    def actual(self,name):self.state['actual'][name]+=1;self.save()
    def forbid(self,name):
        self.state['forbidden_attempts'].append(name);self.save();raise RuntimeError('C006 forbidden call: '+name)
    def audit(self,rows):
        self.reconcile();n=len(rows);expected={k:0 for k in CAPS}
        expected.update(backends=min(n,2),restores=n,observations=n,renders=2*n)
        if self.state['pending'] is not None or self.state['actual']!=expected or self.state['used']!=expected or self.state['forbidden_attempts']:
            raise RuntimeError('final actual/reserved resources disagree with durable observation units')
        ensure_storage(self.run);self.save()
        if self.state['spent_seconds']>=self.c['seconds_cap']:raise Exhausted('worker time ceiling')

def ensure_storage(run,arrays=None):
    used=sum(p.stat().st_size for p in Path(run).rglob('*') if p.is_file())
    reserve=2*sum(np.asarray(a).nbytes for a in (arrays or {}).values())+2*1024*1024
    if used+reserve>BYTE_CAP or shutil.disk_usage(run).free<reserve+256*1024*1024:raise Exhausted('C006 artifact/disk reserve')

def snapshot(b,save_native=False):
    env=b.env;raw=env.data.__getstate__();assert isinstance(raw,bytes)
    arrays=dict(integration=integration(b).copy(),body_pos=env.model.body_pos.copy(),body_quat=env.model.body_quat.copy())
    meta=dict(native_length=len(raw),native_sha256=hashlib.sha256(raw).hexdigest(),time=float(env.data.time),
        native_bytes_saved=bool(save_native and len(raw)<=NATIVE_SAVE_LIMIT),historical_unsaved_model_wrapper_fields='UNKNOWN')
    if meta['native_bytes_saved']:arrays['native_data_bytes']=np.frombuffer(raw,np.uint8).copy()
    for name in ('current_step','max_steps','target_xy','sign_home_xy','act_names','act_ids','mocap_id','t_qpos_adr','sign_body','key_id','width','height','render_mode','pos_random_range','_closed'):
        meta[name]=plain(getattr(env,name,'UNKNOWN'))
    rng=vars(env).get('_np_random')
    meta['rng']=deepcopy(rng.bit_generator.state) if rng is not None else 'UNINITIALIZED_NO_PROPERTY_ACCESS'
    meta['cached_obs']=arrays_digest(query_data([env._obs,env._obs])) if getattr(env,'_obs',None) is not None else None
    size=0
    for owner,names in [(env.model,('cam_pos','cam_quat','cam_fovy','cam_ipd','cam_bodyid','geom_rgba','geom_matid','mat_rgba','light_pos','light_dir','light_diffuse','light_ambient','light_specular')),
                        (env.data,('cam_xpos','cam_xmat'))]:
        for name in names:
            if not hasattr(owner,name):meta[name]='UNKNOWN';continue
            a=np.asarray(getattr(owner,name))
            if a.dtype.kind not in 'biuf' or size+a.nbytes>256*1024:meta[name]='OMITTED_BOUNDED_STATE';continue
            arrays[name]=a.copy();size+=a.nbytes
    renderer=env.renderer
    meta['renderer']={n:plain(getattr(renderer,n,'UNKNOWN')) for n in ('_width','_height','_depth_rendering','_segmentation_rendering')}
    scene=getattr(renderer,'_scene',None);meta['renderer']['scene_ngeom']=int(scene.ngeom) if scene is not None else 'UNKNOWN'
    return meta,arrays

@contextmanager
def guards(ledger):
    import mujoco,torch
    from spatial.core import source_files
    path=source_files()['env_source'];sys.path.insert(0,str(path));from env_gym_ee import PushT
    patched=[];phase={'value':'INIT'}
    def patch(obj,name,value):patched.append((obj,name,getattr(obj,name)));setattr(obj,name,value)
    for obj,name in [(mujoco,'mj_step'),(mujoco,'mj_step1'),(mujoco,'mj_step2'),(mujoco,'mj_forward'),(PushT,'step'),(PushT,'reset'),
                     (torch,'load'),(torch.nn.Module,'__init__'),(torch.nn.Module,'_call_impl')]:
        patch(obj,name,lambda *a,_n=name,**k:ledger.forbid(_n))
    original_getter=PushT.get_observation;original_render=mujoco.Renderer.render
    def no_init_getter(*a,**k):ledger.forbid('unplanned get_observation during backend initialization')
    patch(PushT,'get_observation',no_init_getter)
    def render(*a,**k):
        if phase['value']!='GETTER':ledger.forbid('render outside planned getter')
        if ledger.state['actual']['renders']>=6:raise Exhausted('actual render cap')
        ledger.actual('renders');return original_render(*a,**k)
    patch(mujoco.Renderer,'render',render)
    try:yield phase,original_getter
    finally:
        for obj,name,value in reversed(patched):setattr(obj,name,value)

def read_packet(c,case):
    row,a=common.episode_unit(OLD,'cuts',case['source_key']);packet=native.from_arrays(a)
    qr,q=common.episode_unit(OLD,'queries',case['source_key']+'|q|72')
    raw=query_data(packet['window'])
    if packet['current_step']!=72 or qr['input_sha256']!=packet['input_sha256'] or any(not np.array_equal(q[n],v) for n,v in raw.items()):raise ValueError('C006 input/cut/query identity')
    return packet

def observe_unit(c,ledger,case,b,phase,original_getter,snapshotter=snapshot,restore=native.restore):
    try:return _observe_unit(c,ledger,case,b,phase,original_getter,snapshotter,restore)
    except BaseException as exc:
        record_failure(ledger.run,c,case['key'],exc,phase.get('failure_stage','entry_preparation'));raise

def _observe_unit(c,ledger,case,b,phase,original_getter,snapshotter,restore):
    phase['failure_stage']='entry_preparation'
    run=ledger.run;key=case['key'];packet=read_packet(c,case);before=snapshotter(b,False);ledger.begin_unit(key);saved=[False];called=[False]
    def getter():
        if called[0]:ledger.forbid('second getter in one restore unit')
        called[0]=True
        if ledger.state['actual']['observations']>=3:raise Exhausted('actual observation cap')
        ledger.actual('observations');phase['failure_stage']='restored_pre_observation_snapshot';pre=snapshotter(b,True);phase['value']='GETTER'
        phase['failure_stage']='genuine_get_observation'
        try:actual=original_getter(b.env)
        finally:phase['value']='RESTORE'
        phase['failure_stage']='post_observation_snapshot';post=snapshotter(b,True);expected=query_data(packet['window'])
        conversion_error=None
        try:canonical=query_data([packet['window'][0],actual])
        except (ValueError,TypeError) as exc:canonical=None;conversion_error=str(exc)
        raw_joint=np.asarray([actual[n] for n in common.STATE_NAMES])
        arrays={**{'expected__'+n:v.copy() for n,v in expected.items()},**{'actual__'+n:v.copy() for n,v in (canonical or {}).items()},
            'raw_current__joint_state':raw_joint.copy(),**{'raw_current__'+n:np.asarray(actual[n]).copy() for n in ('cam_top','cam_side')}}
        arrays.update({'source_expected__'+n:np.asarray(packet[n]).copy() for n in ('integration','body_pos','body_quat')})
        for label,(_,values) in [('before_restore',before),('restored_pre_observation',pre),('post_observation',post)]:arrays.update({label+'__'+n:v for n,v in values.items()})
        metrics={n:difference(expected[n][1],np.asarray(actual[n])) for n in ('cam_top','cam_side')}
        metrics['canonical_joint_state']=difference(expected['joint_state'],canonical['joint_state']) if canonical is not None else dict(error=conversion_error)
        meta=dict(contract_digest=c['digest'],case_key=key,source_key=case['source_key'],expected_input_sha256=packet['input_sha256'],
            actual_input_sha256=arrays_digest(canonical) if canonical is not None else None,canonical_conversion_error=conversion_error,
            raw_actual_fields={n:info(np.asarray(actual[n])) for n in (*common.STATE_NAMES,'cam_top','cam_side')},
            canonical_fields={n:dict(expected=info(expected[n]),actual=info(canonical[n]) if canonical is not None else 'UNAVAILABLE') for n in expected},differences=metrics,
            historical_raw_joint_before_float32='UNKNOWN; source stores canonical float32, not original Python float precision',
            source_expected_native_sha256=packet['native_data_sha256'],source_expected_native_length=len(packet['native_data_bytes']),
            source_expected_wrapper=plain({n:packet[n] for n in ('current_step','absolute_horizon','target_xy','rng')}),
            known_state_comparisons={label:{n:difference(packet[n],values[n]) for n in ('integration','body_pos','body_quat')}
                for label,(_,values) in [('restored_pre_observation',pre),('post_observation',post)]},
            before_restore=before[0],restored_pre_observation=pre[0],post_observation=post[0],
            integration_unchanged_during_observation=np.array_equal(pre[1]['integration'],post[1]['integration']),
            time_unchanged_during_observation=pre[0]['time']==post[0]['time'],actual_saved_before_original_assertion=True)
        phase['failure_stage']='persist_actual_before_original_assertion'
        ensure_storage(run,arrays);common.episode_unit(run,'observation_payload',key,row=plain(meta),arrays=arrays);saved[0]=True
        phase['failure_stage']='original_native_restore_after_saved_observation'
        return actual
    b.env.get_observation=getter;phase['value']='RESTORE'
    error=None
    phase['failure_stage']='original_native_restore'
    try:restore(b,packet,lambda:ledger.actual('restores'));reading='MATCH'
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc),stage='original_native_restore')
        if str(exc)==MISMATCH and saved[0]:reading='MISMATCH'
        else:raise
    finally:del b.env.get_observation;phase['value']='INIT'
    phase['failure_stage']='post_restore_evidence_checks'
    if not saved[0]:raise RuntimeError('original restore did not produce one saved observation')
    payload=common.episode_unit(run,'observation_payload',key)[0]
    if not payload['integration_unchanged_during_observation'] or not payload['time_unchanged_during_observation']:raise RuntimeError('observation mutated integration/time')
    row=dict(contract_digest=c['digest'],key=key,strict=reading,error=error,payload_saved_before_assertion=True,
        payload_receipt_sha256=common.sha256_file(unit_paths(run,'observation_payload',key)[0]))
    common.episode_unit(run,'outcomes',key,row=row,arrays={});ledger.finish_unit(key);return row

def run_sequence(c,ledger,factory=make_backend,releaser=release,guard_factory=guards,unit=observe_unit):
    outcomes=[];b=None;ledger.reconcile();check_backend_prefix(ledger.state)
    with guard_factory(ledger) as (phase,getter):
        try:
            for index,case in enumerate(c['cases']):
                if index==2 and outcomes[1]['strict']!='MATCH':break
                done=checked_unit(ledger.run,c,case['key'])
                if done:outcomes.append(done);continue
                try:ledger.boundary()
                except Paused:
                    if index==2:raise StoppedPartial('STOP after P released B; reused B cannot be recreated')
                    raise
                common.write_json(ledger.run/'heartbeat.json',dict(stage='backend_initialization' if index!=2 else 'reuse_backend_B',
                    case_key=case['key'],contract_digest=c['digest'],status='RUNNING',updated_utc=common.now_utc()))
                if index!=2:
                    if b is not None:releaser(b);b=None
                    ledger.reserve(backends=1);b,gpu=factory();ledger.actual('backends')
                    common.write_json(ledger.run/f'GPU_{case["backend"]}.json',gpu)
                    if b.env._obs is not None or b.env.current_step!=0 or b.bundle is not None:raise RuntimeError('backend hidden observation/reset/model activity')
                elif b is None:raise StoppedPartial('released B cannot be recreated as reused B within this contract')
                common.write_json(ledger.run/'heartbeat.json',dict(stage='restore observation',case_key=case['key'],contract_digest=c['digest'],status='RUNNING',updated_utc=common.now_utc()))
                outcomes.append(unit(c,ledger,case,b,phase,getter))
        except Paused:
            check_backend_prefix(ledger.state)
            raise
        finally:
            if b is not None:releaser(b)
    return outcomes

def classify(rows):
    values={r['key']:r['strict'] for r in rows}
    if values.get('P_fresh_B')!='MATCH':return 'POSITIVE_REFERENCE_MISMATCH_THIRD_SKIPPED'
    f=values.get('F_fresh_A');reused=values.get('F_reused_B')
    if f==reused=='MATCH':return 'NON_REPRODUCED_UNKNOWN'
    if f==reused=='MISMATCH':return 'F_ENTRY_SPECIFIC_IN_THIS_ORDER'
    if f=='MATCH' and reused=='MISMATCH':return 'REUSE_HISTORY_DEPENDENCE_IN_THIS_ORDER'
    return 'CONDITION_DEPENDENT_UNRESOLVED'

def method_source(path,cls,names):
    text=path.read_text(encoding='utf-8-sig');tree=ast.parse(text);lines=text.splitlines()
    nodes=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls).body if cls else tree.body
    out=[]
    for node in nodes:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            out.append(dict(symbol=(cls+'.' if cls else '')+node.name,first_line=node.lineno,last_line=node.end_lineno,
                calls=[ast.unparse(n.func) for n in ast.walk(node) if isinstance(n,ast.Call)],text='\n'.join(lines[node.lineno-1:node.end_lineno])))
    if {m['symbol'].split('.')[-1] for m in out}!=set(names):raise ValueError('required factory methods missing from '+str(path))
    return out

def factory_preflight():
    """Static direct call graph and local prerequisites; no backend or renderer construction."""
    from spatial.core import source_files,SOURCE
    paths=source_files();env=paths['env_source']/'env_gym_ee.py'
    specs=[(ROOT/'src/spatial/backend.py','RealBackend',['__init__','close']),
        (ROOT/'src/spatial/runtime.py',None,['check_runtime','prepare_local_backbone']),
        (ROOT/'research/synchronized_visual_capture/worker.py',None,['make_backend','release']),
        (ROOT/'research/shared_cut/gpu.py',None,['require_discrete']),
        (ROOT/'research/perception_lifecycle/probe.py',None,['bound_release']),
        (env,'PushT',['__init__','get_observation','reset','close']),
        (ENV_SITE/'mujoco/renderer.py','Renderer',['__init__']),
        (ENV_SITE/'mujoco/glfw/__init__.py','GLContext',['__init__','make_current']),
        (ENV_SITE/'gymnasium/core.py','Env',[]),
        (ENV_SITE/'lerobot/datasets/lerobot_dataset.py','LeRobotDatasetMetadata',['__init__','load_metadata'])]
    rows=[]
    for path,cls,names in specs:
        methods=method_source(path,cls,names)
        for m in methods:
            # reset is included only as non-called dependency context; it is forbidden at runtime.
            if m['symbol'].endswith('.reset'):continue
            forbidden={'mj_step','mj_step1','mj_step2','mj_forward','get_observation','render','reset','step','from_pretrained'}
            calls={s.split('.')[-1] for s in m['calls']}
            if m['symbol']=='PushT.get_observation':forbidden-={'render'}
            if calls&forbidden:raise ValueError('factory hidden prohibited call in '+m['symbol']+':'+repr(calls&forbidden))
        rows.append(dict(path=str(path),sha256=common.sha256_file(path),methods=methods))
    backbone=SOURCE/'cache/torch/hub/checkpoints/resnet18-f37072fd.pth'
    local=ROOT/'.runtime/cache/torch/hub/checkpoints/resnet18-f37072fd.pth'
    if not local.exists() or common.sha256_file(local)!=common.sha256_file(backbone):raise ValueError('existing local offline backbone cache prerequisite absent; no copy during C006')
    if not (paths['dataset']/'meta/info.json').exists():raise ValueError('local read-only dataset metadata absent; no pull allowed')
    return dict(status='PASS_STATIC_FACTORY_NO_INIT_OBSERVATION_OR_INTEGRATION',files=rows,
        local_backbone_cache_already_present=True,local_metadata_present=True,
        scope='Torch/library imports and metadata/cache byte checks are not neural model construction/loading. Runtime guards additionally forbid reset/step/mj_forward/model init/load/forward and out-of-getter renders.')

def prepare():
    if FROZEN.exists():raise ValueError('retain C006 frozen identity')
    pre=factory_preflight();old=common.read_json(ROOT/'plans/20261016_multiroot_correction/CONTRACT_FROZEN_V3.json')
    inputs={};native_resources=dict(old['native_resources'])
    for case in CASES[:2]:
        for stage,key in [('cuts',case['source_key']),('queries',case['source_key']+'|q|72')]:
            stem=OLD/'units'/stage/hashlib.sha256(key.encode()).hexdigest()
            for suffix in ('.json','.npz'):
                p=stem.with_suffix(suffix);inputs[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for n in ['plans/20260922_long_term_generalization/coordination/C006_RESTORE_OBSERVATION_v1.md',
        'reports/l1_coordination_20261016/C006_ENV_CONTEXT.md','reports/multiroot_correction_20261016/FAILED_ENTRY_INPUT_PINS.json',
        'webhelp/chatgpt_review/c005_failed_entry_diagnostic_20261016_v1/response.md']:
        inputs[n]=common.sha256_file(ROOT/n)
    sources={r['path']:r['sha256'] for r in pre['files']}
    for n in ['research/restore_observation.py','research/skill_recovery/common.py','research/privileged_native_cut/native.py',
        'research/control_induced_transfer/native_entry.py','research/rotation_reference/runner.py','research/teacher_state_effect/branch.py',
        'research/synchronized_visual_capture/ledger.py','research/synchronized_visual_capture/control.py','scripts/run.ps1','scripts/fte_detach.ps1','scripts/fte_detached_worker.ps1',
        'operations/restore_observation/entry.ps1','tests/test_restore_observation.py',
        'research/skill_recovery/cycle_control.py','src/spatial/core.py','research/p1_closeout/monitor.py',
        'research/p1_closeout/runtime.py','research/shared_cut/gpu.py','research/perception_lifecycle/probe.py']:
        sources[n]=common.sha256_file(ROOT/n)
    # Decoding the original packet window and serial resource ownership are part of this path.
    for n in ['research/student636_points_run.py','research/teacher_state_effect/branch.py',
        'src/spatial/runtime.py','src/spatial/backend.py']:
        sources[n]=common.sha256_file(ROOT/n)
    for a,b in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')]:
        n=a+LABEL+b+'.bat';sources[n]=common.sha256_file(ROOT/n)
    c=dict(schema='C006-zero-action-restore-observation-v1',run=RUN.relative_to(ROOT).as_posix(),
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; verified human resume; C006_RESTORE_OBSERVATION_v1.md',
        execution_enabled=True,cases=CASES,caps=CAPS,case_controls={x['key']:0 for x in CASES},seconds_cap=300,artifact_byte_cap=BYTE_CAP,
        optional_native_snapshot_limit=NATIVE_SAVE_LIMIT,inputs=inputs,sources=sources,native_resources=native_resources,
        factory_preflight=pre,scope='No motion/reset/search/neural models/new roots. Strict mismatch is diagnostic data; P must match before reused F. No C005 restart or production repair.')
    c['digest']=digest(c);validate(c);common.write_json(FROZEN,c)
    for n,h in sources.items():
        p=Path(n) if Path(n).is_absolute() else ROOT/n
        if p.is_relative_to(ROOT):
            dest=PLAN/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    common.write_json(PLAN/'FACTORY_PREFLIGHT.json',pre);return c

def validate(c):
    if c['digest']!=digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('C006 contract drift')
    if c['caps']!=CAPS or c['cases']!=CASES or c['seconds_cap']!=300 or c['artifact_byte_cap']!=BYTE_CAP:raise ValueError('C006 frozen scope changed')
    for n,h in {**c['inputs'],**c['sources'],**c['native_resources']}.items():
        if common.sha256_file(ROOT/n)!=h:raise ValueError('C006 bound input/source changed: '+n)
    return c

def execute(c):
    validate(c)
    if (RUN/'RESULT.json').exists():raise ValueError('closed C006 retained')
    with common.worker_session(RUN,stage='zero-action restore observation',device='cuda:0'):
        ledger=Ledger(RUN,c)
        try:
            ledger.reconcile();ledger.boundary();common.write_json(RUN/'PIPELINE_STATE.json',dict(status='RUNNING',contract_digest=c['digest']))
            rows=run_sequence(c,ledger);validate(c);ledger.audit(rows);ledger.close()
            common.write_json(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=c['digest'],reading=classify(rows),rows=rows,
                budget=ledger.state,strict_original_checks_unchanged=True,C005_restarted=False))
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status='COMPLETE',contract_digest=c['digest']))
        except StoppedPartial as exc:
            ledger.close();terminal_partial(RUN,c,ledger.state,str(exc))
        except (Paused,Exhausted) as exc:
            status='PAUSED' if isinstance(exc,Paused) else 'BUDGET_EXHAUSTED'
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status=status,contract_digest=c['digest'],reason=str(exc)))
            common.write_json(RUN/('PAUSE_REQUEST.json' if status=='PAUSED' else 'BUDGET_EXHAUSTED.json'),dict(reason=str(exc)))
        except BaseException as exc:
            hb=read(RUN/'heartbeat.json');record_failure(RUN,c,hb.get('case_key','worker'),exc,hb.get('stage','worker_finalization'))
            common.write_json(RUN/'PIPELINE_STATE.json',dict(status='FAILED_TECHNICAL',contract_digest=c['digest'],reason=str(exc)));raise
        finally:
            if ledger.state['session_open']:ledger.close()

def read(p):return common.read_json(p) if p.exists() else {}
def snapshot_text():
    s=read(RUN/'PIPELINE_STATE.json');b=read(RUN/'budget_ledger.json');h=read(RUN/'heartbeat.json')
    lines=[LABEL+' — observation only',str(RUN),f"Status: {s.get('status','NOT_LAUNCHED')} | live owner: {common.owner_alive(RUN)}",
        f"Unit: {h.get('case_key','--')} | active seconds: {b.get('spent_seconds',0):.2f}/300 | pending: {b.get('pending')}"]
    lines += [f"{n}: reserved {b.get('used',{}).get(n,0)}/{v}; actual {b.get('actual',{}).get(n,0)}" for n,v in CAPS.items()]
    lines += ['Reason: '+str(s.get('reason','--')),'No motion/neural load. Q closes monitor only.'];return '\n'.join(lines)

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','launch','resume','pause','worker','status','monitor']);p.add_argument('--once',action='store_true');a=p.parse_args(argv)
    if a.action=='prepare':print(json.dumps(dict(status='C006_FROZEN',digest=prepare()['digest'])));return
    if a.action in ('status','monitor'):
        if a.action=='status':print(snapshot_text())
        else:
            from research.p1_closeout import monitor
            monitor.snapshot=lambda _:snapshot_text();monitor.main(['--run',str(RUN)]+(['--once'] if a.once else []))
        return
    c=validate(common.read_json(FROZEN))
    if a.action=='check':print(json.dumps(dict(status='PASS_C006_FROZEN_STATIC',digest=c['digest'])));return
    if a.action=='worker':execute(c);return
    if a.action=='pause':
        if not(RUN/'MANIFEST.json').exists() or (RUN/'RESULT.json').exists():raise ValueError('no unfinished C006')
        print(json.dumps(cycle_control.request_pause(RUN,note='manual C006 pause')));return
    if (ROOT/'STOP').exists():raise ValueError('global STOP retained')
    with common.worker_session(RUN/'control',stage='C006 dispatch'):
        s=read(RUN/'PIPELINE_STATE.json')
        if common.owner_alive(RUN) or same_process(read(RUN/'DISPATCH.json')) or same_process(s.get('pending_launcher')):raise ValueError('existing C006 owner retained')
        if (RUN/'RESULT.json').exists() or s.get('status') in ('FAILED_TECHNICAL','BUDGET_EXHAUSTED'):raise ValueError('closed C006 retained')
        manifest=dict(task='C006-restore-observation',contract_digest=c['digest'])
        if a.action=='launch':
            if (RUN/'MANIFEST.json').exists() or (RUN/'STOP').exists():raise ValueError('exact C006 resume required')
            common.write_json(RUN/'MANIFEST.json',manifest)
        else:
            if read(RUN/'MANIFEST.json')!=manifest or s.get('status')!='PAUSED':raise ValueError('exact paused C006 required')
            b=read(RUN/'budget_ledger.json')
            try:check_backend_prefix(b)
            except StoppedPartial as exc:
                terminal_partial(RUN,c,b,str(exc));raise ValueError(str(exc))
            if b.get('used',{}).get('backends',0)>=2 and common.episode_unit(RUN,'outcomes','P_fresh_B') and not common.episode_unit(RUN,'outcomes','F_reused_B'):
                raise ValueError('released B cannot be recreated within cap; retain pause and report partial STOPPED')
            cycle_control.resume(RUN,note='explicit C006 resume within unchanged caps')
        import psutil
        common.write_json(RUN/'PIPELINE_STATE.json',dict(status='READY',contract_digest=c['digest'],pending_launcher=dict(pid=os.getpid(),created=psutil.Process().create_time())))
        log=RUN/'logs'/f'c006-{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True);request=RUN/f'DISPATCH_REQUEST_{time.time_ns()}.json'
        common.write_json(request,dict(module='research.restore_observation',args=['worker'],log=str(log)))
        proc=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,check=True)
        pid=int(proc.stdout.strip().splitlines()[-1]);token=dict(pid=pid,created=psutil.Process(pid).create_time(),log=str(log));common.write_json(RUN/'DISPATCH.json',token)
        print(json.dumps(dict(status='DISPATCHED',digest=c['digest'],run=str(RUN),**token)))

if __name__=='__main__':main()
