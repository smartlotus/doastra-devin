"""Bounded point-correction campaign. Preparation is CPU/read-only.

New CUDA features, training and native evaluation require a separately
authorized frozen contract. Reuses the existing H6 rollout and lifecycle.
"""
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge, rollout
from research import student_state636 as qualified, student636_teacher as previous
from research import student636_points as learning
from research.baseline_stability import training as base
from research.rotation_reference.runner import arrays_digest, query_data
from research.teacher_state_effect import branch

ROOT=common.ROOT
PLAN=ROOT/'plans/20261015_student636_targeted_correction'
RUN=ROOT/'runs/student636_targeted_correction_20261015'
CAPS=dict(seconds=1800,controls=24000,resets=24,attempts_per_unit=2,
          feature_windows=2,student_windows=576,optimizer_attempts=450,optimizer_attempts_per_candidate=225)
Pause=qualified.PauseRequested
Exhausted=qualified.BudgetExceeded


def raw_point(sample):
    path=qualified.scoped(ROOT/sample['source_query'])
    if common.sha256_file(path)!=sample['source_query_sha256']:raise ValueError('point query changed')
    with np.load(path,allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    input_arrays={k:raw[k] for k in ('cam_top','cam_side','joint_state')}
    if (arrays_digest(input_arrays)!=sample['input_sha256']
        or arrays_digest({'integration':raw['pre_integration']})!=sample['native_sha256']
        or not np.array_equal(raw['teacher_raw_chunk'][1:7],sample['label_xy_m'])
        or sample['valid_lanes']!=6):raise ValueError('point input/native/executed labels differ')
    return raw


def material():
    """Pin existing data and checkpoints, without constructing any model."""
    cfg=common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    point=common.read_json(PLAN/'POINT_LABEL_MANIFEST.json')
    reuse=common.read_json(PLAN/'CONTROL_REUSE_AUDIT.json')
    cache=common.read_json(PLAN/'CONTROL_REUSE_CACHE_BINDINGS.json')
    if (point['status']!='PASS_SAVED_POINT_LABEL_INPUTS_ONLY' or point['contexts']!=2
        or len(point['samples'])!=2 or len(reuse['rows'])!=2 or cfg['feature_dim']!=266
        or cfg['seeds']!=[6101,6102]
        or reuse['status']!='PASS_HISTORICAL_CONTROL_REUSE_BINDINGS'
        or cache['status']!='PASS_CONTROL_REUSE_CACHE_IDENTITIES'):
        raise ValueError('qualified point/control preparation required')
    if common.sha256_file(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')!=cache['historical_contract_sha256']:
        raise ValueError('original training contract changed')
    files={}
    def pin(path,expected=None):
        path=qualified.scoped(path);actual=common.sha256_file(path)
        if expected is not None and actual!=expected:raise ValueError('input changed: '+str(path))
        files[path.relative_to(ROOT).as_posix()]=actual
    for name,h in {**cache['bindings'],**reuse['dependencies']}.items():pin(ROOT/name,h)
    for name in ('POINT_LABEL_MANIFEST.json','CONTROL_REUSE_AUDIT.json','CONTROL_REUSE_CACHE_BINDINGS.json'):
        pin(PLAN/name)
    pin(PLAN/'L1_TARGETED_STUDENT636_CORRECTION_PROPOSAL.md')
    pin(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
    pin(ROOT/'reports/student636_teacher_20261015/SAVED_ARRAY_AUDIT.json',point['saved_audit_sha256'])
    pin(ROOT/'runs/student636_teacher_20261015/RESULT.json')
    if common.read_json(ROOT/'runs/student636_teacher_20261015/RESULT.json')['status']!='COMPLETE':
        raise ValueError('completed teacher evidence required')
    endpoints={}
    original_inputs={str(Path(n).resolve()):h for n,h in cfg['inputs'].items()}
    for row in reuse['rows']:
        seed=row['seed'];source=Path(cfg['initial'][str(seed)]['run'])
        for folder,expected in ((source,row['source_checkpoint_sha256']),
                               (ROOT/f'runs/recovery_learning_20261012/training/control_{seed}',row['control_checkpoint_sha256'])):
            pointer=common.read_json(folder/'CHECKPOINT.json')['current']
            if pointer['sha256']!=expected:raise ValueError('source/control pointer changed')
            is_source=folder==source
            pin(folder/'CHECKPOINT.json',row['initial_pointer_sha256'] if is_source else row['control_pointer_sha256'])
            pin(folder/pointer['file'],expected)
            pin(folder/'RESULT.json',original_inputs[str((folder/'RESULT.json').resolve())] if is_source else row['control_result_sha256'])
        endpoints[f'control_{seed}']=dict(run=f'runs/recovery_learning_20261012/training/control_{seed}',sha256=row['control_checkpoint_sha256'])
    proof,_,_=previous.qualified_inputs()
    states=[]
    for sample,case in zip(point['samples'],proof['cases']):
        if sample['id']!=case['model']+'|student636':raise ValueError('fixed point ordering changed')
        raw_point(sample);pin(ROOT/sample['source_query'],sample['source_query_sha256'])
        pin(ROOT/sample['source_receipt'],sample['source_receipt_sha256'])
        states.append(dict(id='student636_'+case['model'].split('_')[1],seed=20300005,cut_step=636,
            continuation_steps=364,model=case['model'],source_run=str(ROOT/'runs/recovery_learning_20261012/evaluation'),
            source_stage='evaluation',source_key=case['key'],point_id=sample['id']))
    retained=deepcopy(cfg['states'][2]);retained.update(id='retention870',point_id=None)
    states.append(retained)
    for state in states:
        stem=Path(state['source_run'])/'units'/state['source_stage']/hashlib.sha256(state['source_key'].encode()).hexdigest()
        for suffix in ('.json','.npz'):pin(stem.with_suffix(suffix))
        _,a=common.episode_unit(state['source_run'],state['source_stage'],state['source_key'])
        if (a['action_xy'].shape!=(1000,2)
            or not np.issubdtype(a['action_xy'].dtype,np.floating)
            or not np.isfinite(a['action_xy']).all()):
            raise ValueError('archived1000 finite floating-point action source required')
    state=states[2]
    stem=Path(state['bank_run'])/'units/bank'/hashlib.sha256(state['bank_key'].encode()).hexdigest()
    for suffix in ('.json','.npz'):pin(stem.with_suffix(suffix))
    return cfg,point,states,endpoints,files


def prepare(path,run=RUN):
    path=qualified.scoped(path)
    if path.exists():raise ValueError('existing draft retained')
    _,_,states,endpoints,files=material();_,resources=previous.teacher_resources()
    prior=common.read_json(previous.PLAN/'CONTRACT_FROZEN.json')
    names=set(prior['sources'])|{'research/student636_points.py','research/student636_points_run.py',
        'operations/student636_points/entry.ps1'}
    names.update(a+'学生636定点学习'+b+'.bat' for a,b in
        (('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')))
    c=dict(schema='student636-point-correction-v1',status='DRAFT_NOT_AUTHORIZED',launch_authorized=False,
        authorization_source=None,run=qualified.scoped(run).relative_to(ROOT).as_posix(),caps=CAPS,
        seeds=[6101,6102],models=list(learning.MODELS),states=states,reused_controls=endpoints,
        semantic_updates_per_candidate=200,total_new_semantic_updates=400,feature_dim=266,
        mixture=dict(dense=184,old_late=96,angular=48,old_coupled=48,points=8),
        point_slots=[184,192],point_rng_offset=500000,new_teacher_action_queries=0,new_reset_ids=0,
        automatic_downstream=False,input_files=files,
        sources={n:common.sha256_file(qualified.scoped(ROOT/n)) for n in sorted(names)},
        native_resources=qualified.native_resources(),teacher_resources=resources,
        native_qualification='reuse accepted native-copy qualification; at every cut verify exact full integration/model/input, no duplicate copy controls',
        time_rule='cumulative execution and owned cleanup; checked before forward/update and at H6/control safe boundaries; in-flight work may cross the boundary',
        replay_rule='unfinished native unit may be reconstructed once, charged; cached student outputs require exact identity; unknown in-flight forward stops; valid optimizer checkpoint replay charged within225 attempts/head',
        scope='two supervised correlated B states and one known retained cut; no independent confirmation or method novelty')
    c['digest']=qualified.digest(c);common.write_json(path,c);return c


def contract(path,authorized=False):
    c=common.read_json(qualified.scoped(path))
    if c.get('digest')!=qualified.digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('contract digest mismatch')
    if (c.get('schema')!='student636-point-correction-v1' or c.get('caps')!=CAPS
        or c.get('models')!=list(learning.MODELS) or c.get('total_new_semantic_updates')!=400
        or c.get('point_slots')!=[184,192] or c.get('point_rng_offset')!=500000
        or c.get('semantic_updates_per_candidate')!=200 or c.get('feature_dim')!=266
        or c.get('seeds')!=[6101,6102]
        or c.get('mixture')!=dict(dense=184,old_late=96,angular=48,old_coupled=48,points=8)
        or c.get('new_teacher_action_queries')!=0
        or c.get('new_reset_ids')!=0 or c.get('automatic_downstream') is not False):
        raise ValueError('fixed point-correction scope changed')
    if authorized and (c.get('status')!='FROZEN_AUTHORIZED' or c.get('launch_authorized') is not True or not c.get('authorization_source')):
        raise ValueError('new explicit point-learning launch authorization required')
    for name,h in {**c['sources'],**c['input_files']}.items():
        if common.sha256_file(qualified.scoped(ROOT/name))!=h:raise ValueError('source/input changed: '+name)
    if qualified.native_resources()!=c['native_resources'] or previous.teacher_resources()[1]!=c['teacher_resources']:
        raise ValueError('read-only native/encoder resources changed')
    _,_,states,endpoints,files=material()
    if states!=c['states'] or endpoints!=c['reused_controls'] or files!=c['input_files']:
        raise ValueError('prepared data/control identity changed')
    return c


class Ledger:
    Pause=Pause;Exhausted=Exhausted
    def __init__(self,run,identity,clock=time.monotonic):
        self.run=qualified.scoped(run);self.clock=clock;self.last=clock();self.path=self.run/'budget_ledger.json'
        self.state=common.read_json(self.path) if self.path.exists() else dict(contract_digest=identity,caps=CAPS,
            cap_seconds=1800,spent_seconds=0.,controls=0,resets=0,feature_windows=0,student_windows=0,
            optimizer_attempts={f'candidate_{s}':0 for s in (6101,6102)},unit_attempts={},pending_forward=None)
        if self.state['contract_digest']!=identity or self.state['caps']!=CAPS:raise ValueError('ledger identity changed')
    def account(self):
        now=self.clock();self.state['spent_seconds']+=max(0.,now-self.last);self.last=now
        common.write_json(self.path,self.state)
    def tick(self):
        self.account()
        if self.state['spent_seconds']>=1800:raise Exhausted('cumulative execution time exhausted')
        if (self.run/'STOP').exists() or (ROOT/'STOP').exists():raise Pause('manual STOP')
    def reserve_update(self,model):
        self.tick();n=self.state['optimizer_attempts']
        if n[model]>=225 or sum(n.values())>=450:raise Exhausted('charged optimizer attempt cap')
        n[model]+=1;self.account()
    def begin_unit(self,key):
        self.tick();n=self.state['unit_attempts']
        if n.get(key,0)>=2 or self.state['resets']>=24:raise Exhausted('native reconstruction/reset cap')
        n[key]=n.get(key,0)+1;self.state['resets']+=1;self.account()
    def reserve_control(self):
        self.account()
        if self.state['controls']>=24000 or self.state['spent_seconds']>=1800:raise Exhausted('control/time cap')
        self.state['controls']+=1;self.account()
    def reserve_forward(self,stage,key,identity):
        self.tick()
        if stage not in ('features','student_queries'):raise ValueError('unknown forward stage')
        if self.state['pending_forward'] is not None:raise ValueError('unknown uncommitted forward; do not repeat')
        field,cap=('feature_windows',2) if stage=='features' else ('student_windows',576)
        if self.state[field]>=cap:raise Exhausted(field+' cap')
        self.state[field]+=1
        self.state['pending_forward']=dict(stage=stage,key=key,attempt=self.state[field],identity=identity)
        self.account();return self.state[field]
    def finish_forward(self):
        p=self.state['pending_forward']
        if p is None:raise ValueError('no pending forward')
        if p['stage'] not in ('features','student_queries'):raise ValueError('unknown pending stage')
        unit=common.episode_unit(self.run,p['stage'],p['key'])
        if unit is None or any(unit[0].get(k)!=v for k,v in p['identity'].items()) or unit[0]['attempt']!=p['attempt']:
            raise ValueError('unknown/inconsistent forward outcome; no resampling')
        self.state['pending_forward']=None;self.account()


def window(raw):
    return [dict(cam_top=raw['cam_top'][i].copy(),cam_side=raw['cam_side'][i].copy(),
        **{n:float(raw['joint_state'][i,j]) for j,n in enumerate(common.STATE_NAMES)}) for i in (0,1)]


def release_encoder(server):
    if server is not None and server._server.backend is not None:
        from research.perception_lifecycle.probe import bound_release
        bound_release(server._server.backend);server._server.backend=None;server.backend=None


def make_encoder(run):
    from research.shared_cut.gpu import require_discrete
    server=bridge.TeacherConditioningServer(bridge.load_protocol(),device='cuda:0')
    try:
        server.load()
        if any(p.device.type!='cuda' or p.device.index!=0 or p.requires_grad for p in server.policy.parameters()):
            raise ValueError('frozen CUDA:0 encoder required')
        record_gpu(run,'encoder',require_discrete(server.backend));return server
    except BaseException:
        release_encoder(server);raise


def record_gpu(run,role,receipt):
    path=Path(run)/'GPU_IDENTITIES.json';rows=common.read_json(path) if path.exists() else []
    rows.append(dict(role=role,observed_utc=common.now_utc(),**receipt));common.write_json(path,rows)


def feature_cache(c,point,run,ledger,get_encoder=make_encoder):
    rows=[];data=[];server=None
    stats=bridge.ActionStats(common.read_json(ROOT/'runs/fte_bridge_20261007/ACTION_STATS.json'))
    try:
        for sample in point['samples']:
            ledger.tick();raw=raw_point(sample);key=sample['id']
            identity=dict(contract_digest=c['digest'],source_query_sha256=sample['source_query_sha256'])
            unit=common.episode_unit(run,'features',key)
            if unit is None:
                if server is None:server=get_encoder(run)
                attempt=ledger.reserve_forward('features',key,identity)
                z=np.asarray(server.conditioning(window(raw)),dtype=np.float32)
                if z.shape!=(266,) or not np.isfinite(z).all():raise ValueError('point conditioning266 required')
                a=dict(z=z,label=stats.normalize(raw['proposed_h6']).astype(np.float32),mask=np.ones((6,2),np.float32))
                row=dict(identity,attempt=attempt,point_id=key)
                common.episode_unit(run,'features',key,row=row,arrays=a);ledger.finish_forward();unit=(row,a)
            row,a=unit
            if (any(row.get(k)!=v for k,v in identity.items()) or a['z'].shape!=(266,)
                or a['z'].dtype!=np.float32 or not np.isfinite(a['z']).all()
                or not np.array_equal(a['label'],np.asarray(sample['label_normalized'],np.float32))
                or not np.array_equal(a['mask'],np.ones((6,2),np.float32))):raise ValueError('saved point feature changed')
            rows.append(row);data.append(a);ledger.tick()
        return {name:np.stack([a[key] for a in data]) for name,key in (('z','z'),('labels','label'),('masks','mask'))}
    finally:release_encoder(server)


def cached_prediction(c,run,model,state,endpoint,step,raw,native,ledger,predict):
    key=f"{model}|{state}|{step}"
    inputs={k:raw[k] for k in ('cam_top','cam_side','joint_state')}
    if (any(inputs[k].shape!=(2,224,224,3) or inputs[k].dtype!=np.uint8 for k in ('cam_top','cam_side'))
        or inputs['joint_state'].shape!=(2,5) or inputs['joint_state'].dtype!=np.float32):
        raise ValueError('registered two-frame raw input shape/dtype required')
    identity=dict(contract_digest=c['digest'],model=model,state_id=state,endpoint_sha256=endpoint,
        step=step,input_sha256=arrays_digest(inputs),native_sha256=arrays_digest({'integration':native}))
    saved=common.episode_unit(run,'student_queries',key)
    if saved is None:
        attempt=ledger.reserve_forward('student_queries',key,identity)
        value=np.asarray(predict())
        if value.shape!=(6,2) or value.dtype!=np.float32 or not np.isfinite(value).all():
            raise ValueError('finite physical float32 H6 required')
        common.episode_unit(run,'student_queries',key,row=dict(identity,attempt=attempt),
            arrays=dict(inputs,prediction=value.copy(),pre_integration=native.copy()))
        ledger.finish_forward();saved=common.episode_unit(run,'student_queries',key)
    row,a=saved
    if (any(row.get(k)!=v for k,v in identity.items())
        or any(not np.array_equal(a[k],v) for k,v in inputs.items())
        or not np.array_equal(a['pre_integration'],native)
        or a['prediction'].shape!=(6,2) or a['prediction'].dtype!=np.float32
        or not np.isfinite(a['prediction']).all()):raise ValueError('cached student prediction input/state changed')
    ledger.tick();return key,a['prediction'].copy()


def admit_native(c,run,state,backend,raw,expected=None,bank_physical=None):
    """Compare a live cut with fixed B evidence or the matched retention cut."""
    from research.fte_followup.recovery_validation import physical_initial_state
    actual=branch.integration(backend);physical,_=physical_initial_state(backend)
    if expected is not None:
        row,a=expected
        if (not np.array_equal(actual,a['native636'])
            or not np.array_equal(backend.env.model.body_pos,a['model_body_pos'])
            or not np.array_equal(backend.env.model.body_quat,a['model_body_quat'])
            or backend.env.np_random.bit_generator.state!=row['native_rng_state']):
            raise ValueError('live student636 native/model/RNG differs from accepted qualification')
        for name in ('cam_top','cam_side'):
            if not np.array_equal(raw[name],a[name]):raise ValueError('live student636 pixels differ')
        if not np.array_equal(raw['joint_state'],a['joint_window'].astype(np.float32)):
            raise ValueError('live student636 joints differ')
    if bank_physical is not None and physical!=bank_physical:raise ValueError('retained cut physical identity changed')
    identity=dict(contract_digest=c['digest'],state_id=state['id'],cut_step=state['cut_step'],
        native_sha256=arrays_digest({'integration':actual}),physical_sha256=physical,input_sha256=arrays_digest(raw))
    arrays=dict(raw,integration=actual.copy(),body_pos=backend.env.model.body_pos.copy(),body_quat=backend.env.model.body_quat.copy())
    saved=common.episode_unit(run,'entry_reference',state['id'])
    if saved is None:common.episode_unit(run,'entry_reference',state['id'],row=identity,arrays=arrays)
    else:
        if saved[0]!=identity or any(not np.array_equal(saved[1][k],v) for k,v in arrays.items()):
            raise ValueError('cross-model full native/input pairing differs')
    return identity


class Student:
    def __init__(self,cfg,folder,expected,run):
        import torch
        self.encoder=None;self.torch=torch
        saved,pointer=base.load_checkpoint(folder)
        if pointer['sha256']!=expected or learning.optimizer_steps(saved['optimizer'])!=3800:
            raise ValueError('fixed3800 student endpoint required')
        self.stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
        self.head=bridge.build_head(266,{'head':cfg['head']}).to('cuda:0')
        self.head.load_state_dict(saved['head']);self.head.eval()
        for p in self.head.parameters():p.requires_grad_(False)
        self.encoder=make_encoder(run)
    def predict(self,w):
        z=self.encoder.conditioning(w)
        with self.torch.inference_mode():
            value=self.head(self.torch.as_tensor(z,device='cuda:0')[None])[0].cpu().numpy()
        return self.stats.unnormalize(value).astype(np.float32)
    def close(self):release_encoder(self.encoder)


def endpoint(c,run,model):
    if model.startswith('control_'):
        info=c['reused_controls'][model];return ROOT/info['run'],info['sha256']
    folder=Path(run)/'training'/model;row=common.read_json(folder/'RESULT.json')
    if row['contract_digest']!=c['digest'] or row['updates']!=200:raise ValueError('new candidate incomplete')
    return folder,row['endpoint_sha256']


def validate_evaluation(c,run,row,a,expected_endpoint):
    from research import lane_provenance
    state=next(s for s in c['states'] if s['id']==row['state_id']);cut=state['cut_step']
    n=len(a['action_xy'])-cut
    if (row['contract_digest']!=c['digest'] or row['endpoint_sha256']!=expected_endpoint or not row['valid']
        or not 1<=n<=1000-cut or row['continuation_controls']!=n or not lane_provenance.reconcile(a)['matches']):
        raise ValueError('saved evaluation identity/horizon/provenance differs')
    reference=common.episode_unit(run,'entry_reference',state['id'])
    if (reference is None or row['cut_native_sha256']!=reference[0]['native_sha256']
        or a['continuation__integration'].shape!=(n+1,130)
        or not np.array_equal(a['continuation__integration'][0],reference[1]['integration'])
        or not np.isfinite(a['continuation__integration']).all()):raise ValueError('saved native continuation differs')
    if not np.array_equal(a['continuation__mocap_xy'].astype(np.float32),a['action_xy'][cut:]):
        raise ValueError('saved actual XY target differs')
    hits=np.flatnonzero((a['dxy'][cut:]<=.015)&(a['yaw_error_deg'][cut:]<=5)).tolist()
    if (hits!=([n] if row['success'] else []) or (not row['success'] and cut+n!=1000)
        or row['first_success_absolute_step']!=(cut+n if row['success'] else None)):
        raise ValueError('partial/changed task success')
    keys=row['student_query_keys']
    if len(keys)!=(n+5)//6:raise ValueError('missing or padded prediction accounting')
    for offset,key in zip(range(0,n,6),keys):
        qr,z=common.episode_unit(run,'student_queries',key);step=cut+offset;lanes=min(6,n-offset)
        if (key!=f"{row['model']}|{state['id']}|{step}" or qr['contract_digest']!=c['digest']
            or qr['endpoint_sha256']!=expected_endpoint or qr['step']!=step
            or not np.array_equal(z['pre_integration'],a['continuation__integration'][offset])
            or not np.array_equal(z['prediction'][:lanes],a['action_xy'][step:step+lanes])):
            raise ValueError('prediction/native/executed lanes differ')


def evaluations(c,cfg,point,run,ledger):
    from research.banked_rotation.runner import PairServer
    from research.fte_followup.recovery_validation import ResetGuard
    from research.perception_lifecycle.probe import bound_release
    from research.shared_cut.gpu import require_discrete
    from research import lane_provenance
    from spatial.backend import RealBackend
    _,_,accepted=previous.qualified_inputs()
    backend=None;rows=[]
    def forbidden():raise ValueError('zero teacher action queries; no sampling route')
    try:
        for index,model in enumerate(learning.MODELS):
            folder,weight_sha=endpoint(c,run,model);student=None
            states=c['states'] if index%2==0 else list(reversed(c['states']))
            try:
                for state in states:
                    ledger.tick();key=model+'|'+state['id']
                    unit=common.episode_unit(run,'evaluations',key)
                    if unit:
                        validate_evaluation(c,run,*unit,weight_sha);rows.append(unit[0]);continue
                    if backend is None:
                        backend=RealBackend('cuda:0');record_gpu(run,'environment',require_discrete(backend))
                    source_row,source=common.episode_unit(state['source_run'],state['source_stage'],state['source_key'])
                    if state['point_id'] is not None:
                        sample=next(s for s in point['samples'] if s['id']==state['point_id'])
                        raw=raw_point(sample);bank_data={k:raw[k] for k in ('cam_top','cam_side','joint_state')}
                        bank_row=dict(input_sha256=arrays_digest(bank_data),physical_sha256=None)
                        original_physical=None;expected=accepted[state['model']]
                    else:
                        bank_row,bank_data=common.episode_unit(state['bank_run'],'bank',state['bank_key'])
                        bank_row=deepcopy(bank_row);original_physical=bank_row['physical_sha256'];expected=None
                    cut=state['cut_step'];native=[];mocap=[];query_keys=[];admitted={}
                    class Proxy:
                        def chunk(self,w):
                            nonlocal student
                            before=branch.integration(backend)
                            def predict():
                                nonlocal student
                                if student is None:student=Student(cfg,folder,weight_sha,run)
                                value=student.predict(w)
                                if not np.array_equal(branch.integration(backend),before):raise ValueError('student inference changed native state')
                                return value
                            q,value=cached_prediction(c,run,model,state['id'],weight_sha,backend.env.current_step,
                                query_data(w),before,ledger,predict)
                            query_keys.append(q);return value
                    proxy=Proxy()
                    class NativePair(PairServer):
                        def chunk(self,w):
                            if self.calls*6==cut:
                                raw=query_data(w)
                                for name in ('cam_top','cam_side','joint_state'):
                                    if not np.array_equal(raw[name],bank_data[name]):raise ValueError('genuine cut input differs from archived input')
                                admitted.update(admit_native(c,run,state,backend,raw,expected,original_physical))
                                self.bank_row['physical_sha256']=admitted['physical_sha256']
                            return super().chunk(w)
                    server=NativePair(dict(cfg,prefix_tolerance=1e-8),run,state,'student',source,backend,ledger,
                        (bank_row,bank_data),forbidden,lambda:proxy)
                    original_step=backend.env.step
                    def counted(action):
                        if backend.env.current_step>=cut and not native:native.append(branch.integration(backend))
                        ledger.reserve_control();value=original_step(action)
                        if backend.env.current_step>cut:
                            native.append(branch.integration(backend));mocap.append(backend.env.data.mocap_pos[backend.env.mocap_id,:2].copy())
                        return value
                    def show(event):
                        ledger.tick();progress(run,'paired student H6',model=model,state_id=state['id'],episode_step=event['step'],
                            episodes_done=len(rows),episodes_planned=12)
                    callback,capture=lane_provenance.instrument(show)
                    ledger.begin_unit(key);backend.env.step=counted
                    try:
                        row,a=rollout.trajectory(ResetGuard(backend,source_row['initial_state_sha256']),server,
                            condition=common.condition_for_cell('home'),reset_seed=state['seed'],inference_seed=1000000+state['seed'],
                            mode='h6',horizon=6,executed_length=6,max_steps=1000,record_images=False,on_replan=callback)
                    finally:backend.env.step=original_step
                    if not server.cut or not admitted or not row['valid']:raise ValueError('native cut not admitted')
                    a,proof=lane_provenance.finalize(capture,a)
                    a.update(continuation__integration=np.asarray(native),continuation__mocap_xy=np.asarray(mocap))
                    row.update(contract_digest=c['digest'],model=model,state_id=state['id'],endpoint_sha256=weight_sha,
                        cut_step=cut,continuation_controls=len(a['action_xy'])-cut,cut_native_sha256=admitted['native_sha256'],
                        first_success_absolute_step=len(a['action_xy']) if row['success'] else None,
                        first_policy_input_sha256=server.first_input_sha,student_query_keys=query_keys,
                        camera_receipts=server.receipts,camera_health_all_valid=True,teacher_action_queries=0,provenance=proof)
                    validate_evaluation(c,run,row,a,weight_sha)
                    common.episode_unit(run,'evaluations',key,row=row,arrays=a);rows.append(row)
                    progress(run,'committed student evaluation',episodes_done=len(rows),episodes_planned=12)
            finally:
                if student is not None:student.close()
        return rows
    finally:
        if backend is not None:bound_release(backend)


def progress(run,stage,**details):
    from research.p1_closeout.runtime import progress as update
    update(run,stage,**details)


def execute(run,path,resume=False):
    run=qualified.scoped(run);c=contract(path,authorized=True)
    if run!=qualified.scoped(ROOT/c['run']):raise ValueError('exact frozen run binding differs')
    if common.owner_alive(run) or (run/'RESULT.json').exists():raise ValueError('live owner/closed result retained')
    manifest=dict(task='student636-point-correction',contract_digest=c['digest'],contract_path=str(qualified.scoped(path)))
    if resume:
        if common.read_json(run/'MANIFEST.json')!=manifest or (ROOT/'STOP').exists():raise ValueError('resume identity/project STOP refusal')
        for name in ('STOP','PAUSE_REQUEST.json'):
            p=run/name
            if p.exists():
                dest=run/'control_history';dest.mkdir(exist_ok=True);p.replace(dest/f'{time.time_ns()}_{name}')
    else:
        run.mkdir(parents=True,exist_ok=True)
        with (run/'MANIFEST.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2)
    ledger=Ledger(run,c['digest']);terminal=False
    def phase(name,status='RUNNING'):
        p=run/'PIPELINE_STATE.json';state=common.read_json(p) if p.exists() else dict(stages={})
        state.update(status='RUNNING',current_stage=name)
        state['stages'][name]=dict(status=status);common.write_json(p,state)
    try:
        with common.worker_session(run,stage='student636 point-correction learning',device='cuda:0'):
            try:
                if ledger.state['pending_forward'] is not None:ledger.finish_forward()
                cfg,point,_,_,_=material();phase('point_features')
                features=feature_cache(c,point,run,ledger);phase('point_features','COMPLETE')
                for seed in (6101,6102):
                    model=f'candidate_{seed}';phase(model)
                    def show(name,step,loss):progress(run,'point-correction update',model=name,seed=seed,
                        updates=step,updates_planned=200,loss=loss)
                    learning.train(cfg,c,run/'training'/model,seed,features,ledger,show)
                    phase(model,'COMPLETE')
                phase('evaluation');rows=evaluations(c,cfg,point,run,ledger);phase('evaluation','COMPLETE')
                contract(path,authorized=True);ledger.account()
                if (ledger.state['pending_forward'] is not None
                    or ledger.state['feature_windows']!=len(list((run/'units/features').glob('*.json')))
                    or ledger.state['student_windows']!=len(list((run/'units/student_queries').glob('*.json')))):
                    raise ValueError('charged forward units do not reconcile')
                common.write_json(run/'RESULT.json',dict(status='COMPLETE',contract_digest=c['digest'],rows=rows,
                    reading=learning.decide(rows),budget=deepcopy(ledger.state),teacher_action_queries=0,new_reset_ids=0,
                    new_semantic_updates=400,actual_optimizer_attempts=sum(ledger.state['optimizer_attempts'].values())))
                common.write_json(run/'PIPELINE_STATE.json',dict(status='COMPLETE',cases_complete=12,
                    contract_digest=c['digest'],stages={s:dict(status='COMPLETE') for s in ('point_features','candidate_6101','candidate_6102','evaluation')}))
                terminal=True
            except (Pause,Exhausted) as exc:
                ledger.account();kind='PAUSED' if isinstance(exc,Pause) else 'BUDGET_EXHAUSTED'
                common.write_json(run/('PAUSE_REQUEST.json' if kind=='PAUSED' else 'BUDGET_EXHAUSTED.json'),dict(reason=str(exc),budget=deepcopy(ledger.state)))
                common.write_json(run/'PIPELINE_STATE.json',dict(status=kind,reason=str(exc)));terminal=True
    except BaseException as exc:
        if (run/'RESULT.json').exists():
            common.write_json(run/'FINALIZATION_ERROR.json',dict(error=str(exc),preserved_result=True))
        else:
            ledger.account()
            common.write_json(run/'RESULT.json',dict(status='FAILED_TECHNICAL',error=str(exc),budget=deepcopy(ledger.state)))
            common.write_json(run/'PIPELINE_STATE.json',dict(status='FAILED',error=str(exc)))
        terminal=True
        raise
    finally:
        if not terminal:ledger.account()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','validate','admit','launch','pause','resume','status','monitor'))
    p.add_argument('--run',default=str(RUN));p.add_argument('--contract',default=str(PLAN/'CONTRACT_DRAFT.json'));args=p.parse_args(argv)
    run=qualified.scoped(args.run)
    if args.action=='prepare':
        c=prepare(args.contract,run);print(json.dumps(dict(status=c['status'],digest=c['digest'])));return
    if args.action in ('validate','admit'):
        c=contract(args.contract,authorized=args.action=='admit')
        if run!=qualified.scoped(ROOT/c['run']):raise ValueError('exact run differs')
        if args.action=='admit' and (common.owner_alive(run) or (run/'RESULT.json').exists()
            or (run/'BUDGET_EXHAUSTED.json').exists()):raise ValueError('live/completed/exhausted run retained')
        print(json.dumps(dict(status='PASS_STATIC_INPUTS_AND_SCOPE',launch_authorized=c['launch_authorized'])));return
    if args.action=='pause':
        if (run/'RESULT.json').exists() or not (run/'MANIFEST.json').exists() or common.read_json(run/'MANIFEST.json').get('task')!='student636-point-correction':
            raise ValueError('closed/unrelated run; no STOP written')
        (run/'STOP').write_text('User requested point-correction pause.\n',encoding='utf-8');return
    if args.action in ('status','monitor'):
        from research.p1_closeout import monitor
        original=monitor.snapshot
        def snapshot(path):
            d=monitor.read(Path(path)/'budget_ledger.json')
            return original(path).replace('P1 research and paper closeout','Student636 point correction')+(
                f"\nOptimizer attempts: {sum(d.get('optimizer_attempts',{}).values())}/450; endpoints fixed at200/head"
                f"\nFeature windows: {d.get('feature_windows',0)}/2 | student H6 windows: {d.get('student_windows',0)}/576"
                f"\nControls: {d.get('controls',0)}/24000 | resets: {d.get('resets',0)}/24 | teacher sampling:0"
                '\nKnown supervised states only. No independent confirmation or automatic downstream.')
        monitor.snapshot=snapshot
        if args.action=='status':print(snapshot(run))
        else:monitor.main(['--run',str(run)])
        return
    execute(run,args.contract,resume=args.action=='resume')
    if common.read_json(run/'PIPELINE_STATE.json').get('status')=='BUDGET_EXHAUSTED':raise SystemExit(2)


if __name__=='__main__':main()
