"""C007: complete the original fixed cohort, with bounded fresh expert lifecycles."""
from pathlib import Path
from copy import deepcopy
import argparse,hashlib,json,sys,time
import numpy as np
from research.skill_recovery import common,cycle_control
from research.multiroot_correction import config as oldconfig,data,expert,features,training,evaluation,acquisition,selection,codec,storage,control
from research.multiroot_correction.runtime import Ledger as ParentLedger,Paused,Exhausted,UnknownWork,state
from research.privileged_native_cut import native,storage as expert_storage
from research.privileged_native_cut.ledger import Exhausted as ExpertExhausted
from research.privileged_native_cut.runner import finish_case
from research.control_induced_transfer import native_entry
from research.synchronized_visual_capture.worker import make_backend,release
from research import restore_observation as observation

ROOT=common.ROOT;OLD=oldconfig.RUN;PLAN=ROOT/'plans/20261016_cohort_completion';RUN=ROOT/'runs/cohort_completion_20261016'
REPORT=ROOT/'reports/cohort_completion_20261016';PREPARED=PLAN/'CONTRACT_PREPARED_V3.json';FROZEN=PLAN/'CONTRACT_FROZEN.json'
DECISION='plans/20260922_long_term_generalization/coordination/C007_COHORT_COMPLETION_DECISION_v1.md'
LABEL='原队列补齐能力比较';TASK='C007-cohort-completion'
PHASE_SECONDS=dict(source=0,expert=2700,pool=300,features=1200,training=1200,evaluation=5400,retention=600)
CAPS=dict(live_controls=81960,live_substeps=4098000,trial_controls=120036,trial_substeps=6001800,
    rendered_pairs=82108,student_calls=13448,conditioning_windows=1896,optimizer_attempts=900,
    resets=40,native_restores=108,backends=26,encoder_loads=10,expert_attempts=6,
    planning_sweeps=60,candidate_attempts=2880,trial_copies=2886,qualification_controls=36)
PHASE_CAPS=dict(source=dict(live_controls=0,resets=0,student_calls=0),
    expert=dict(live_controls=1440,trial_controls=120036,qualification_controls=36,expert_attempts=6,backends=12,native_restores=12),
    pool=dict(resets=40,backends=2),features=dict(conditioning_windows=1896,backends=2,encoder_loads=2),
    training=dict(optimizer_attempts=900),evaluation=dict(live_controls=80000,student_calls=13360),retention=dict(live_controls=520,student_calls=88))
RESTORE_ARRAY_CAP=8*1024*1024

class UnknownObservation(RuntimeError):pass

def record_failure(run,c,key,exc,stage):
    path=Path(run)/'failures'/(hashlib.sha256(key.encode()).hexdigest()+'.json')
    if path.exists():return
    payload=unit_files(run,'restore_observations',key)[0]
    common.write_json(path,dict(contract_digest=c['digest'],key=key,exception_type=type(exc).__name__,message=str(exc),stage=stage,
        payload_receipt=str(payload) if payload.exists() else None,payload_receipt_sha256=common.sha256_file(payload) if payload.exists() else None,
        automatic_replay=False))

def unit_files(run,stage,key):
    stem=Path(run)/'units'/stage/hashlib.sha256(key.encode()).hexdigest()
    return [stem.with_suffix(x) for x in ('.json','.npz')]

def old_unit(c,stage,key):
    for p in unit_files(OLD,stage,key):
        if common.sha256_file(p)!=c['inputs'][p.relative_to(ROOT).as_posix()]:raise ValueError('historical reference changed')
    unit=common.episode_unit(OLD,stage,key)
    if unit is None or unit[0]['contract_digest']!=c['parent_contract_digest']:raise ValueError('foreign historical reference')
    return unit

def entry_packet(c,case):
    packet=native.from_arrays(old_unit(c,'cuts',case['key'])[1]);qr,q=old_unit(c,'queries',case['key']+'|q|72')
    canonical=observation.query_data(packet['window'])
    if packet['current_step']!=72 or packet['input_sha256']!=qr['input_sha256'] or any(not np.array_equal(v,q[n]) for n,v in canonical.items()):
        raise ValueError('original cut/source query identity differs')
    return packet

def fragment(c,run,key):
    inherited=key in c['inherited_keys']
    meta,a=old_unit(c,'corrective_fragments',key) if inherited else common.episode_unit(run,'corrective_fragments',key)
    expected=c['parent_contract_digest'] if inherited else c['digest']
    if meta['contract_digest']!=expected or not meta['qualified']:raise ValueError('unqualified or foreign correction')
    n=len(a['action_xy'])
    if n<6 or not np.array_equal(a['joint_state'][1:],a['physical_joint_state'].astype(np.float32)) or not np.array_equal(a['mocap_xy'][1:].astype(np.float32),a['action_xy']):
        raise ValueError('historical/current fragment actual labels or observations changed')
    adapted=dict(meta,contract_digest=c['digest'])
    if inherited:
        p=unit_files(OLD,'corrective_fragments',key)[0]
        adapted['read_only_reference']=dict(run=str(OLD.relative_to(ROOT)),key=key,contract_digest=expected,receipt_sha256=common.sha256_file(p),new_demonstration=False)
    return adapted,a

def pool_registry():
    """Actual registered resets/initial observations only; do not open reserved trajectories."""
    paths=set(ROOT.glob('runs/*/RESETS_MATERIALIZED.json'))|set(ROOT.glob('runs/*/*/RESETS_MATERIALIZED.json'))
    paths.update(ROOT.glob('runs/*/DEVELOPMENT_POOL.json'));paths.update(ROOT.glob('runs/*/units/initials/*.json'))
    wanted=set(oldconfig.DEV_IDS);pins={};collisions=[]
    def scan(value,path):
        if isinstance(value,list):
            for v in value:scan(v,path)
        elif isinstance(value,dict):
            for name,v in value.items():
                if name in ('root_seed','reset_seed','seed') and type(v) is int and v in wanted:collisions.append(dict(path=path,seed=v))
                scan(v,path)
    for p in sorted(paths):
        if p.is_relative_to(RUN):continue
        name=p.relative_to(ROOT).as_posix();scan(common.read_json(p),name);pins[name]=common.sha256_file(p)
    if collisions:raise ValueError('development pool already observed: '+repr(collisions))
    if (OLD/'DEVELOPMENT_POOL.json').exists():raise ValueError('parent downstream pool was already opened')
    return dict(status='PASS_ACTUAL_REGISTERED_POOL_UNUSED',pins=pins,probe_ids=oldconfig.DEV_IDS,
        limit='Registered metadata only; unregistered historical exposure remains unknown. Parent plans reserved the same pool but never materialized it.')

def prepare():
    if PREPARED.exists() or FROZEN.exists():raise ValueError('retain existing C007 identity')
    parent=common.read_json(oldconfig.FROZEN);c=deepcopy(parent);seal=common.read_json(OLD/'SOURCE_POOL_SEAL.json');registry=pool_registry()
    inherited=[x for x in seal['selected'] if x['source_seed']==6101];selected=[dict(x,exposure_history='C005 technical restore attempt; zero trial/live' if x['root_seed']==2306101612 else 'C005 selected but never entered') for x in seal['selected'] if x['source_seed']==6102]
    if [x['root_seed'] for x in selected]!=list(range(2306101612,2306101618)) or len(inherited)!=6:raise ValueError('original selection changed')
    inputs={}
    def pin(p):inputs[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for name,h in parent['inputs'].items():
        if common.sha256_file(ROOT/name)!=h:raise ValueError('parent immutable scientific input changed: '+name)
        inputs[name]=h
    for name in [DECISION,oldconfig.FROZEN.relative_to(ROOT).as_posix(),'reports/l1_coordination_20261016/C006_RESULT.md',
        'reports/restore_observation_20261016/RAW_AUDIT.json','reports/multiroot_correction_20261016/PARTIAL_SAVED_AUDIT.json',
        'runs/multiroot_correction_20261016/SOURCE_POOL_SEAL.json','runs/multiroot_correction_20261016/budget_ledger.json',
        'runs/multiroot_correction_20261016/expert_budget_ledger.json','runs/restore_observation_20261016/RESULT.json']:
        pin(ROOT/name)
    for row in seal['rows']:
        for p in unit_files(OLD,'source_membership',row['key']):pin(p)
    for case in selected:
        for stage,key in [('cuts',case['key']),('sources',case['key']),('queries',case['key']+'|q|72')]:
            for p in unit_files(OLD,stage,key):pin(p)
    for case in inherited:
        for stage in ('cases','corrective_fragments'):
            for p in unit_files(OLD,stage,case['key']):pin(p)
    inputs.update(registry['pins'])
    sources={n:common.sha256_file(ROOT/n) for n in parent['sources']}
    for n in ['research/cohort_completion.py','research/restore_observation.py','tests/test_cohort_completion.py','operations/cohort_completion/entry.ps1']:
        sources[n]=common.sha256_file(ROOT/n)
    for a,b in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')]:
        n=a+LABEL+b+'.bat';sources[n]=common.sha256_file(ROOT/n)
    known=set(parent['known_initial_hashes']);known.update(x['initial_state_sha256'] for x in seal['rows'])
    c.update(schema='C007-original-cohort-completion-v1',status='PREPARED_NOT_EXECUTION_ENABLED',execution_enabled=False,
        execution_decision=dict(path=DECISION,sha256=inputs[DECISION]),parent_contract_digest=parent['digest'],run=RUN.relative_to(ROOT).as_posix(),
        selected=selected,inherited_keys=[x['key'] for x in inherited],inherited_cases=inherited,pool_registry=registry,
        known_initial_hashes=sorted(known),inputs=inputs,sources=sources,caps=CAPS,phase_caps=PHASE_CAPS,phase_seconds=PHASE_SECONDS,seconds_cap=11400,
        fresh_expert_backend=True,maximum_backend_uses_per_expert=2,restore_array_cap=RESTORE_ARRAY_CAP,
        resource_derivation=dict(backends='12 expert (6 initial + at most 1 resume each), 2 pool, 2 feature encoders, 2 evaluation environments + 8 student encoder backends = 26; finite caps may stop repeated pauses',
            encoder_loads='2 feature + 8 student = 10',restores='12 expert initial/resume + 84 registered evaluation/retention entries + 12 bounded physical continuations =108',
            rendered_pairs='81960 live controls + 40 reset observations +108 restores; leave getters unchanged',storage='Conservative original 23.7GB planning categories retained, plus108*(8MiB observation arrays+1MiB metadata); runtime guard still authoritative'),
        carried_costs=dict(C005=common.read_json(OLD/'budget_ledger.json'),C005_expert=common.read_json(OLD/'expert_budget_ledger.json'),C006=common.read_json(ROOT/'runs/restore_observation_20261016/budget_ledger.json')),
        scope='Completion of the original C005 selected development cohort, carrying all historical cost/exposure. Utility of corrective data at matched training exposure; not new independent roots, equal acquisition cost, spatial generalization or method validity.')
    c['storage_planning']=storage.estimate(c);extra=108*(RESTORE_ARRAY_CAP+1024*1024)
    c['storage_planning']['estimated_required_free_bytes']+=extra
    c['storage_planning']['categories'].append(dict(category='bounded_restore_observation_evidence',bytes=extra,assumption='108 records; 8MiB array bound and1MiB metadata each; no new renderer calls'))
    c['digest']=oldconfig.digest({k:v for k,v in c.items() if k!='digest'});validate(c)
    for case in selected:entry_packet(c,case)
    for key in c['inherited_keys']:fragment(c,OLD,key)
    common.write_json(PREPARED,c);common.write_json(PLAN/'POOL_REGISTRY.json',registry)
    for n in sources:
        p=ROOT/n
        if Path(n).is_absolute() or not p.resolve().is_relative_to(ROOT.resolve()):raise ValueError('external source snapshot write refused')
        dest=PLAN/'source_snapshot_v3'/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    return c

def validate(c,execution=False):
    if c['digest']!=oldconfig.digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('C007 digest changed')
    fixed=dict(schema='C007-original-cohort-completion-v1',run=RUN.relative_to(ROOT).as_posix(),caps=CAPS,phase_caps=PHASE_CAPS,phase_seconds=PHASE_SECONDS,
        seconds_cap=11400,updates_per_model=200,initial_optimizer_steps=3600,final_optimizer_steps=3800,original_contexts=384,supplementary_contexts=96,
        minimum_corrective_roots=6,minimum_corrective_actions=6,original_horizon=1000,source_cut=72,development_count=20,
        optimization_seeds=[6101,6102],development_probe_ids=oldconfig.DEV_IDS,fresh_expert_backend=True,maximum_backend_uses_per_expert=2,
        restore_array_cap=RESTORE_ARRAY_CAP,success_distance=.015,success_yaw=5.,baseline_minimum_successes=4,net_gain_screen=2,
        expert_live_controls_per_root=240,expert_trial_controls_per_root=20006,expert_sweeps_per_root=10,expert_seconds_per_root=450)
    if any(c.get(k)!=v for k,v in fixed.items()):raise ValueError('C007 fixed scientific/resource scope changed')
    if [x['root_seed'] for x in c['selected']]!=list(range(2306101612,2306101618)):raise ValueError('selected roots changed')
    for n,h in {**c['inputs'],**c['sources'],**c['native_resources'],**c['teacher_resources']}.items():
        if common.sha256_file(ROOT/n)!=h:raise ValueError('C007 source/input drift: '+n)
    pool_registry()
    if execution and (not c['execution_enabled'] or c['status']!='FROZEN_EXECUTION_ENABLED'):raise ValueError('not frozen for execution')
    return c

class Ledger(ParentLedger):
    def __init__(self,run,c,**kw):
        super().__init__(run,c,**kw)
        if self.state['phase']=='source':self.state['phase']='expert'
        self.state.setdefault('case_backend_uses',{});self.state.setdefault('restore_observation_attempts',0)
        self.state.setdefault('unknown_restore_observations',[]);self.state.setdefault('pending_restore_observation',None);self.save()

def restorer(c,ledger,original):
    """Persist genuine current RGB/joints before the original strict assertion; no extra getter."""
    def restore(b,packet,charge):
        if ledger.state.get('unknown_restore_observations') or ledger.state.get('pending_restore_observation'):
            raise UnknownObservation('uncommitted prior observation retained; no replay')
        storage.check(ledger.run,c)
        ledger.state['restore_observation_attempts']+=1;number=ledger.state['restore_observation_attempts'];ledger.save()
        if number>c['caps']['native_restores']:raise Exhausted('restore observation attempt cap')
        key='restore|'+str(number);before=observation.snapshot(b,False);getter=b.env.get_observation;called=[False];entered=[False];saved=[False]
        had_instance='get_observation' in vars(b.env)
        def observed():
            if entered[0]:raise native.TechnicalError('second getter in one strict restoration')
            entered[0]=True;storage.check(ledger.run,c);pre=observation.snapshot(b,False)
            ledger.state['pending_restore_observation']=key;ledger.save()
            called[0]=True;actual=getter();post=observation.snapshot(b,False)
            expected=observation.query_data(packet['window']);conversion_error=None
            try:canonical=observation.query_data([packet['window'][0],actual])
            except (ValueError,TypeError) as exc:canonical=None;conversion_error=str(exc)
            arrays={**{'expected__'+n:v for n,v in expected.items()},**{'actual__'+n:v for n,v in (canonical or {}).items()},
                'raw_current__joint_state':np.asarray([actual[n] for n in common.STATE_NAMES]),
                **{'raw_current__'+n:actual[n] for n in ('cam_top','cam_side')}}
            for label,(_,a) in [('before',before),('restored_pre',pre),('post',post)]:arrays.update({label+'__'+n:v for n,v in a.items()})
            if sum(v.nbytes for v in arrays.values())>c['restore_array_cap']:raise storage.StorageLow('bounded restore evidence exceeds array cap; no second observation')
            storage.check(ledger.run,c)
            row=dict(contract_digest=c['digest'],key=key,phase=ledger.state['phase'],
                active_case=ledger.state.get('active_rollout') if ledger.state['phase'] in ('evaluation','retention') else ledger.state.get('active_case'),
                expected_input_sha256=packet['input_sha256'],actual_input_sha256=observation.arrays_digest(canonical) if canonical is not None else None,
                canonical_conversion_error=conversion_error,
                differences={n:observation.difference(expected[n],canonical[n]) for n in expected} if canonical is not None else dict(error=conversion_error),
                before=observation.plain(before[0]),restored_pre=observation.plain(pre[0]),post=observation.plain(post[0]),actual_saved_before_original_assertion=True)
            common.episode_unit(ledger.run,'restore_observations',key,row=row,arrays=arrays);saved[0]=True
            return actual
        b.env.get_observation=observed
        try:
            history=original(b,packet,charge)
            if not called[0] or not saved[0]:raise native.TechnicalError('strict restore lacked saved genuine observation')
            ledger.state['pending_restore_observation']=None;ledger.save()
            return history
        except BaseException as exc:
            record_failure(ledger.run,c,key,exc,'C007 strict restore; actual_saved='+str(saved[0]))
            if called[0] and not saved[0]:
                ledger.state['unknown_restore_observations'].append(key);ledger.save()
                raise UnknownObservation('getter attempted but actual was not durably committed; technical closure, no replay') from exc
            raise
        finally:
            if had_instance:b.env.get_observation=getter
            else:del b.env.get_observation
    return restore

def verified_gate(c,ledger,gate):
    if gate.get('contract_digest')!=c['digest']:raise ValueError('foreign cached corrective gate')
    rows=[]
    for case in c['inherited_cases']:
        meta,a=fragment(c,ledger.run,case['key']);oldrow,_=old_unit(c,'cases',case['key'])
        rows.append(dict(oldrow,contract_digest=c['digest'],key=case['key'],source_seed=6101,root_seed=case['root_seed'],
            synchronized_rgb_valid=True,executed_h6_labels_valid=True,read_only_reference=meta['read_only_reference']))
    for case in c['selected']:
        unit=common.episode_unit(ledger.run,'cases',case['key'])
        if unit is None or unit[0].get('contract_digest')!=c['digest'] or unit[0].get('case_key')!=case['key']:raise ValueError('fixed selected outcome missing or foreign')
        if unit[0]['outcome']=='FIRST_JOINT_SUCCESS_WITNESSED' and common.episode_unit(ledger.run,'corrective_fragments',case['key']) is None:
            raise ValueError('cached gate missing original qualified fragment')
        rows.append(expert.qualified_fragment(ledger.run,c,case,unit[0]))
    if gate.get('rows')!=rows:raise ValueError('cached gate differs from fixed historical/current outcomes')
    recomputed=selection.corrective_gate(c,rows)
    if any(gate.get(n)!=v for n,v in recomputed.items()):raise ValueError('cached gate predicate differs')
    return gate

def collect(c,ledger,backend_factory=make_backend,release_backend=release):
    done=ledger.run/'CORRECTIVE_GATE.json'
    if done.exists():return verified_gate(c,ledger,common.read_json(done))
    ledger.phase('expert');special=expert.specialist_config(c,c['selected'])
    special['cap_seconds']=2700;special['caps'].update(live_controls=1440,live_substeps=72000,trial_controls=120036,trial_substeps=6001800,
        qualification_controls=36,planning_sweeps=60,candidate_attempts=2880,trial_copies=2886,live_restores=12)
    for limits in special['case_caps'].values():limits['live_restores']=2
    detail=expert.SpecialistLedger(ledger.run,special,ledger);rows=[]
    try:
        detail.reconcile_pending()
        for case in c['inherited_cases']:
            meta,a=fragment(c,ledger.run,case['key']);oldrow,_=old_unit(c,'cases',case['key'])
            rows.append(dict(oldrow,contract_digest=c['digest'],key=case['key'],source_seed=6101,root_seed=case['root_seed'],
                synchronized_rgb_valid=True,executed_h6_labels_valid=True,read_only_reference=meta['read_only_reference']))
        for case in c['selected']:
            ledger.boundary();saved=common.episode_unit(ledger.run,'cases',case['key'])
            if saved:rows.append(expert.qualified_fragment(ledger.run,special,case,saved[0]));continue
            detail.activate(case['key']);ledger.state['active_case']=case['key'];ledger.save();backend=None
            if common.episode_unit(ledger.run,'expert_attempts',case['key']) is None:
                ledger.begin_external('expert_attempts',case['key'],dict(expert_attempts=1))
                common.episode_unit(ledger.run,'expert_attempts',case['key'],row=dict(contract_digest=c['digest'],exposure_history=case['exposure_history']),arrays={});ledger.finish_external()
            try:
                used=ledger.state['case_backend_uses'].get(case['key'],0)
                if used>=2:raise ExpertExhausted('two charged backend lifecycles per original entry exhausted')
                ledger.reserve(backends=1);ledger.state['case_backend_uses'][case['key']]=used+1;ledger.save()
                backend,gpu=backend_factory();common.write_json(ledger.run/'gpu'/f'{case["root_seed"]}-{used+1}.json',gpu)
                row=expert.continue_case(ledger.run,special,case,native.World(backend),detail,initial_packet=entry_packet(c,case),
                    source_loader=lambda case:old_unit(c,'sources',case['key']),restore_callback=restorer(c,ledger,native.restore))
            except ExpertExhausted as exc:
                saved=expert_storage.load_checkpoint(ledger.run,special,case)
                if saved:row=finish_case(ledger.run,special,case,saved[0],saved[2],'INCOMPLETE_RESOURCE_OR_PLANNING_CAP',str(exc))
                else:
                    row=dict(contract_digest=c['digest'],case_key=case['key'],outcome='INCOMPLETE_RESOURCE_OR_PLANNING_CAP',reason=str(exc),controls=0,last_step=None)
                    common.episode_unit(ledger.run,'cases',case['key'],row=row,arrays={})
            finally:
                if backend is not None:release_backend(backend)
            rows.append(expert.qualified_fragment(ledger.run,special,case,row))
        gate=dict(contract_digest=c['digest'],rows=rows,**selection.corrective_gate(c,rows));verified_gate(c,ledger,gate)
        common.write_json(done,gate);return gate
    finally:detail.close()

def stages(c,ledger):
    gate=collect(c,ledger);ledger.boundary()
    ledger.state['active_case']=None;ledger.save()
    result=dict(corrective_gate=gate,training_models=0,evaluation_episodes=0,development_signal=False)
    if not gate['admitted']:return dict(result,reading=gate['reading'])
    pool=acquisition.development_pool(c,ledger)
    if pool['status']!='COMPLETE':return dict(result,reading=pool['status'])
    correction=features.extract(c,ledger,gate,fragment_loader=lambda key:fragment(c,ledger.run,key))
    endpoints=training.train_all(c,ledger,correction)
    measured=evaluation.run(c,ledger,endpoints,pool,restore_callback=restorer(c,ledger,native_entry.restore))
    return dict(result,reading=measured['reading'],training_models=4,evaluation_episodes=80,development_signal=measured['development_signal'],evaluation=measured)

def audit(c,ledger,result):
    ledger.reconcile();counts={};physical=0
    for folder in (ledger.run/'units').iterdir():
        if not folder.is_dir():continue
        counts[folder.name]=0
        for p in folder.glob('*.json'):
            r=common.read_json(p);row,a=common.episode_unit(ledger.run,folder.name,r['key'])
            if row['contract_digest']!=c['digest']:raise ValueError('foreign current-run unit')
            if folder.name in ('expert_chunks','roll_chunks'):physical+=row['controls']
            counts[folder.name]+=1
    if physical!=ledger.state['actual_live_controls']:raise ValueError('actual physical receipts disagree with ledger')
    if any(ledger.state[n] is not None for n in ('pending_live','pending_forward','pending_external')):raise UnknownWork('pending current-run work')
    gate=result['corrective_gate'];recomputed=selection.corrective_gate(c,gate['rows'])
    if any(gate[k]!=v for k,v in recomputed.items()):raise ValueError('data gate mismatch')
    for key in gate['eligible']:fragment(c,ledger.run,key)
    if result['evaluation_episodes']==80:
        measured=result['evaluation'];rows={};retained={}
        from research.multiroot_correction import rollouts
        for model in c['models']:
            rows[model]=[]
            for row in [*measured['rows'][model],measured['retention_rows'][model]]:
                actual,a=common.episode_unit(ledger.run,'rollouts',row['case_key'])
                if actual!=row:raise ValueError('saved matrix summary differs')
                data.validate_rollout(c,dict(key=row['case_key'],start_step=row['start_step'],limit=1000,endpoint_sha256=row['endpoint_sha256']),row,a)
                data.joined(ledger.run,row['case_key'],c)
                if row['phase']=='evaluation':rows[model].append(row)
                else:retained[model]=row
        stats=evaluation.statistics(c,rows,retained)
        if any(measured[k]!=v for k,v in stats.items()):raise ValueError('statistics mismatch')
        from research.multiroot_correction import models
        from research.late_supervision.training import state_digest
        samplers={}
        for model in c['models']:
            folder=ledger.run/'training'/model;info=common.read_json(folder/'RESULT.json');saved,_=models.endpoint(folder,info['endpoint_sha256'],3800)
            if saved['identity']!=c['digest']+'|'+model or info['updates']!=200 or info['source_optimizer_steps']!=3600:raise ValueError('training endpoint lineage changed')
            if state_digest(saved['sampler_rng'])!=info['sampler_sha256']:raise ValueError('saved training RNG differs')
            samplers[model]=state_digest(saved['sampler_rng'])
        for seed in (6101,6102):
            if samplers[f'control_{seed}']!=samplers[f'candidate_{seed}']:raise ValueError('matched exposure streams differ')
    return dict(status='PASS_SAVED_TECHNICAL_AUDIT',counts=counts,actual_new_live_controls=physical,
        inherited_roots=6,inherited_cost_not_zero=True,reading=result['reading'])

def execute(c):
    validate(c,execution=True)
    if control.read(RUN/'MANIFEST.json')!=dict(task=TASK,contract_digest=c['digest']):raise ValueError('exact dispatched C007 identity required')
    if (RUN/'RESULT.json').exists() or control.read(RUN/'PIPELINE_STATE.json').get('status') in ('FAILED_TECHNICAL','BUDGET_EXHAUSTED','COMPLETE'):
        raise ValueError('closed C007 retained')
    with common.worker_session(RUN,stage='original cohort completion',device='cuda:0'):
        codec.anchor(RUN,c,force=True);ledger=Ledger(RUN,c)
        try:
            data.reconcile_live_index(ledger);ledger.reconcile()
            if ledger.state['pending_restore_observation'] or ledger.state['unknown_restore_observations']:
                raise UnknownObservation('previous unknown observation; no automatic replay')
            ledger.boundary();state(RUN,'RUNNING',c)
            result=stages(c,ledger);validate(c,execution=True);ledger.boundary()
            common.write_json(RUN/'SAVED_AUDIT.json',audit(c,ledger,result));ledger.close()
            common.write_json(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=c['digest'],**result,budget=ledger.state,
                carried_costs=c['carried_costs'],method_validity_established=False,independent_confirmation=False))
            state(RUN,'COMPLETE',c,reading=result['reading'])
        except (Paused,Exhausted,storage.StorageLow) as exc:
            status='BUDGET_EXHAUSTED' if isinstance(exc,Exhausted) else 'PAUSED';state(RUN,status,c,reason=str(exc))
            common.write_json(RUN/('BUDGET_EXHAUSTED.json' if status=='BUDGET_EXHAUSTED' else 'PAUSE_REQUEST.json'),dict(reason=str(exc)))
        except BaseException as exc:
            key=ledger.state.get('active_rollout') if ledger.state['phase'] in ('evaluation','retention') else ledger.state.get('active_case')
            record_failure(RUN,c,key or 'worker',exc,'C007 worker technical closure')
            state(RUN,'FAILED_TECHNICAL',c,reason=str(exc));raise
        finally:
            if ledger.state['session_open']:ledger.close()

def snapshot():
    b=control.read(RUN/'budget_ledger.json');s=control.read(RUN/'PIPELINE_STATE.json');h=control.read(RUN/'heartbeat.json')
    lines=[LABEL+' — Q closes monitor only',str(RUN),f"Status: {s.get('status','NOT_LAUNCHED')} | owner: {common.owner_alive(RUN)}",
        f"Phase: {b.get('phase','--')} | case: {b.get('active_case',h.get('case_key','--'))} | step/update: {h.get('episode_step',h.get('updates','--'))}",
        f"Active: {b.get('spent_seconds',0):.2f}/11400 s | actual new live: {b.get('actual_live_controls',0)}"]
    lines.extend(f"{n}: {b.get('used',{}).get(n,0)}/{v}" for n,v in CAPS.items());lines.append('Reason: '+str(s.get('reason','--')))
    return '\n'.join(lines)

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','freeze','check','launch','resume','pause','worker','status','monitor']);p.add_argument('--once',action='store_true');a=p.parse_args(argv)
    if a.action=='prepare':print(json.dumps(dict(status='PREPARED',digest=prepare()['digest'])));return
    if a.action in ('status','monitor'):
        if a.action=='status':print(snapshot())
        else:
            from research.p1_closeout import monitor
            monitor.snapshot=lambda _:snapshot();monitor.main(['--run',str(RUN)]+(['--once'] if a.once else []))
        return
    if a.action=='freeze':
        if FROZEN.exists():raise ValueError('frozen C007 retained')
        c=validate(common.read_json(PREPARED));c.update(status='FROZEN_EXECUTION_ENABLED',execution_enabled=True)
        c['digest']=oldconfig.digest({k:v for k,v in c.items() if k!='digest'});validate(c,execution=True);common.write_json(FROZEN,c);print(c['digest']);return
    c=validate(common.read_json(FROZEN if FROZEN.exists() else PREPARED),execution=a.action not in ('check',))
    if a.action=='check':print(json.dumps(dict(status='PASS_C007',digest=c['digest'],execution_enabled=c['execution_enabled'])));return
    if a.action=='worker':execute(c);return
    if a.action=='pause':
        if not (RUN/'MANIFEST.json').exists() or (RUN/'RESULT.json').exists():raise ValueError('no unfinished C007')
        print(json.dumps(cycle_control.request_pause(RUN,note='manual C007 pause')));return
    print(json.dumps(control.dispatch(c,a.action,RUN,validator=validate,module='research.cohort_completion',task=TASK)))

if __name__=='__main__':main()
