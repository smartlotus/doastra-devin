"""Finite old-state native qualification; never opens a new efficacy pool."""
import copy
from pathlib import Path
import json
import hashlib
import numpy as np
from research.skill_recovery import common
from research.teacher_state_effect import branch
from research.rotation_reference.runner import arrays_digest,query_data
from research.fte_followup.recovery_validation import physical_initial_state
from . import prepare,native_entry,episode
from .runtime import Ledger,Paused,Exhausted,commit

ROOT=common.ROOT
RUN=ROOT/'.runtime/control_induced_native_20261015'
CONTRACT=prepare.PLAN/'NATIVE_CONTRACT.json'
CAPS={'controls':2000,'resets':4,'restores':12,'queries':32}


def sha(p):return common.sha256_file(p)
def digest(c):return hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build():
    base=prepare.build();old=common.read_json(ROOT/'plans/20261015_student636_targeted_correction/CONTRACT_FROZEN.json')
    previous=ROOT/'runs/student636_targeted_correction_20261015';cases=[];inputs=dict(base['input_files'])
    for index,seed in ((0,6101),(2,6102)):
        state=old['states'][index];source_row,source=common.episode_unit(state['source_run'],state['source_stage'],state['source_key'])
        reference=common.episode_unit(previous,'entry_reference',state['id'])
        if reference is None or len(source['action_xy'])!=1000:raise ValueError('known original action/cut reference required')
        for run,stage,key in ((Path(state['source_run']),state['source_stage'],state['source_key']),
                              (previous,'entry_reference',state['id'])):
            stem=run/'units'/stage/hashlib.sha256(key.encode()).hexdigest()
            for suffix in ('.json','.npz'):
                p=stem.with_suffix(suffix);inputs[p.relative_to(ROOT).as_posix()]=sha(p)
        cases.append({'state':state,'optimization_seed':seed,'reference_run':str(previous),
                      'initial_state_sha256':source_row['initial_state_sha256']})
    paths=set(old['sources'])
    paths.update(p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.glob('*.py'))
    paths.add('operations/control_induced_transfer/entry.ps1')
    c={'schema':'control-induced-old-state-native-qualification-v1','run':RUN.relative_to(ROOT).as_posix(),
       'status':'TECHNICAL_QUALIFICATION_PREPARED','launch_authorized':False,'authorization_source':None,
       'caps':CAPS,'cases':cases,'endpoints':base['endpoints'],'inputs':inputs,
       'sources':{p:sha(ROOT/p) for p in sorted(paths)},'native_resources':old['native_resources'],
       'teacher_resources':old['teacher_resources'],'new_root_ids':0,'optimizer_updates':0,'teacher_queries':0,
       'scope':'Two historical source prefixes, four frozen heads,12-control native-copy versus persisted restoration. Exact query cache reuse;no scientific efficacy outcomes.'}
    c['digest']=digest(c);return c


def validate(c):
    if c['digest']!=digest({k:v for k,v in c.items() if k!='digest'}) or c['caps']!=CAPS or c['run']!=RUN.relative_to(ROOT).as_posix():raise ValueError('native qualification contract differs')
    for p,h in {**c['sources'],**c['inputs']}.items():
        if sha(ROOT/p)!=h:raise ValueError('native qualification input/source drift:'+p)
    for p,h in {**c['native_resources'],**c['teacher_resources']}.items():
        if sha(p)!=h:raise ValueError('designated read-only runtime/model drift:'+p)
    if not c['launch_authorized'] or not c['authorization_source']:raise ValueError('specific technical qualification authorization required')


def original_window(backend,saved,packet,ledger):
    ledger.reserve('restores');env=backend.env
    env.data=copy.copy(saved['data']);env.model.body_pos[:]=saved['body_pos'];env.model.body_quat[:]=saved['body_quat']
    env.current_step=saved['current_step'];env.max_steps=1000;env.target_xy=copy.deepcopy(saved['target_xy'])
    env.np_random.bit_generator.state=copy.deepcopy(saved['rng'])
    obs=env.get_observation();window=[copy.deepcopy(packet['window'][0]),obs]
    if not np.array_equal(branch.integration(backend),packet['integration']) or arrays_digest(query_data(window))!=packet['input_sha256']:
        raise ValueError('accepted in-memory full copy/input differs')
    return window


def execute(c,resume=False):
    validate(c);RUN.mkdir(parents=True,exist_ok=True)
    manifest={'task':'control-induced-native-qualification','contract_digest':c['digest']}
    if resume:
        if common.read_json(RUN/'MANIFEST.json')!=manifest or (ROOT/'STOP').exists():raise ValueError('exact qualification resume/global STOP mismatch')
        from research.skill_recovery import cycle_control
        if (RUN/'STOP').exists() or (RUN/'PAUSE_REQUEST.json').exists():cycle_control.resume(RUN,note='Explicit exact native qualification resume')
    else:
        with (RUN/'MANIFEST.json').open('x',encoding='utf-8') as f:json.dump(manifest,f)
    if (RUN/'RESULT.json').exists():raise ValueError('closed qualification retained')
    ledger=Ledger(RUN,c['digest'],CAPS);backend=None;student=None;checks=[]
    try:
        with common.worker_session(RUN,stage='old-state persisted native qualification',device='cuda'):
            import torch
            from spatial.backend import RealBackend
            from research.shared_cut.gpu import require_discrete
            from research.perception_lifecycle.probe import bound_release
            from research.student636_points_run import Student
            torch.set_num_threads(4)
            cfg=common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
            for case in c['cases']:
                state=case['state'];key=state['id'];saved=common.episode_unit(RUN,'qualified_cases',key)
                if saved:checks.append(saved[0]);continue
                ledger.begin(key);common.write_json(RUN/'PIPELINE_STATE.json',{'status':'RUNNING','current_stage':key,'contract_digest':c['digest']})
                backend=RealBackend('cuda:0');gpu=require_discrete(backend)
                source=common.episode_unit(state['source_run'],state['source_stage'],state['source_key'])[1]
                ledger.reserve('resets');obs=backend.reset(common.condition_for_cell('home'),state['seed']);backend.env.max_steps=1000
                if physical_initial_state(backend)[0]!=case['initial_state_sha256']:raise ValueError('historical root differs')
                history=[copy.deepcopy(obs)]
                for action in source['action_xy'][:state['cut_step']]:
                    ledger.reserve('controls');obs,_,done,truncated,_=backend.env.step(action)
                    if done or truncated:raise ValueError('historical prefix terminated early')
                    history.append(copy.deepcopy(obs));history=history[-2:]
                packet=native_entry.capture(backend,history,pending_actions=0)
                ref_row,ref=common.episode_unit(case['reference_run'],'entry_reference',key)
                if (not np.array_equal(packet['integration'],ref['integration'])
                    or not np.array_equal(packet['body_pos'],ref['body_pos']) or not np.array_equal(packet['body_quat'],ref['body_quat'])
                    or packet['input_sha256']!=ref_row['input_sha256']):raise ValueError('known native entry/camera differs')
                commit(RUN,'persisted_entries',key,{'contract_digest':c['digest'],'input_sha256':packet['input_sha256']},native_entry.arrays(packet))
                portable=native_entry.from_arrays(common.episode_unit(RUN,'persisted_entries',key)[1])
                original=branch.snapshot(backend);out={};model_checks=[]
                for arm in ('control','candidate'):
                    model=f'{arm}_{case["optimization_seed"]}';item=c['endpoints'][model]
                    student=Student(cfg,(ROOT/item['file']).parent.parent,item['sha256'],RUN)
                    baseline=original_window(backend,original,packet,ledger)
                    r,a=episode.execute(backend,student,baseline,ledger,unit_key=key+'|'+model,
                        endpoint_sha=item['sha256'],root_seed=state['seed'],stop_step=state['cut_step']+12)
                    restored=native_entry.restore(backend,portable,lambda:ledger.reserve('restores'))
                    rr,aa=episode.execute(backend,student,restored,ledger,unit_key=key+'|'+model,
                        endpoint_sha=item['sha256'],root_seed=state['seed'],stop_step=state['cut_step']+12)
                    if r!=rr or set(a)!=set(aa) or any(not np.array_equal(a[k],aa[k]) for k in a):raise ValueError('portable restoration changes continuation')
                    for k,v in a.items():out[model+'__'+k]=v
                    model_checks.append(model);student.close();student=None
                row={'state_id':key,'models':model_checks,'gpu':gpu,'native_bytes':len(packet['native_data_bytes']),
                     'input_sha256':packet['input_sha256'],'native_and_live_inputs_exact':True,
                     'copy_and_persisted_continuations_bit_exact':True,'contract_digest':c['digest']}
                commit(RUN,'qualified_cases',key,row,out);checks.append(row);bound_release(backend);backend=None
                ledger.boundary()
            common.write_json(RUN/'RESULT.json',{'status':'PASS_OLD_STATE_PERSISTED_NATIVE_QUALIFICATION','cases':checks,
                'budget':ledger.state,'sources':c['sources'],'contract_digest':c['digest'],'new_root_ids':0,
                'scope':'Two known state types and matched frozen heads;reused exact prediction cache;not independent inference determinism or new student efficacy.'})
            common.write_json(RUN/'PIPELINE_STATE.json',{'status':'COMPLETE','contract_digest':c['digest'],'cases_complete':len(checks)})
    except (Paused,Exhausted) as e:
        status='PAUSED' if isinstance(e,Paused) else 'BUDGET_EXHAUSTED'
        common.write_json(RUN/'PIPELINE_STATE.json',{'status':status,'reason':str(e),'contract_digest':c['digest']})
        raise
    except BaseException as e:
        common.write_json(RUN/'PIPELINE_STATE.json',{'status':'FAILED','error':str(e),'contract_digest':c['digest']});raise
    finally:
        if student is not None:student.close()
        if backend is not None:
            from research.perception_lifecycle.probe import bound_release
            bound_release(backend)
        ledger.save()
