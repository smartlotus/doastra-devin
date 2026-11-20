"""Frozen-Control source pools, sealed selections and matched Candidate continuations.

No training or teacher operation. Importing this module never launches work.
"""
import json
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.fte_followup.recovery_validation import physical_initial_state
from . import prepare,episode,native_entry
from .protocol import TARGET_RECOVERY,TARGET_SENTINEL,interpret,first_entry
from .runtime import Ledger,Paused,Exhausted,commit

ROOT=common.ROOT
RUN=ROOT/'runs/control_induced_transfer_20261015'
CONTRACT=prepare.PLAN/'TRANSFER_CONTRACT_FROZEN.json'
CAPS={'controls':100000,'resets':72,'restores':40,'queries':16800}
SEEDS=(6101,6102)
PURPOSES=('recovery','finishing_sentinel')
TARGETS={'recovery':TARGET_RECOVERY,'finishing_sentinel':TARGET_SENTINEL}


def source_key(seed,purpose,root):return f'{seed}|{purpose}|{root}'


def eligible(row,purpose):
    return row['cut_step'] is not None and (purpose=='recovery' or row['success'])


def selected(run,c,seed,purpose):
    items=[]
    for root in c['root_ids'][purpose]:
        key=source_key(seed,purpose,root);unit=common.episode_unit(run,'sources',key)
        if unit is not None and eligible(unit[0],purpose):items.append({'key':key,'root_seed':root})
        if len(items)==TARGETS[purpose]:break
    return items


def unit_bindings(run,stage,key):
    import hashlib
    stem=Path(run)/'units'/stage/hashlib.sha256(key.encode()).hexdigest()
    return {p.relative_to(run).as_posix():common.sha256_file(p) for p in (stem.with_suffix('.json'),stem.with_suffix('.npz'))}


def seal_pools(run,c):
    pools={str(s):{p:selected(run,c,s,p) for p in PURPOSES} for s in SEEDS}
    files={}
    for seed in SEEDS:
        for purpose in PURPOSES:
            admitted=0
            for root in c['root_ids'][purpose]:
                if admitted==TARGETS[purpose]:break
                key=source_key(seed,purpose,root);unit=common.episode_unit(run,'sources',key)
                if unit is None:raise ValueError('source pool cannot seal before all required Control units')
                files.update(unit_bindings(run,'sources',key))
                if unit[0]['cut_step'] is not None:
                    if common.episode_unit(run,'cuts',key) is None:raise ValueError('missing source cut')
                    files.update(unit_bindings(run,'cuts',key))
                admitted+=int(eligible(unit[0],purpose))
    seal={'contract_digest':c['digest'],'pools':pools,'source_files':files,
          'candidate_outcomes_used_for_selection':False}
    path=Path(run)/'SOURCE_POOL_SEAL.json'
    if path.exists():
        if common.read_json(path)!=seal:raise ValueError('sealed source pool changed')
    else:common.write_json(path,seal)
    return seal


def collect_sources(run,c,ledger,make_backend,make_student,release):
    for seed in SEEDS:
        model=f'control_{seed}';student=None;backend=None
        try:
            for purpose in PURPOSES:
                count=0
                for root in c['root_ids'][purpose]:
                    if count==TARGETS[purpose]:break
                    key=source_key(seed,purpose,root);saved=common.episode_unit(run,'sources',key)
                    if saved is not None:
                        count+=int(eligible(saved[0],purpose));continue
                    ledger.begin(key)
                    if backend is None:backend=make_backend()
                    if student is None:student=make_student(model)
                    ledger.reserve('resets');obs=backend.reset(common.condition_for_cell('home'),root)
                    backend.env.max_steps=1000
                    initial,_=physical_initial_state(backend)
                    if initial in c['excluded_initial_state_sha256']:raise ValueError('known development initial state recurred')
                    row,a=episode.execute(backend,student,[obs,obs],ledger,unit_key=key,
                        endpoint_sha=c['endpoints'][model]['sha256'],root_seed=root,purpose=purpose,camera_rule=c['camera_health'])
                    row.update(model=model,optimization_seed=seed,purpose=purpose,initial_state_sha256=initial,
                               gpu=backend.transfer_gpu_receipt)
                    commit(run,'sources',key,row,a);count+=int(eligible(row,purpose));ledger.boundary()
        finally:
            if student is not None:student.close()
            if backend is not None:release(backend)
    return seal_pools(run,c)


def evaluate_candidates(run,c,seal,ledger,make_backend,make_student,release):
    # Recheck every source/cut hash before opening Candidate results.
    for path,h in seal['source_files'].items():
        if common.sha256_file(Path(run)/path)!=h:raise ValueError('sealed Control data drift')
    for seed in SEEDS:
        model=f'candidate_{seed}';student=None;backend=None
        try:
            for purpose in PURPOSES:
                for item in seal['pools'][str(seed)][purpose]:
                    key=item['key']
                    if common.episode_unit(run,'candidates',key) is not None:continue
                    ledger.begin('candidate|'+key)
                    if backend is None:backend=make_backend()
                    if student is None:student=make_student(model)
                    cut_row,cut_arrays=common.episode_unit(run,'cuts',key)
                    packet=native_entry.from_arrays(cut_arrays)
                    window=native_entry.restore(backend,packet,lambda:ledger.reserve('restores'))
                    row,a=episode.execute(backend,student,window,ledger,unit_key='candidate|'+key,
                        endpoint_sha=c['endpoints'][model]['sha256'],root_seed=item['root_seed'],camera_rule=c['camera_health'])
                    row.update(model=model,optimization_seed=seed,purpose=purpose,
                        source_key=key,entry_input_sha256=packet['input_sha256'],gpu=backend.transfer_gpu_receipt)
                    commit(run,'candidates',key,row,a);ledger.boundary()
        finally:
            if student is not None:student.close()
            if backend is not None:release(backend)


def reading(run,c,seal):
    rec={str(s):[] for s in SEEDS};sentinel={str(s):[] for s in SEEDS}
    for seed in SEEDS:
        for purpose in PURPOSES:
            for item in seal['pools'][str(seed)][purpose]:
                key=item['key'];control=common.episode_unit(run,'sources',key)
                candidate=common.episode_unit(run,'candidates',key)
                if candidate is None:raise ValueError('missing Candidate is incomplete, never policy failure')
                r,a=candidate;cr,ca=control;_,cut=common.episode_unit(run,'cuts',key)
                step=r['start_step']
                if not np.array_equal(a['integration'][0],ca['integration'][step]):raise ValueError('paired native entry differs')
                if not np.array_equal(a['integration'][0],cut['integration']):raise ValueError('cut native entry differs')
                pair={'root_seed':item['root_seed'],'control_success':cr['success'],
                      'candidate_success':r['success'],'valid':cr['valid'] and r['valid']}
                (rec if purpose=='recovery' else sentinel)[str(seed)].append(pair)
    return interpret(rec,sentinel)


def execute(c,resume=False):
    from .campaign_contract import validate
    validate(c,authorized=True);run=ROOT/c['run'];manifest={'task':'control-induced-transfer','contract_digest':c['digest']}
    run.mkdir(parents=True,exist_ok=True)
    if resume:
        if common.read_json(run/'MANIFEST.json')!=manifest:raise ValueError('exact run identity required')
    else:
        with (run/'MANIFEST.json').open('x',encoding='utf-8') as f:json.dump(manifest,f)
    if (run/'RESULT.json').exists():raise ValueError('completed run is closed')
    ledger=Ledger(run,c['digest'],c['caps'])
    try:
        with common.worker_session(run,stage='control-induced transfer',device='cuda'):
            import torch
            from spatial.backend import RealBackend
            from research.shared_cut.gpu import require_discrete
            from research.perception_lifecycle.probe import bound_release
            from research.student636_points_run import Student
            torch.set_num_threads(4)
            cfg=common.read_json(ROOT/'plans/20261012_recovery_learning/CONTRACT.json')
            def backend():
                b=RealBackend('cuda:0')
                try:b.transfer_gpu_receipt=require_discrete(b)
                except BaseException:bound_release(b);raise
                return b
            def student(model):
                item=c['endpoints'][model]
                return Student(cfg,(ROOT/item['file']).parent.parent,item['sha256'],run)
            ledger.boundary();ledger.reconcile_pending()
            common.write_json(run/'PIPELINE_STATE.json',{'status':'RUNNING','current_stage':'frozen Control pools','contract_digest':c['digest']})
            seal=collect_sources(run,c,ledger,backend,student,bound_release)
            ledger.boundary()
            common.write_json(run/'PIPELINE_STATE.json',{'status':'RUNNING','current_stage':'sealed Candidate continuations','contract_digest':c['digest']})
            evaluate_candidates(run,c,seal,ledger,backend,student,bound_release)
            ledger.save();result=reading(run,c,seal)
            from .campaign_audit import audit
            verification=audit(run,c,seal)
            common.write_json(run/'RAW_AUDIT.json',verification)
            common.write_json(run/'RESULT.json',dict(result,status='COMPLETE',contract_digest=c['digest'],budget=ledger.state,
                source_seal_sha256=common.sha256_file(run/'SOURCE_POOL_SEAL.json')))
            common.write_json(run/'PIPELINE_STATE.json',{'status':'COMPLETE','current_stage':result['reading'],'contract_digest':c['digest']})
    except (Paused,Exhausted) as e:
        common.write_json(run/'PIPELINE_STATE.json',{'status':'PAUSED' if isinstance(e,Paused) else 'BUDGET_EXHAUSTED','reason':str(e),'contract_digest':c['digest']});raise
    except BaseException as e:
        common.write_json(run/'PIPELINE_STATE.json',{'status':'FAILED','error':str(e),'contract_digest':c['digest']});raise
    finally:ledger.save()
