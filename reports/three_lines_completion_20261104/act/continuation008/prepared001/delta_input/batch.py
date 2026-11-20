"""Finite prefix adapter; original RecoveryLedger/core/evaluator remain unchanged."""
import json
from pathlib import Path
import time

FIRST='2036103204/home/96_7101'
MAX_EPISODES=4

def validate_admission(payload):
    from frontier import checked
    for name,ref in payload['runtime_sources'].items():checked(Path(__file__).parent,dict(path=name,**ref))
    a=payload.get('formal_admission')
    if not isinstance(a,dict) or a.get('status') not in ('ROOT_FROZEN_NATIVE_BATCH027',):
        raise ValueError('Draft is not formal dispatch admission')
    if (a.get('qualification005_accepted') is not True or not isinstance(a.get('qualification005_acceptance_sha256'),str)
            or len(a['qualification005_acceptance_sha256'])!=64
            or a.get('notebook_uuid')!=payload['notebook_uuid']
            or a.get('source_packet_sha256')!=payload['source_packet']['sha256']
            or a.get('provider_seconds')!=2400 or a.get('original_unknown_replay') is not False
            or a.get('original_scope_reopened') is not False):
        raise ValueError('Root source/005/finite-budget/no-replay acceptance required')
    if a.get('frontier_sha256')!=payload['frontier']['sha256'] or a.get('frontier_acceptance_sha256')!=payload['frontier_acceptance']['sha256']:
        raise ValueError('Root admission must bind exact frontier and acceptance')
    n=a.get('episodes');bound=a.get('whole_case_wall_seconds')
    if type(n) is not int or not 1<=n<=MAX_EPISODES:
        raise ValueError('Exact prefix length1..8 required')
    if a['status']=='ROOT_FROZEN_NATIVE_BATCH027' and (type(bound) not in (int,float) or not 0<bound<=1800):
        raise ValueError('Formal needs an evidence-based finite whole-case reserve')
    from native import STATUS
    if a.get('persistence_status')!=STATUS or (type(a.get('known_qualification_query_spend')) is not int or a['known_qualification_query_spend']<56):
        raise ValueError('Explicit native revision and cumulative qualification spend required')
    if n*bound+180>=2210:raise ValueError('Selected finite prefix exceeds whole-case admission reserve')
    return a

def scope_and_units(root,payload,*,boot_file='/proc/sys/kernel/random/boot_id'):
    from research.pusht_formal_eval_20261024.ledger import read,digest
    from research.act_continuation_20261027.recovery351.evidence import Evidence,ELIGIBLE
    from research.act_continuation_20261027.recovery351.adapter import validate_scope
    admission=validate_admission(payload);plan=read(Path(root)/'DEPLOYMENT003.json')
    evidence=Evidence(root,plan['inheritance']) # Full original raw evidence, not a summary shortcut.
    from frontier import load
    verified,prior_costs,frontier=load(payload['input'],payload['frontier'],payload['frontier_acceptance'],evidence.value['contract'],ELIGIBLE,payload['source_packet']['sha256'],plan['source'])
    if admission['known_qualification_query_spend']!=frontier['qualification_queries_before_next_deployment']:raise ValueError('Cumulative qualification must match exact accepted parent')
    selected=ELIGIBLE[len(verified):len(verified)+admission['episodes']]
    if len(selected)!=admission['episodes']:raise ValueError('Remaining exact prefix smaller than requested batch')
    deployment=dict(notebook_uuid=payload['notebook_uuid'],
        boot_id=Path(boot_file).read_text().strip())
    scope=dict(native_persistence_revision=dict(schema='ACT027_NATIVE_OUTPUT_V1',qualification_queries_before=admission['known_qualification_query_spend'],qualification_query_cap=4,provider_output_verified=False),status='FROZEN_RECOVERY351',cpu_only=False,
        authorization_ref='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
        continuation_id='act384-suffix-cli-formal001-'+payload['notebook_uuid'],
        inheritance=plan['inheritance'],closure=plan['closure'],source=plan['source'],
        original_contract_sha256=digest(evidence.value['contract']),
        original_decision_sha256=digest(evidence.value['decision']),
        unknown=evidence.value['unknown'],eligible=evidence.value['eligible'],denominator=384,
        historical_costs=evidence.value['historical_costs'],
        qualification=dict(policy='NEW_DEPLOYMENT_FOUR_QUERY_ORIGINAL_FIXTURE',already_spent_queries=12,
            new_query_cap=4,native_fixture_seconds=180),
        budget=dict(wall_seconds=2390,controls=prior_costs['controls']+len(selected)*1000,
            physics_steps=prior_costs['physics_steps']+len(selected)*50000,neural_queries=prior_costs['neural_queries']+len(selected)*167),
        old_run_reopened=False,confirmatory_statistics_allowed=False,
        deployment_identity=deployment,started_wall=payload['started_wall'],
        formal_batch=dict(selected=selected,root_admission=admission,frontier=payload['frontier'],
            frontier_acceptance=payload['frontier_acceptance'],previous_committed=list(verified),
            prior_spent=prior_costs,new_budget=dict(controls=len(selected)*1000,physics_steps=len(selected)*50000,neural_queries=len(selected)*167)))
    validate_scope(scope,evidence)
    return scope,evidence,selected

def permitted_generations(scope,contract,decision,selected):
    from research.pusht_formal_eval_20261024.ledger import digest
    generations=['eval384_'+digest([digest(contract),unit,kind])
        for unit in selected for kind in ('OPEN','RESULT')]
    generations.append('eval384-qualification-'+digest([contract,decision,
        scope['continuation_id'],scope['deployment_identity']]))
    generations.append('act-cli-formal001-terminal-'+digest(scope))
    return sorted(generations)

def bounded_factory(factory,selected):
    def create(folder,contract):
        ledger=factory(folder,contract) # Retain all original admission/source/evidence checks.
        remaining=[u for u in ledger.units if ledger.state(u)=='NOT_RUN']
        if remaining[:len(selected)]!=selected:raise ValueError('Exact next uncommitted batch prefix required')
        original_next=ledger.next_unit
        def next_unit():
            unit=original_next() # Includes full351 UNKNOWN refusal.
            return unit if unit is None or unit['id'] in selected else None
        ledger.next_unit=next_unit
        return ledger
    return create

def run(payload):
    if validate_admission(payload)['status']!='ROOT_FROZEN_NATIVE_BATCH027':raise ValueError('Probe cannot dispatch formal worker')
    import sys
    root=Path(payload['root']);sys.path.insert(0,str(root))
    from research.pusht_formal_eval_20261024.ledger import read,digest,durable_new
    from core_native import execute,StopBeforeUnit
    from research.pusht_formal_act_20261024.portable_unit.provider_persistence import Publisher,archive_files
    scope,evidence,selected=scope_and_units(root,payload)
    out=Path(payload['output']);durable_new(out/'FORMAL_SCOPE.json',scope)
    from research.act_continuation_20261027.recovery351.adapter import preload
    from frontier import load,install
    from research.act_continuation_20261027.recovery351.evidence import ELIGIBLE
    verified,_,_=load(payload['input'],payload['frontier'],payload['frontier_acceptance'],evidence.value['contract'],ELIGIBLE,payload['source_packet']['sha256'],scope['source'])
    install(root/'formal_work/evaluation',verified)
    from native import install_preload
    install_preload()
    import core_native
    from research.act_continuation_20261027.recovery351 import adapter
    core_native.preload=adapter.preload
    from research.act_continuation_20261027.recovery351.adapter import preload
    preload(root,scope,root/'formal_work/evaluation',runtime=dict(deployment_identity=scope['deployment_identity'],actual_notebook_uuid=payload['notebook_uuid']))
    import torch
    device=torch.cuda.get_device_name(0)
    if 'T4' not in device:raise ValueError('Actual T4 required')
    durable_new(out/'ACTUAL_DEVICE.json',dict(device=device,precision='fp32'))
    cfg=read(root/'CONFIG.json');training=read(root/cfg['training']['path'])
    class Hooks:
        cpu_only=False
        def before(self,unit):
            reserve=payload['formal_admission']['whole_case_wall_seconds'] if 'id' in unit else 180
            if ((root/'STOP').exists() or time.time()+reserve>=payload['started_wall']+2210):
                raise StopBeforeUnit()
        def setup(self,root,output):
            from research.act_eval_suffix_20261024.evaluate import event_writer
            self.event,self.counts=event_writer(out/'MODEL_LOAD_EVENTS.jsonl',{'model_load_entered':4})
        def load(self,name):
            from research.pusht_formal_eval_20261024.models import load
            return load(root,cfg['models'][name],training,name,self.event)
        def qualify(self,root,contract,decision,output,models,scope):
            from native import qualify
            return qualify(root,contract,decision,output,models,scope)
        def evaluate(self,contract,folder,models,factory,before):
            from evaluate_native import evaluate
            from research.act_time_20261021.formal_native import Native
            from native import EpisodePublisher
            episodes=EpisodePublisher(factory(folder,contract))
            began=time.time();monotonic=time.monotonic()
            result=evaluate(contract,folder,models,lambda event:Native(root/cfg['native_manifest']['path'],event),
                episodes.publish_unit,episodes.publish_open,before_unit=before,
                ledger_factory=bounded_factory(factory,selected))
            durable_new(out/'BATCH_TIMING.json',dict(started_wall=began,ended_wall=time.time(),
                elapsed_seconds=time.monotonic()-monotonic,selected=selected,includes_local_fsync=True,
                note='Batch elapsed including native local fsync; external publication pending'))
            return result
    work=root/'formal_work';error=None
    try:
        return execute(root,scope,work,Hooks(),runtime=dict(
            deployment_identity=scope['deployment_identity'],actual_notebook_uuid=payload['notebook_uuid']))
    except BaseException as exc:
        error=type(exc).__name__;raise
    finally:
        # Preserve original COMMIT bytes and UNKNOWN/error journals externally too.
        # Failed publication remains uncertain; never retry it automatically.
        prior={digest(unit) for unit in scope['formal_batch']['previous_committed']}
        files={'work/'+p.relative_to(work).as_posix():p for p in work.rglob('*') if p.is_file()
            and not (p.relative_to(work).parts[:2]==('evaluation','episodes') and p.relative_to(work).parts[2] in prior)}
        files['FORMAL_SCOPE.json']=out/'FORMAL_SCOPE.json'
        if (out/'BATCH_TIMING.json').exists():files['BATCH_TIMING.json']=out/'BATCH_TIMING.json'
        archive=archive_files(out/'FORMAL_TERMINAL.tar',files)
        from native import STATUS,proof,save
        save(out/'NATIVE_TERMINAL.json',dict(status=STATUS,provider_output_verified=False,archive=proof(archive,'TERMINAL',None),error_type=error))
