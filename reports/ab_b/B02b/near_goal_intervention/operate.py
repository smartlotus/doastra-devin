"""Operate a fixed six-suffix same-state intervention."""
import argparse
from datetime import datetime,timedelta,timezone
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'near_goal_state_qualification'))
import operate_state as parent

ROOT,base=parent.ROOT,parent.base
WORK=parent.prior.COMMON/'near_goal_intervention_001'
REF='lotus30/doastra-ab-b-neargoal-block-20261116-001'


def require(ok,message):
    if not ok:
        raise ValueError(message)


def programs():
    return parent.programs()|{'near_goal_intervention.py':(HERE/'worker.py').read_text(encoding='utf-8')}


def pins():
    return {name:sha256(text.encode()).hexdigest() for name,text in (programs()|parent.prior.fit.sources()).items()}


def wrapper():
    code=parent.wrapper()
    old="run_module('ab_b.near_goal_worker'"
    require(code.count(old)==1,'qualification wrapper changed')
    return code.replace(old,"run_module('ab_b.near_goal_intervention'")


def inputs():
    prior=parent.load();directory=parent.WORK/'shard_01'
    audit=base.read(parent.HERE/'QUALIFICATION_AUDIT_001.json')
    accepted=base.read(directory/'ARCHIVE_ACCEPTANCE.json')
    compact_path=directory/'drive_relay/AB_B_B02A_RESULT.json'
    compact=base.read(compact_path)
    require(audit['status']=='NEAR_GOAL_REPLAY_RESTORE_AND_QUERY_VERIFIED'
            and audit['contract_id']==accepted['contract_id']==compact['contract_id']==prior['contract_id']
            and audit['compute']==accepted['compute'] and audit['archive']==accepted['uploaded']
            and audit['compact']==accepted['compact_result']==base.proof(compact_path)
            and accepted['provider_readback']=='FULL_BYTE_SHA256_PASS'
            and compact['status']=='NEAR_GOAL_STATE_QUALIFICATION_PASS','qualified original states and archive required')
    selected=[]
    for case,row in zip(prior['cases'],compact['cases'],strict=True):
        require(case['id']==row['id'] and case['cut_control']==row['cut_control'],'cut roster differs')
        selected.append(dict(case,snapshot=row['snapshot'],queries=row['queries'],
                             snapshot_binding=dict(contract_id=prior['contract_id'],case=case['id'],source=case['source']['compute'])))
    return prior,accepted,selected


def freeze():
    parent.prior.fit.admitted()
    require(not WORK.exists(),'preserve original intervention identity')
    prior,accepted,selected=inputs()
    unused=('contract_id','capacity_revision','previous_closed_attempt','evaluation_roots',
            'forbidden_reset_sha256','forbidden_reset_seeds','source_registry','expected_paired_roots')
    spec={k:v for k,v in prior.items() if k not in unused}
    limits=dict(controls=5172,physics_steps=258600,teacher_queries=0,teacher_nfe=0,
                fte_queries=879,native_policy_queries=867,resets=0,optimizer_updates=0,restores=6)
    review=base.read(HERE/'VERIFICATION_001.json')
    require(review['status']=='SIBLING_BLOCK_SOURCE_CHECKS_PASS' and review['source_hashes']==pins(),
            'local intervention verification required')
    spec.update(schema='ab-b-near-goal-sibling-block-v1',mode='formal',compiled_utc=datetime.now(timezone.utc).isoformat(),
        cloud_ref=REF,programs_sha256=pins(),wrapper_sha256=sha256(wrapper().encode()).hexdigest(),
        plan=base.proof(HERE/'PLAN_001.md'),verification=base.proof(HERE/'VERIFICATION_001.json'),
        cases=selected,qualified_contract_id=prior['contract_id'],qualification=base.proof(parent.HERE/'QUALIFICATION_AUDIT_001.json'),
        snapshot_archive={k:accepted['uploaded'][k] for k in ('bytes','sha256')},
        kernel_sources=[*prior['kernel_sources'],accepted['compute']['ref']+'/1'],
        limits=limits,shards=[dict(id=1,cloud_ref=REF,endpoint_indexes=[1,3],active_seconds=2100,lease_seconds=2160,
                                  archive_cap_bytes=32*1024**2,limits=limits)],
        decision_rule=dict(required_pairs=3,required_original_suffix_parity=True,
                           positive='LOCAL_SIBLING_BLOCK_EFFECT',negative='CLOSE_ONE_SIBLING_BLOCK_RECIPE'),
        question='Can one sibling H6 block rescue a near-goal failure when both arms hand back to the same original head?',
        timing_projection=dict(max_controls=5172,seconds_per_control=.252754,multiplier=1.25,setup_allowance_seconds=360,
                               projected_active_seconds=1994.05461))
    body=parent.prior.prior.canonical(spec)
    require(len(body)<48*1024,'intervention spec capacity exceeded')
    spec['contract_id']=sha256(body).hexdigest();WORK.mkdir();base.write(WORK/'CONTRACT_FROZEN.json',spec)
    return dict(contract_id=spec['contract_id'],limits=limits,active_seconds=2100)


def load():
    spec=base.read(WORK/'CONTRACT_FROZEN.json')
    require(sha256(parent.prior.prior.canonical({k:v for k,v in spec.items() if k!='contract_id'})).hexdigest()==spec['contract_id']
            and spec['programs_sha256']==pins() and spec['wrapper_sha256']==sha256(wrapper().encode()).hexdigest()
            and spec['plan']==base.proof(HERE/'PLAN_001.md')
            and spec['verification']==base.proof(HERE/'VERIFICATION_001.json'),'frozen intervention source differs')
    return spec


def prepare(spec):
    parent.prior.fit.admitted()
    book,setup,lock,_=parent.prior.prior.runtime_template()
    latest=(datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime=dict(spec,active_shard=1,latest_compute_start_utc=latest,native_lock_function=lock)
    code=("from datetime import datetime, timezone\nimport hashlib,json,subprocess,sys,tempfile\nfrom pathlib import Path\n"
        +'\n'.join(inspect.getsource(fn) for fn in (base.read,base.write,base.proof))+'\n'+wrapper()
        +"\nwith tempfile.TemporaryDirectory(prefix='sibling-block-code-') as temporary:\n"
        +"    source_root=Path(temporary)\n    (source_root/'ab_b').mkdir()\n"
        +f"    for name,text in {(setup|parent.prior.fit.sources())!r}.items():\n"
        +"        (source_root/name).write_text(text,encoding='utf-8')\n"
        +f"    for name,text in {programs()!r}.items():\n"
        +"        (source_root/'ab_b'/name).write_text(text,encoding='utf-8')\n"
        +"    sys.path.insert(0,str(source_root))\n"+f"    cloud_job({runtime!r})\n")
    compile(code,'sibling-block-notebook','exec')
    target=WORK/'shard_01';target.mkdir();notebook=target/'notebook.ipynb'
    base.write(notebook,dict(nbformat=4,nbformat_minor=5,metadata=book['metadata'],
        cells=[dict(cell_type='code',id='same-state-sibling-block',execution_count=None,outputs=[],metadata={},source=code.splitlines(True))]))
    value=dict(contract_id=spec['contract_id'],shard=1,ref=REF,notebook=base.proof(notebook),
               sources=spec['sources'],kernel_sources=spec['kernel_sources'],latest_compute_start_utc=latest,automatic_replay=False)
    base.write(target/'SHARD_PREPARED.json',value);return value


def operation(name):
    parent.prior.prior.configure();base.transport.B02A=WORK.relative_to(ROOT)
    if name=='freeze':return freeze()
    spec=load()
    if name=='prepare':return prepare(spec)
    if name=='bind-relay':return base.transport.bind_relay(ROOT,spec,WORK,'e74fae5602e6261253e4d8cd6471a60b20ebe5e9')
    target=WORK/'shard_01'
    with base.transport.relay_module(ROOT).writer(WORK/'control_shard_01'):
        if name=='submit':return parent.prior.submit(WORK,spec,1)
        if name=='publish':return base.transport.publish_shard(ROOT,spec,1,target,True)
        if (target/'ARCHIVE_ACCEPTANCE.json').exists():return base.read(target/'ARCHIVE_ACCEPTANCE.json')
        if (target/'drive_relay/TRANSFER_ATTEMPT.json').exists():return base.transport.observe_shard(ROOT,spec,1,target)
        sys.path.insert(0,str(HERE.parent));import watch_formal
        return watch_formal.read_once(target)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name',choices=('freeze','prepare','bind-relay','submit','publish','observe'))
    try:print(json.dumps(operation(cli.parse_args().name),indent=2))
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__,safe_detail=str(error) if isinstance(error,(ValueError,RuntimeError)) else None)))
        raise SystemExit(1) from None
