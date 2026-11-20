"""Operate the finite archived-state qualification through the private native route."""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'matched_recovery_fit_cpu'))
import operate_native as prior

ROOT,base=prior.ROOT,prior.base
WORK_FIRST=prior.COMMON/'near_goal_state_qualification_001'
WORK_SECOND=prior.COMMON/'near_goal_state_qualification_002'
WORK=WORK_SECOND
REF='lotus30/doastra-ab-b-neargoal-qual-20261116-002'


def revision_path(stem):
    return HERE/(stem+('_001.json' if WORK==WORK_FIRST else '_002.json'))


def require(ok,message):
    if not ok:
        raise ValueError(message)


def programs():
    sources=prior.programs('formal')
    worker=(HERE/'worker.py').read_text(encoding='utf-8')
    if WORK==WORK_SECOND:
        before='max_bytes=2*1024**2'
        require(worker.count(before)==1,'original snapshot capacity guard changed')
        worker=worker.replace(before,'max_bytes=8*1024**2')
    sources['near_goal_worker.py']=worker
    return sources


def pins():
    return {name:sha256(code.encode()).hexdigest() for name,code in
            (programs()|prior.fit.sources()).items()}


def wrapper():
    code=prior.wrapper()
    old="run_module('ab_b.matched_native_worker'"
    require(code.count(old)==1,'qualified native wrapper changed')
    return code.replace(old,"run_module('ab_b.near_goal_worker'")


def cases(spec):
    matrix_path=prior.HERE/'NATIVE_MATRIX_001.json'
    matrix=base.read(matrix_path)
    phase_path=prior.HERE/'POSE_PHASE_AUDIT_001.json'
    phase=base.read(phase_path)
    require(matrix['contract_id']==phase['contract_id']==spec['contract_id']
            and matrix['valid_cells']==32 and matrix['status']=='NO_TWO_SEED_MATCHED_RECOVERY_GAIN'
            and phase['status']=='POSE_PHASES_RECONCILED_32' and phase['matrix']==base.proof(matrix_path),
            'original closed matrix and phase readout required')
    chosen=[row for row in phase['cases'] if row['phase']=='both_separate']
    chosen.sort(key=lambda row:row['root_id'])
    require([(row['root_id'],row['endpoint_id'],6*(row['first_position_step']//6)) for row in chosen]==[
        ('mr-r06','RECOVERY_954111002',126),('mr-r07','RECOVERY_954111001',132),
        ('mr-r08','RECOVERY_954111001',156)],'all separate-threshold failures required')
    output=[]
    for row in chosen:
        endpoint_index=next(i for i,e in enumerate(spec['endpoints']) if f"{e['arm']}_{e['seed']}"==row['endpoint_id'])
        endpoint=spec['endpoints'][endpoint_index]
        sibling_index=next(i for i,e in enumerate(spec['endpoints']) if e['arm']=='RECOVERY' and e['seed']!=endpoint['seed'])
        stage=next(s for s in spec['shards'] if s['endpoint_indexes']==[endpoint_index])
        path=prior.FORMAL/f"shard_{stage['id']:02d}"
        audit_path=path/'NATIVE_AUDIT.json'
        audit=base.read(audit_path)
        accepted=base.read(path/'ARCHIVE_ACCEPTANCE.json')
        compact=base.read(path/'drive_relay/AB_B_B02A_RESULT.json')
        require(audit['contract_id']==accepted['contract_id']==compact['contract_id']==spec['contract_id']
                and audit['status']=='MATCHED_NATIVE_SHARD_VERIFIED' and audit['compute']==accepted['compute']
                and audit['archive']==accepted['uploaded'] and audit['compact']==accepted['compact_result']
                ==base.proof(path/'drive_relay/AB_B_B02A_RESULT.json'),'original native archive required')
        case=next(x for x in audit['rows'] if x['evaluation_root_id']==row['root_id'])
        require(case['status']=='TIMEOUT' and case['first_position_threshold_step']==row['first_position_step'],
                'actual timeout selection differs')
        stem=row['endpoint_id']+'__'+row['root_id']+'_fte6_TRACE.jsonl.gz'
        trace=next(item for item in compact['archive']['members'] if item['path']==stem)
        # The compressed stream and its raw identity were already checked by the native audit.
        # Source query and every prefix field will be checked directly by the cloud replay.
        output.append(dict(id=row['root_id'],reset_seed=next(
            x['reset_seed'] for x in spec['evaluation_roots'] if x['id']==row['root_id']),
            physical_root_sha256=case['physical_root_sha256'],
            cut_control=6*(row['first_position_step']//6),
            failing_endpoint=endpoint_index,sibling_endpoint=sibling_index,
            source=dict(compute=accepted['compute'],archive={k:compact['archive'][k] for k in ('bytes','sha256')},
                        trace=trace,source_audit=base.proof(audit_path))))
    return output


def bind_raw_trace_pins(selected):
    witness=base.read(HERE/'SOURCE_TRACE_PINS_001.json')
    require(witness['status']=='SOURCE_TRACE_PINS_VERIFIED' and len(witness['rows'])==3,
            'bounded original raw trace pins required')
    for case,row in zip(selected,witness['rows'],strict=True):
        require(case==row['case'],'source trace selection differs')
        case['source']['raw_trace']=row['raw_trace']
    return selected


def freeze():
    prior.fit.admitted()
    require(not WORK.exists(),'preserve existing qualification identity')
    spec=dict(prior.load(prior.FORMAL))
    selected=bind_raw_trace_pins(cases(spec))
    limits=dict(controls=414,physics_steps=20700,teacher_queries=0,teacher_nfe=0,
                fte_queries=12,native_policy_queries=6,resets=3,optimizer_updates=0,restores=3)
    sources=programs()
    for name,code in sources.items():compile(code,name,'exec')
    verification_path=revision_path('VERIFICATION')
    verification=base.read(verification_path)
    require(verification['status']=='NEAR_GOAL_SOURCE_AND_COMPARISON_CHECKS_PASS'
            and verification['source_hashes']==pins(),'local source verification required')
    spec.update(schema='ab-b-near-goal-state-qualification-v1',mode='qualification',cloud_ref=REF,
        compiled_utc=datetime.now(timezone.utc).isoformat(),plan=base.proof(HERE/'PLAN_001.md'),
        source_trace_pins=base.proof(HERE/'SOURCE_TRACE_PINS_001.json'),
        verification=base.proof(verification_path),cases=selected,
        programs_sha256=pins(),wrapper_sha256=sha256(wrapper().encode()).hexdigest(),
        limits=limits,shards=[dict(id=1,cloud_ref=REF,endpoint_indexes=[1,3],
                                  active_seconds=600,lease_seconds=660,
                                  archive_cap_bytes=(12 if WORK==WORK_FIRST else 32)*1024**2,limits=limits)],
        kernel_sources=list(dict.fromkeys(spec['kernel_sources']+[row['source']['compute']['ref']+'/1' for row in selected])),
        authority_basis='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; independent exact state qualification',
        question='Can all three near-goal failure boundaries be reconstructed, restored and queried with exact original-head output?',
        scalar_tolerances=dict(dxy_abs_m=1e-12,yaw_abs_deg=1e-10),
        decision_rule=dict(pass_status='NEAR_GOAL_STATE_QUALIFICATION_PASS',required_cases=3,
                           source_replay='exact observation/integration/action/clock/verdict',
                           original_head='bitwise original H6 proposal',otherwise='STOP_AND_PRESERVE_MISMATCH'))
    if WORK==WORK_SECOND:
        path=HERE/'FAILURE_CLOSEOUT_001.json'
        previous=base.read(path)
        require(previous['status']=='SNAPSHOT_CAPACITY_FAILURE_ARCHIVED_AND_PREFIX_VERIFIED'
                and previous['compute']['kernel_id']==145304394
                and previous['counts']['controls']==126 and previous['restores']==0
                and previous['prior_same_codec_snapshot_maximum_bytes']<8*1024**2,
                'preserve and reconcile first snapshot-capacity failure')
        spec.update(previous_closed_attempt=base.proof(path),capacity_revision=base.proof(HERE/'CAPACITY_REVISION_002.json'))
    spec.pop('contract_id')
    body=prior.prior.canonical(spec)
    require(len(body)<48*1024,'relay contract capacity exceeded')
    spec['contract_id']=sha256(body).hexdigest()
    WORK.mkdir();base.write(WORK/'CONTRACT_FROZEN.json',spec)
    return dict(contract_id=spec['contract_id'],limits=limits)


def load():
    spec=base.read(WORK/'CONTRACT_FROZEN.json')
    require(sha256(prior.prior.canonical({k:v for k,v in spec.items() if k!='contract_id'})).hexdigest()==spec['contract_id']
            and spec['programs_sha256']==pins() and spec['wrapper_sha256']==sha256(wrapper().encode()).hexdigest()
            and spec['plan']==base.proof(HERE/'PLAN_001.md')
            and spec['verification']==base.proof(revision_path('VERIFICATION'))
            and spec['source_trace_pins']==base.proof(HERE/'SOURCE_TRACE_PINS_001.json'),'frozen qualification source differs')
    return spec


def prepare(spec):
    prior.fit.admitted()
    book,setup,lock,_=prior.prior.runtime_template()
    latest=(datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime=dict(spec,active_shard=1,latest_compute_start_utc=latest,native_lock_function=lock)
    code=("from datetime import datetime, timezone\nimport hashlib,json,subprocess,sys,tempfile\nfrom pathlib import Path\n"
          +'\n'.join(inspect.getsource(fn) for fn in (base.read,base.write,base.proof))+'\n'
          +wrapper()+"\nwith tempfile.TemporaryDirectory(prefix='near-goal-code-') as temporary:\n"
          +"    source_root=Path(temporary)\n    (source_root/'ab_b').mkdir()\n"
          +f"    for name,text in {(setup|prior.fit.sources())!r}.items():\n"
          +"        (source_root/name).write_text(text,encoding='utf-8')\n"
          +f"    for name,text in {programs()!r}.items():\n"
          +"        (source_root/'ab_b'/name).write_text(text,encoding='utf-8')\n"
          +"    sys.path.insert(0,str(source_root))\n"+f"    cloud_job({runtime!r})\n")
    compile(code,'near-goal-qualification','exec')
    target=WORK/'shard_01';target.mkdir()
    notebook=target/'notebook.ipynb'
    base.write(notebook,dict(nbformat=4,nbformat_minor=5,metadata=book['metadata'],
        cells=[dict(cell_type='code',id='near-goal-state',execution_count=None,outputs=[],metadata={},source=code.splitlines(True))]))
    prepared=dict(contract_id=spec['contract_id'],shard=1,ref=REF,notebook=base.proof(notebook),
                  sources=spec['sources'],kernel_sources=spec['kernel_sources'],
                  latest_compute_start_utc=latest,automatic_replay=False)
    base.write(target/'SHARD_PREPARED.json',prepared)
    return prepared


def operation(name):
    prior.prior.configure();base.transport.B02A=WORK.relative_to(ROOT)
    if name=='freeze':return freeze()
    spec=load()
    if name=='prepare':return prepare(spec)
    if name=='bind-relay':return base.transport.bind_relay(ROOT,spec,WORK,'e74fae5602e6261253e4d8cd6471a60b20ebe5e9')
    target=WORK/'shard_01'
    with base.transport.relay_module(ROOT).writer(WORK/'control_shard_01'):
        if name=='submit':return prior.submit(WORK,spec,1)
        if name=='publish':return base.transport.publish_shard(ROOT,spec,1,target,True)
        if (target/'ARCHIVE_ACCEPTANCE.json').exists():return base.read(target/'ARCHIVE_ACCEPTANCE.json')
        if (target/'drive_relay/TRANSFER_ATTEMPT.json').exists():return base.transport.observe_shard(ROOT,spec,1,target)
        sys.path.insert(0,str(HERE.parent))
        import watch_formal
        return watch_formal.read_once(target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('freeze','prepare','bind-relay','submit','publish','observe'))
    p.add_argument('--revision',type=int,choices=(1,2),default=2)
    args=p.parse_args()
    WORK=WORK_FIRST if args.revision==1 else WORK_SECOND
    REF=f'lotus30/doastra-ab-b-neargoal-qual-20261116-{args.revision:03d}'
    try:
        print(json.dumps(operation(args.name),indent=2))
    except Exception as error:
        msg=str(error) if isinstance(error,(ValueError,RuntimeError)) else None
        print(json.dumps(dict(error_type=type(error).__name__,safe_detail=msg)))
        raise SystemExit(1) from None
