"""One bounded IO repair lineage; preserve failed runs and replay charges."""
from pathlib import Path
import argparse
import copy
import json
import os
import shutil
import sys
import time
import traceback
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research import relative_geometry_aligned_20261018 as aligned
g=aligned.g
PARENT=aligned.RUN
FIRST=aligned.PARENT
RUN=ROOT/'runs/relative_geometry_io_recovery_20261018'
PLAN=ROOT/'plans/20261018_relative_geometry_io_recovery'
ORIGINAL_APPEND=g.runtime.append
ORIGINAL_STORAGE=g.runtime.require_storage
MATCHES=[]
OLD_ROWS={}
FIRST_FAILURE=None
IO_EVENTS=[]


def replace(source,target):
    """Same8-attempt PermissionError-only policy as common.atomic_replace."""
    started=time.monotonic()
    for attempt in range(1,9):
        try:
            os.replace(source,target)
            if attempt>1:IO_EVENTS.append(dict(target=Path(target).name,attempts=attempt,status='RECOVERED_PERMISSION_SHARING_ERROR',elapsed_s=time.monotonic()-started))
            return
        except PermissionError as error:
            if attempt==8:
                IO_EVENTS.append(dict(target=Path(target).name,attempts=attempt,status='PERMANENT_OR_EXHAUSTED',elapsed_s=time.monotonic()-started,error=str(error)))
                raise
            time.sleep(min(.05*2**(attempt-1),.5))


def atomic(path,value):
    """Unique same-directory temporary plus existing bounded Windows retries."""
    global FIRST_FAILURE
    prior=sys.exc_info()
    if prior[1] is not None and not isinstance(prior[1],g.runtime.common_pause) and FIRST_FAILURE is None:
        FIRST_FAILURE=(prior[1],''.join(traceback.format_exception(*prior)))
    try:
        path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
        temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        with temp.open('x',encoding='utf8') as stream:
            json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        replace(temp,path)
    except BaseException as error:
        if FIRST_FAILURE is None:FIRST_FAILURE=(error,traceback.format_exc())
        if prior[1] is not None:
            IO_EVENTS.append(dict(target=Path(path).name,status='SECONDARY_CLEANUP_FAILURE',error=str(error)))
            return
        raise


def storage(roots,cap,floor,reserved_temp_peak,**kwargs):
    return ORIGINAL_STORAGE(list(dict.fromkeys([FIRST,PARENT,*map(Path,roots)])),cap,floor,reserved_temp_peak,**kwargs)


def save(path,payload):
    import torch
    storage([RUN],2*1024**3,1024**3,16*1024**2)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('xb') as stream:torch.save(payload,stream);stream.flush();os.fsync(stream.fileno())
    restored=torch.load(temp,map_location='cpu',weights_only=False)
    if g.runtime.smoke.recursive_hash(restored)!=g.runtime.smoke.recursive_hash(payload):raise ValueError('Complete IOrepair checkpoint readback differs')
    del restored;replace(temp,path)
    atomic(path.with_suffix('.json'),dict(step=payload['step'],sha256=g.runtime.data.sha(path)))
    if path.name=='control_6101_step2000.pt' and len(MATCHES)==497:
        atomic(RUN/'RECOVERY_QUALIFICATION.json',dict(status='PASS_EXACT_REPLAY_AND_COMPLETE2000_CHECKPOINT',
               historical_rows_matched=497,matched_steps=[1501,1997],qualification_updates=[1501,2000],
               qualification_updates_are_in_remaining_fixed1500=True,checkpoint_sha256=g.runtime.data.sha(path),
               original1998_UNKNOWN_preserved=True,no_stepwise_weight_hash_claim=True))


def prepare():
    import torch
    start=time.monotonic()
    if (PLAN/'CONTRACT.json').exists() or (RUN/'BUDGET.json').exists():raise FileExistsError('Preserve existing IOrepair package')
    old=g.read(aligned.PLAN/'CONTRACT.json');budget=g.read(PARENT/'BUDGET.json')
    if g.common.owner_alive(PARENT) or budget['status']!='INCOMPLETE' or budget['actual']['updates']!=1998:
        raise ValueError('Parent failed boundary differs')
    if budget['pending']['key']!='control_6101|1998':raise ValueError('Original UNKNOWN boundary differs')
    path=PARENT/'control_6101_step1500.pt';receipt=g.read(path.with_suffix('.json'))
    if g.runtime.data.sha(path)!=receipt['sha256']:raise ValueError('Parent1500 complete checkpoint changed')
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload['step']!=1500 or payload['contract_digest']!=old['contract_sha256']:raise ValueError('Parent checkpoint scope differs')
    rows=[json.loads(v) for v in (PARENT/'control_6101_TRAINING.jsonl').read_text(encoding='utf8').splitlines()]
    if [v['step'] for v in rows]!=list(range(1,1998)):raise ValueError('Complete1997saved trace required')
    c=copy.deepcopy(old);c.pop('contract_sha256');sources=dict(c['source_manifest'])
    dispatcher=str(ROOT/'scripts/run.ps1');g.verify_sources({p:h for p,h in sources.items() if p!=dispatcher})
    sources[dispatcher]=g.runtime.data.sha(ROOT/'scripts/run.ps1')
    for p in (Path(__file__),PARENT/'BUDGET.json',PARENT/'heartbeat.json',PARENT/'STATUS.json.tmp',
              PARENT/'CACHE_IDENTITY_CHECK.json',path,path.with_suffix('.json'),PARENT/'control_6101_TRAINING.jsonl',
              g.REPORT/'IO_REPAIR_CPU_ACCEPTANCE.json'):
        sources[str(p)]=g.runtime.data.sha(p)
    c.update(schema='relative-geometry-single-IO-repair-v1',source_manifest=sources,
             failed_parent_contract=old['contract_sha256'],parent_unknown_preserved=budget['pending'],
             io_repair='unique same-directory temp; existing bounded common.atomic_replace; no input/model/numerical flag change',
             replay=dict(logical_step=1500,compare_steps=[1501,1997],fields=['loss','gradient_norm'],exact=True,no_auto_retry=True))
    c['counter_caps'].update(updates=12498,train_windows=799872);c['contract_sha256']=g.runtime.digest(c)
    PLAN.mkdir(exist_ok=True,parents=True);atomic(PLAN/'CONTRACT.json',c);RUN.mkdir(exist_ok=True)
    payload['parent_contract_digest']=payload['contract_digest'];payload['contract_digest']=c['contract_sha256']
    target=RUN/'control_6101_paused.pt';save(target,payload)
    files={}
    for p in PARENT.glob('coordinates_*.npz'):
        target=RUN/p.name;shutil.copyfile(p,target)
        if g.runtime.data.sha(target)!=g.runtime.data.sha(p):raise ValueError('Reused coordinate cache differs')
        files[str(target)]=g.runtime.data.sha(target)
    if len(files)!=4:raise ValueError('Four existing coordinate caches required; no new forwards')
    cache=g.read(PARENT/'CACHE_IDENTITY_CHECK.json');cache['files_sha256']=files;cache['reused_without_new_forward']=True
    atomic(RUN/'CACHE_IDENTITY_CHECK.json',cache)
    state=copy.deepcopy(budget);state.update(contract_digest=c['contract_sha256'],pending=None,session_open=None,
          status='PAUSED',completed_steps={'control_6101':1500,'geometry_6101':0,'control_6102':0,'geometry_6102':0},
          migrated_technical_pause_not_clean_parent_resume=True,parent_unknown_preserved=budget['pending'])
    state['spent_s']['preparation']+=g.read(g.REPORT/'IO_REPAIR_CPU_ACCEPTANCE.json')['measured_wall_s']+time.monotonic()-start
    atomic(RUN/'BUDGET.json',state)
    atomic(RUN/'LINEAGE_RECEIPT.json',dict(parent_run=str(PARENT),parent_checkpoint_sha256=receipt['sha256'],
          imported_logical_step=1500,original_unknown_retained=True,new_forward_calls=0,
          repeated_committed_updates=497,old_unknown_attempts=1,no_method_or_root_change=True))
    print(json.dumps(dict(status='SINGLE_IO_REPAIR_PREPARED',contract_digest=c['contract_sha256'])))


class Server(aligned.AlignedServer):
    def __init__(self,*args,**kwargs):
        import torch
        super().__init__(*args,**kwargs)
        actual=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                    cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                    float32_matmul_precision=torch.get_float32_matmul_precision(),tensor_dtype='float32',
                    qualification='reuses exact accepted4trainwindows; novalidationRGBonlinecheck')
        if actual['cudnn_allow_tf32'] is not True or actual['matmul_allow_tf32'] is not False:raise ValueError('Sourceprecision drift')
        atomic(RUN/f'ACTUAL_RUNTIME_FLAGS_{args[2]}.json',actual)


def append(path,value):
    if Path(path).name=='control_6101_TRAINING.jsonl' and 1501<=value['step']<=1997:
        old=OLD_ROWS[value['step']]
        if any(value[field]!=old[field] for field in ('loss','gradient_norm')):
            raise ValueError(f'Exact saved head replay differs at{value["step"]}; no tolerance relaxation')
        MATCHES.append(value['step'])
    ORIGINAL_APPEND(path,value)


def run():
    g.RUN=RUN;g.PLAN=PLAN;g.atomic=atomic;g.save=save;g.runtime.atomic=atomic;g.runtime.require_storage=storage
    g.assets.VerifiedServer=Server;g.runtime.append=append
    OLD_ROWS.update({v['step']:v for v in (json.loads(x) for x in (PARENT/'control_6101_TRAINING.jsonl').read_text(encoding='utf8').splitlines())})
    try:
        g.run(resume=True)
        atomic(RUN/'IO_RETRY_EVENTS.json',dict(events=IO_EVENTS,policy='8PermissionError-only attempts, bounded.05/.1/.2/.4/.5s delays; othererrorsnotretried'))
    except BaseException as error:
        primary,trace=FIRST_FAILURE if FIRST_FAILURE else (error,traceback.format_exc())
        try:atomic(RUN/'FAILURE_DETAIL.json',dict(error_type=type(primary).__name__,error=str(primary),traceback=trace,secondary=str(error) if error is not primary else None,io_events=IO_EVENTS,no_automatic_retry=True))
        finally:raise primary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','status','monitor','pause']);args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='run':run()
    elif args.command=='pause':atomic(RUN/'STOP',dict(source='explicit IOlineageoperator pause',utc=g.common.now_utc()))
    else:g.runtime.RUN=RUN;g.runtime.status(watch=args.command=='monitor')
