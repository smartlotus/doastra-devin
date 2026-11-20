"""Project adapter: immutable closed-stage files only; never writes research state."""
from pathlib import Path
import argparse
import datetime
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
LIB=ROOT/'.agents/skills/evidence-research-workflow/scripts/storage.py'
spec=importlib.util.spec_from_file_location('stage_storage',LIB);storage=importlib.util.module_from_spec(spec);spec.loader.exec_module(storage)
REPORT=ROOT/'reports/artifact_lifecycle_20261018'
STAGES=['.runtime/n6_rehearsal','runs/n8b_replicate_1000u_b10','runs/n8b_replicate_4000u_b10']


def guard(stages):
    import psutil
    for proc in psutil.process_iter(['pid','cmdline']):
        if proc.pid==os.getpid():continue
        try:
            cmd=' '.join(proc.info['cmdline'] or []).replace('\\','/').lower()
            if any(stage.lower() in cmd or stage.split('/')[-1].lower() in cmd for stage in stages):
                raise RuntimeError('Producer/consumer process still names stage: '+str(proc.pid))
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    for stage in stages:
        folder=ROOT/stage
        state=storage.read(folder/'state.json')
        if state.get('active_since') is not None or state.get('children'):
            raise RuntimeError('Stage has active session or children')
        for name in ('owner.json','lock.json'):
            if (folder/name).exists():
                owner=storage.read(folder/name)
                if owner.get('pid') and psutil.pid_exists(owner['pid']):
                    raise RuntimeError('Conservative live owner refusal')


def pinned_inputs_refused(plan):
    paths=set()
    base=ROOT/'plans/20261018_state_robust_visual_control/recovery_v3'
    for name in ('CONTRACT.json','EVALUATION_PROTOCOL.json'):
        if not (base/name).exists():continue
        obj=storage.read(base/name);paths.update(Path(v).resolve() for v in obj.get('source_hashes',{}))
        paths.update(Path(v['path']).resolve() for v in obj.get('assets',{}).values())
    for item in plan['items']:
        for key in ('path','canonical'):
            if (ROOT/item[key]).resolve() in paths:raise ValueError('Candidate is a registered downstream input')


def prepare():
    REPORT.mkdir(exist_ok=True);proofs=[];files=[];stages=[]
    for stage in STAGES:
        folder=ROOT/stage
        if not (folder/'terminal.json').exists() or not (folder/'state.json').exists():continue
        term=storage.read(folder/'terminal.json');state=storage.read(folder/'state.json')
        if term.get('status')!='COMPLETE' or state.get('active_since') is not None or state.get('children'):continue
        stages.append(stage)
        proofs.extend([dict(path=stage+'/terminal.json',sha256=storage.sha(folder/'terminal.json'),expect={'status':'COMPLETE'}),
            dict(path=stage+'/state.json',sha256=storage.sha(folder/'state.json'),expect={'active_since':None,'children':[]})])
        files.extend(folder.glob('*/checkpoints/step_000000/model.safetensors'))
    guard(stages);groups={};inventory=[]
    for p in sorted(files):
        rel=p.relative_to(ROOT).as_posix();h=storage.sha(p);st=p.stat()
        inventory.append(dict(path=rel,bytes=st.st_size,sha256=h,mtime_ns=st.st_mtime_ns,mode=st.st_mode,links=st.st_nlink))
        groups.setdefault(h,[]).append(p)
    items=[]
    for h,paths in groups.items():
        canonical=paths[0]
        for p in paths[1:]:
            if os.path.samefile(canonical,p):continue
            items.append(dict(path=p.relative_to(ROOT).as_posix(),canonical=canonical.relative_to(ROOT).as_posix(),
                bytes=p.stat().st_size,sha256=h,action='hardlink',role='immutable_duplicate'))
    plan=dict(schema='stage-storage-v1',id='closed-initial-checkpoint-dedup-'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S'),
        authority='USER_STAGE_RETENTION_20261018',allowed_roots=stages,closed_stage_proofs=proofs,
        protected_prefixes=['extensions','runs/state_robust_p2_recovery_v3_20261018','runs/smolvla_training_smoke_20261018_v2',
            '.runtime/cuda','.runtime/cache','.git','.ops','plans','reports','papers','webhelp','src','scripts','.agents'],
        max_wall_s=180,free_floor_bytes=2*1024**3,items=items,
        interpretation='Preserve every original file path and byte. Link only exact identical initialization copies in explicitly COMPLETE closed immutable stages; read-only aliases require materialization before future writes.',
        inventory=inventory,engine_sha256=storage.sha(LIB),adapter_sha256=storage.sha(Path(__file__)))
    path=REPORT/(plan['id']+'.json')
    if path.exists():raise FileExistsError(path)
    storage.atomic(path,plan);print(json.dumps(dict(plan=str(path.relative_to(ROOT)),files=len(files),duplicates=len(items),
        logical_reclaimable_bytes=sum(v['bytes'] for v in items)),indent=2));return path


def apply(path):
    plan=storage.read(storage.inside(ROOT,path))
    if plan['authority']!='USER_STAGE_RETENTION_20261018':raise ValueError('Wrong project authorization provenance')
    if not set(plan['allowed_roots']).issubset(STAGES):raise ValueError('Historical plan escapes admitted stages')
    for item in plan['items']:
        if item['action']!='hardlink' or any(Path(item[k]).parts[-3:]!=('checkpoints','step_000000','model.safetensors') for k in ('path','canonical')):
            raise ValueError('Historical adapter only admits exact initial checkpoint aliases')
    if storage.sha(LIB)!=plan['engine_sha256'] or storage.sha(Path(__file__))!=plan['adapter_sha256']:
        raise ValueError('Maintenance implementation changed; prepare new plan')
    pinned_inputs_refused(plan)
    # The user's new instruction authorizes this precise stage-retention scope.
    # A plan does not authorize mutations outside its allowlist or host policy.
    def eligibility():guard(plan['allowed_roots']);pinned_inputs_refused(plan)
    report=storage.apply(ROOT,plan,'reports/artifact_lifecycle_20261018/operations/'+plan['id'],eligibility)
    print(json.dumps(report,indent=2));return report


def phase_training_to_evaluation():
    """Archive previous full checkpoints only after next native stage qualifies."""
    run=ROOT/'runs/state_robust_p2_recovery_v3_20261018';budget=storage.read(run/'BUDGET.json')
    if not budget.get('evaluation_started'):raise RuntimeError('Next evaluation stage has not started')
    train=run/'TRAINING_RESULT.json';audit=ROOT/'reports/state_robust_visual_control_20261018/endpoint_audits/ALL8.json'
    if not train.exists() or not audit.exists():raise RuntimeError('Closed/audited eight-endpoint training required')
    if storage.read(audit)['status']!='PASS_ALL8_SAVED_ENDPOINTS':raise ValueError('Training audit not accepted')
    qualified=run/'NATIVE_EVALUATOR_QUALIFICATION.json'
    if not qualified.exists() or storage.read(qualified)['status']!='PASS_TWO_SIX_CONTROL_PREFIXES':
        raise RuntimeError('Next native stage has not qualified')
    contract=storage.read(ROOT/'plans/20261018_state_robust_visual_control/recovery_v3/CONTRACT.json')
    protocol=storage.read(ROOT/'plans/20261018_state_robust_visual_control/recovery_v3/EVALUATION_PROTOCOL.json')
    qualify_identity(run,budget,contract,protocol,storage.read(qualified),storage.read(train),storage.read(audit))
    # This old frozen evaluator has no maintenance reservation. Its future
    # evidence growth is not bounded independently of the shared output cap.
    # Do not create a second large copy while that writer can still grow.
    if budget.get('status')!='COMPLETE' or budget.get('pending') or budget.get('session_open'):
        return dict(status='DEFERRED_NO_MUTATION_UNRESERVED_EVALUATION_GROWTH',
            reason='No frozen separate reservation for archive coexistence plus remaining evaluation output and worker scratch',
            original_output_cap_bytes=contract['caps']['output_bytes'],scientific_run_modified=False,
            next='Revisit at clean evaluation closure; future contracts reserve maintenance headroom prospectively')
    closure=storage.read(run/'EVALUATION_COMPLETE.json')
    if closure.get('status')!='COMPLETE' or closure.get('contract_digest')!=contract['digest'] or closure.get('evaluation_protocol_digest')!=protocol['digest']:
        raise ValueError('Closed evaluation identity mismatch')
    for filename,key in [('RESULT.json','result_sha256'),('BUDGET.json','budget_sha256'),('EVALUATION_CLEANUP.json','cleanup_sha256')]:
        if storage.sha(run/filename)!=closure[key]:raise ValueError('Closed evaluation receipt differs')
    if (run/'owner.json').exists():raise RuntimeError('Evaluation owner still registered')
    pins=set(contract['source_hashes'])|set(protocol['source_hashes'])|{v['path'] for v in protocol['assets'].values()}
    items=[]
    for key in contract['model_order']:
        folder=run/'models'/key
        for p in folder.glob('state_*.pt'):
            if str(p) in pins:raise ValueError('Intermediate is a frozen downstream input')
            side=storage.read(p.with_suffix('.json'))
            if side['step']>=5000 or storage.sha(p)!=side['sha256']:raise ValueError('Not a verified prior generation')
            items.append(dict(path=p.relative_to(ROOT).as_posix(),action='gzip',role='cold_intermediate',
                restore_required_before_read=True,bytes=p.stat().st_size,sha256=side['sha256']))
    plan=dict(schema='stage-storage-v1',id='p2_training_to_evaluation',authority='USER_STAGE_RETENTION_20261018',
        allowed_roots=[run.relative_to(ROOT).as_posix()],protected_prefixes=[Path(v).relative_to(ROOT).as_posix() for v in pins if Path(v).is_relative_to(ROOT)],
        closed_stage_proofs=[dict(path=p.relative_to(ROOT).as_posix(),sha256=storage.sha(p),expect={'status':status})
            for p,status in [(train,'TRAINING_COMPLETE'),(audit,'PASS_ALL8_SAVED_ENDPOINTS'),(qualified,'PASS_TWO_SIX_CONTROL_PREFIXES'),(run/'EVALUATION_COMPLETE.json','COMPLETE')]],
        max_wall_s=600,free_floor_bytes=contract['caps']['free_floor_bytes'],minimum_archive_gain_bytes=1024**2,
        stop_paths=['STOP',(run.relative_to(ROOT)/'STOP').as_posix()],
        items=items,retention='Both generations retained byte-for-byte; final stays hot, prior generation cold with required hash-verified restoration. No optimizer/RNG stripping or altered old budget.',
        source_digest=contract['digest'])
    def admission():
        state=storage.read(run/'BUDGET.json')
        if state.get('status')!='COMPLETE' or state.get('pending') or state.get('session_open'):
            raise RuntimeError('Evaluation no longer cleanly closed')
        if state.get('pending',{}):
            # Active evaluation units may be pending; they are distinct files.
            if not state.get('evaluation_started'):raise RuntimeError('Producer still owns training')
        if (ROOT/'STOP').exists() or (run/'STOP').exists():raise RuntimeError('STOP suppresses maintenance')
        roots=[run,*[ROOT/p for p in contract['inherited']['retained_roots']]]
        used=sum(p.stat().st_size for d in roots for p in d.rglob('*') if p.is_file())
        archive_peak=2*max((v['bytes'] for v in items),default=0)+1024**2
        if used+archive_peak>contract['caps']['output_bytes']:
            raise RuntimeError('Original output cap cannot admit lossless archive temporary')
        if shutil.disk_usage(ROOT).free<contract['caps']['free_floor_bytes']+archive_peak:
            raise RuntimeError('Archive peak plus original disk floor unavailable')
    return storage.apply(ROOT,plan,(run.relative_to(ROOT)/'cold_archive/p2_training_to_evaluation').as_posix(),admission)


def qualify_identity(run,budget,contract,protocol,qualified,training,audit):
    import hashlib
    digest=contract['digest']
    contract_bytes=json.dumps({k:v for k,v in contract.items() if k!='digest'},sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    if hashlib.sha256(contract_bytes).hexdigest()!=digest or budget.get('contract_digest')!=digest:
        raise ValueError('Original contract/ledger identity mismatch')
    canonical=json.dumps({k:v for k,v in protocol.items() if k!='digest'},sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest()!=protocol['digest']:raise ValueError('Evaluation protocol digest drift')
    if any(v.get('contract_digest')!=digest for v in (training,audit)) or protocol['training_digest']!=digest:
        raise ValueError('Training/audit/qualification contract mismatch')
    if budget.get('evaluation_protocol_digest')!=protocol['digest']:raise ValueError('Qualification protocol identity mismatch')
    source=contract['sources'][0];seed=contract['seeds'][0];root=protocol['roots'][0]
    rows=qualified['rows']
    if len(rows)!=2 or {v['arm'] for v in rows}!={'FULL','MASK'}:raise ValueError('Exactly two qualification arms required')
    fingerprints={row.get('initial_fingerprint') for row in rows}
    if len(fingerprints)!=1 or not isinstance(next(iter(fingerprints)),str) or not next(iter(fingerprints)):
        raise ValueError('Qualification paired initial fingerprints differ')
    for row in rows:
        arm=row['arm'];key=f'{source}__{arm}__{seed}';unit=f'qualification|{source}|{arm}|{seed}|{root}|home'
        if qualified['endpoint_assets'][arm]!=protocol['assets'][key]:raise ValueError('Qualification endpoint identity mismatch')
        if any(row.get(k)!=v for k,v in dict(key=unit,source_id=source,seed=seed,root=root,condition='home',
            contract_digest=digest,engineering_only=True,steps=6,valid=True,served_predictions=6,native_ACT_predictions=16).items()):
            raise ValueError('Qualification fixed prefix identity mismatch')
        if any(row['actual_native_counts'].get(k,0)!=v for k,v in dict(controls=6,physics=300,renders=16,queries=1).items()):
            raise ValueError('Qualification counters mismatch')
        entry=budget['evaluation_completed'][unit];receipt=Path(entry['receipt']);receipt.resolve().relative_to(run.resolve())
        if storage.sha(receipt)!=entry['sha256']:raise ValueError('Qualification saved receipt changed')
        saved=storage.read(receipt)
        if saved['row']!=row or storage.sha(receipt.with_suffix('.npz'))!=saved['arrays_sha256']:
            raise ValueError('Qualification arrays/row identity mismatch')


def queue_handover(wrapper):
    """One detached CPU-only maintenance request; never launches research."""
    output=ROOT/'.runtime/artifact_lifecycle/p2_handover';output.mkdir(parents=True,exist_ok=True)
    request=output/'REQUEST.json'
    if request.exists():return dict(status='ALREADY_PRESENT_UNVERIFIED',request=str(request))
    req=dict(next_wrapper=wrapper,source_sha256=storage.sha(Path(__file__)),engine_sha256=storage.sha(LIB),
        qualifier_wait_s=300,maintenance_max_s=600)
    with request.open('x',encoding='utf8') as f:json.dump(req,f,indent=2)
    command=[sys.executable,'-B',str(Path(__file__).resolve()),'wait-handover','--request',str(request)]
    import psutil
    ps=ROOT/'tools/research_wait/detach.ps1'
    cim=output/'CIM.json';storage.atomic(cim,dict(command_line=subprocess.list2cmdline(command),project_root=str(ROOT)))
    result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ps),'-Request',str(cim)],capture_output=True,text=True,check=True)
    pid=int(result.stdout.strip().splitlines()[-1]);owner=dict(pid=pid,created=psutil.Process(pid).create_time(),request=str(request))
    storage.atomic(output/'OWNER.json',owner);return dict(status='QUEUED_NEW',**owner)


def wait_handover(request):
    import psutil
    relative=Path(request).resolve().relative_to(ROOT).as_posix()
    req=storage.read(storage.inside(ROOT,relative));output=ROOT/'.runtime/artifact_lifecycle/p2_handover'
    try:
        if storage.sha(Path(__file__))!=req['source_sha256'] or storage.sha(LIB)!=req['engine_sha256']:
            raise ValueError('Queued maintenance source drift')
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 10)
        deadline=time.monotonic()+req['qualifier_wait_s'];wrapper=req['next_wrapper']
        while time.monotonic()<deadline:
            p=psutil.Process(wrapper['wrapper_pid'])
            if abs(p.create_time()-wrapper['created'])>=.01:raise ValueError('Next-stage wrapper identity drift')
            run=ROOT/'runs/state_robust_p2_recovery_v3_20261018'
            if (ROOT/'STOP').exists() or (run/'STOP').exists():raise RuntimeError('STOP; maintenance not started')
            if (run/'NATIVE_EVALUATOR_QUALIFICATION.json').exists():
                report=phase_training_to_evaluation();storage.atomic(output/'RESULT.json',report);return
            if (run/'EVALUATION_ERROR.json').exists():raise RuntimeError('Next native stage failed; maintenance not started')
            time.sleep(1)
        raise TimeoutError('Native qualification wait cap; no maintenance retry')
    except BaseException as exc:
        storage.atomic(output/'ERROR.json',dict(status='MAINTENANCE_DEFERRED_OR_PARTIAL',error=repr(exc),research_controlled=False));raise


def launch_plan(relative):
    import psutil
    plan_path=storage.inside(ROOT,relative);plan=storage.read(plan_path)
    if plan['authority']!='USER_STAGE_RETENTION_20261018':raise ValueError('Wrong project authorization provenance')
    if not set(plan['allowed_roots']).issubset(STAGES):raise ValueError('Unadmitted historical roots')
    storage.validate(ROOT,plan);guard(plan['allowed_roots'])
    output=ROOT/'.runtime/artifact_lifecycle/manual'/plan['id'];output.mkdir(parents=True,exist_ok=True)
    request=output/'REQUEST.json'
    if request.exists():return dict(status='ALREADY_DISPATCHED_NO_RETRY',request=str(request.relative_to(ROOT)))
    req=dict(plan=str(plan_path.relative_to(ROOT)),plan_sha256=storage.sha(plan_path),
        source_sha256=storage.sha(Path(__file__)),engine_sha256=storage.sha(LIB))
    with request.open('x',encoding='utf8') as f:json.dump(req,f,indent=2)
    argv=[sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'child-apply','--request',str(request)]
    cim=output/'CIM.json';storage.atomic(cim,dict(command_line=subprocess.list2cmdline(argv),project_root=str(ROOT)))
    result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'tools/research_wait/detach.ps1'),
        '-Request',str(cim)],capture_output=True,text=True,check=True)
    pid=int(result.stdout.strip().splitlines()[-1]);record=dict(pid=pid,created=psutil.Process(pid).create_time(),
        plan=req['plan'],request=str(request.relative_to(ROOT)),log=str((output/'WORKER.log').relative_to(ROOT)))
    storage.atomic(output/'OWNER.json',record);return record


def child_apply(request):
    import psutil
    request=Path(request).resolve();request.relative_to(ROOT);req=storage.read(request);output=request.parent
    try:
        if storage.sha(LIB)!=req['engine_sha256'] or storage.sha(Path(__file__))!=req['source_sha256']:
            raise ValueError('Queued implementation changed')
        if storage.sha(ROOT/req['plan'])!=req['plan_sha256']:raise ValueError('Queued plan changed')
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 10)
        with (output/'WORKER.log').open('x',encoding='utf8') as stream:
            previous=sys.stdout;sys.stdout=stream
            try:result=apply(req['plan'])
            finally:sys.stdout=previous
        storage.atomic(output/'EXIT.json',dict(exit_code=0,operation=result['operation']))
    except BaseException as exc:
        storage.atomic(output/'EXIT.json',dict(exit_code=1,error=repr(exc)));raise


def monitor():
    import msvcrt
    while True:
        roots=[REPORT/'operations',ROOT/'runs/state_robust_p2_recovery_v3_20261018/cold_archive']
        states=[p for base in roots if base.exists() for p in base.glob('*/STATUS.json')]
        print('\033[2J\033[HStage storage monitor (read only; Q closes monitor only)')
        for path in sorted(states,key=lambda p:p.stat().st_mtime,reverse=True)[:8]:
            state=storage.read(path);folder=path.parent
            terminal=state['phase']
            if (folder/'ERROR.json').exists():terminal='ERROR'
            elif (folder/'RESULT.json').exists():
                try:storage.completion(ROOT,folder.relative_to(ROOT).as_posix());terminal='COMPLETE'
                except (ValueError,OSError,KeyError):terminal='INCONSISTENT_TERMINAL'
            print(state['operation'],terminal,f"committed={state['committed']}/{state['planned']}",
                  f"snapshot_age={time.time()-state['updated_unix']:.1f}s",state['path'])
        if not states:print('No maintenance operation has started; scientific workers are independent.')
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            if msvcrt.kbhit():
                key=msvcrt.getwch()
                if key in ('\x00','\xe0'):
                    if msvcrt.kbhit():msvcrt.getwch()
                elif key.lower()=='q':return
            time.sleep(.05)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['plan','apply','launch','stage-handover','status','restore','reconcile-link','monitor','wait-handover','child-apply'])
    parser.add_argument('--request')
    parser.add_argument('--journal')
    parser.add_argument('--plan');parser.add_argument('--result');parser.add_argument('--index',type=int);parser.add_argument('--destination');args=parser.parse_args()
    if args.action=='plan':prepare()
    elif args.action=='apply':apply(args.plan)
    elif args.action=='launch':print(json.dumps(launch_plan(args.plan),indent=2))
    elif args.action=='stage-handover':
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 10)
        print(json.dumps(phase_training_to_evaluation(),indent=2))
    elif args.action=='wait-handover':wait_handover(args.request)
    elif args.action=='child-apply':child_apply(args.request)
    elif args.action=='monitor':monitor()
    elif args.action=='reconcile-link':
        plan=storage.read(storage.inside(ROOT,args.plan))
        if not set(plan['allowed_roots']).issubset(STAGES):raise ValueError('Unadmitted reconciliation stage')
        record=json.loads(storage.inside(ROOT,args.journal).read_text(encoding='utf8').splitlines()[args.index])
        result=storage.reconcile_link(ROOT,plan,record,args.destination,lambda:guard(plan['allowed_roots']))
        print(json.dumps(result,indent=2))
    elif args.action=='restore':
        if args.journal:
            journal=storage.inside(ROOT,args.journal)
            record=json.loads(journal.read_text(encoding='utf8').splitlines()[args.index])
        else:record=storage.read(storage.inside(ROOT,args.result))['items'][args.index]
        result=storage.restore(ROOT,record,args.destination,free_floor_bytes=2*1024**3)
        result.update(source_result=args.result,source_journal=args.journal,item_index=args.index)
        storage.atomic(REPORT/'restorations'/(str(time.time_ns())+'.json'),result)
        print(json.dumps(result,indent=2))
    else:
        roots=[REPORT/'operations',ROOT/'runs/state_robust_p2_recovery_v3_20261018/cold_archive']
        folders={p.parent for d in roots if d.exists() for name in ('RESULT.json','ERROR.json','STATUS.json') for p in d.glob('*/'+name)}
        reports=[]
        for folder in sorted(folders):
            try:record=storage.completion(ROOT,folder.relative_to(ROOT).as_posix())
            except (ValueError,OSError,KeyError) as exc:record=dict(status='NOT_VERIFIED_COMPLETE',error=repr(exc))
            reports.append(dict(output=str(folder.relative_to(ROOT)),result=record))
        pending=ROOT/'.runtime/artifact_lifecycle/p2_handover/RESULT.json'
        if pending.exists():reports.append(dict(output=str(pending.relative_to(ROOT)),result=storage.read(pending)))
        print(json.dumps(reports,indent=2))
