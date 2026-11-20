"""One independently hosted owner for the entire pre-frozen conditional chain."""
import ctypes
import os
import shutil
import threading
import time
from research.bounded_evidence_io import write_json as write
from research.matched_labeler.budget import read
from .config import ROOT,RUN,load_contract
from .ledger import Ledger,Paused,StageClosed


def execute(resume=False):
    import psutil
    from spatial.runtime import check_runtime,ProjectLock
    from research.q1_sync.admission import check_admission
    from research.deployment_efficiency.g05_train import admit_or_wait
    check_runtime();c=load_contract()
    if (ROOT/'STOP').exists():raise RuntimeError('Project STOP active')
    if RUN.exists()!=resume:raise RuntimeError('New and named clean resume are distinct')
    if not resume and time.time()-c['start_wall']>=3600:raise StageClosed('Engineering successor cap exhausted before launch')
    if not resume and shutil.disk_usage(ROOT).free<c['storage']['start_free_bytes']:raise StageClosed('16GiB startupfree required')
    if psutil.virtual_memory().available<2*1024**3:raise StageClosed('2GiB measured available RAM required')
    capacity=check_admission()
    # One resource owner is retained through collection→train→eval. Desktop
    # activity may coexist; model stages require measured6000MiB headroom.
    with ProjectLock(RUN):
        if resume:
            previous=read(RUN/'BUDGET.json')
            if previous['status']!='PAUSED' or previous['pending']:raise RuntimeError('Only exact clean PAUSED may resume')
            if (RUN/'STOP').exists():(RUN/'STOP').unlink()
        else:RUN.mkdir(parents=True,exist_ok=False)
        b=Ledger(c,resume,run=RUN);b.tick()
        if b.s['sessions']>=c['max_worker_sessions']:raise StageClosed('Finite fourworker sessions')
        b.s['sessions']+=1;b.s['status']='RUNNING';b.persist()
        token=dict(pid=os.getpid(),created=psutil.Process().create_time(),run=str(RUN),contract_digest=c['digest'])
        write(RUN/'owner.json',token);write(RUN/('ADMISSION_'+str(b.s['sessions'])+'.json'),capacity)
        def deadline():
            try:write(RUN/'DEADLINE.json',dict(status='INCOMPLETE_NO_REPLAY',owner=token))
            finally:os._exit(124)
        remaining=c['total_s']-sum(b.s['spent_s'].values())
        timer=threading.Timer(max(.001,remaining),deadline);timer.daemon=True;timer.start()
        awake=0x80000000|0x00000001
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(awake)
        terminal=None
        try:
            from .collection import collect
            from .audit import audit_collection,audit_evaluation
            from .training import build_selection,train
            from .evaluation import evaluate
            if not (RUN/'SELECTION.json').exists():
                b.enter('collection')
                rows=read(RUN/'collection/RESULT.json')['rows'] if (RUN/'collection/RESULT.json').exists() else collect(c,b)
                if not (RUN/'COLLECTION_AUDIT.json').exists():audit_collection(c,b)
                try:selection=build_selection(rows)
                except ValueError as exc:
                    terminal=dict(status='COMPLETE_NEGATIVE_COLLECTION_GATE',scientific_reading='SUPERVISION_YIELD_NOT_QUALIFIED',reason=str(exc),
                        attempts=len(rows),qualified=sum(r['label_qualified'] for r in rows),models_trained=0)
                else:write(RUN/'SELECTION.json',selection)
            if terminal is None:
                selection=read(RUN/'SELECTION.json');b.require_clean_pause()
                if len(b.s['completed_models'])<4:
                    admission=admit_or_wait(0)
                    if admission.get('admission')!='capacity_available' or admission.get('telemetry',{}).get('free_memory_bytes',0)<6000*1024**2:raise StageClosed('Measured6000MiBtrainingheadroomnotavailable')
                    b.enter('training');train(c,b,selection)
                b.require_clean_pause()
                if not (RUN/'EVALUATION_RESULT.json').exists():
                    b.enter('evaluation');evaluate(c,b,selection)
                b.enter('audit');result=audit_evaluation(c,b)
                terminal=dict(status='COMPLETE',scientific_reading=result['status'],development_result=result)
            b.tick(True);b.storage()
            b.s['status']=terminal['status'];b.s['pending']=None;b.persist()
        except BaseException as exc:
            now=time.monotonic();b.s['spent_s'][b.phase]+=max(0,now-b.anchor);b.anchor=now
            b.s['status']='PAUSED' if isinstance(exc,Paused) else 'INCOMPLETE'
            b.s['error']=repr(exc);b.persist()
            write(RUN/('PAUSE_'+str(b.s['sessions'])+'.json' if isinstance(exc,Paused) else 'ERROR.json'),
                dict(status=b.s['status'],error=repr(exc),pending=b.s['pending'],evidence=getattr(exc,'evidence',None),contract_digest=c['digest']))
            if not isinstance(exc,Paused):
                known={row['key']:row for row in b.s.get('collection_rows',[])}
                active=(b.s.get('pending') or {}).get('key','').removeprefix('collect:')
                coverage=[known.get(unit['key'],dict(**unit,outcome='UNKNOWN' if unit['key']==active else 'NOT_RUN',
                    unknown=unit['key']==active,not_run=unit['key']!=active,label_qualified=False)) for unit in c['collection_units']]
                write(RUN/'COLLECTION_COVERAGE_AT_ERROR.json',dict(rows=coverage,scope='Complete registered denominator; uncommitted active attempt is UNKNOWN, never replayed'))
            if not isinstance(exc,Paused):raise
        finally:
            if (RUN/'owner.json').exists() and read(RUN/'owner.json')==token:(RUN/'owner.json').unlink()
            timer.cancel()
            if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            write(RUN/('CLEANUP_'+str(b.s['sessions'])+'.json'),dict(status='OWNER_CLOSED',owner=token,terminal=terminal is not None))
    if terminal is not None:
        b.tick(True);b.s['status']=terminal['status'];b.persist()
        cleanup=RUN/'FINAL_CLEANUP.json'
        write(cleanup,dict(status='SUCCESS',owner=token,owner_removed=not (RUN/'owner.json').exists(),campaign_lease_released=True,
            source_contract_digest=c['digest'],scope='Native renderer closed, evaluation/model references released, own owner and lease closed'))
        sha=lambda path:__import__('hashlib').sha256(path.read_bytes()).hexdigest()
        write(RUN/'RESULT.json',dict(**terminal,contract_digest=c['digest'],budget_sha256=sha(b.path),cleanup_sha256=sha(cleanup),
            independent_confirmation=False,long_term_goal_achieved=False,spent_s=b.s['spent_s']))
