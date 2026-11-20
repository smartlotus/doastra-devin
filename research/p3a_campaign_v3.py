"""Fresh human-resumed P3-A campaign after actual ACT/native qualification.

Reuses unchanged collection/training/evaluation functions. The collection
module's run destination is configured once before any call, never guessed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from research.bounded_evidence_io import write_json as write
from research.matched_labeler.budget import read
from research.matched_labeler.packet import canonical

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'plans/20261020_p3a_campaign_v3'
RUN=ROOT/'runs/p3a_data_scale_20261020_v3'
REPORT=ROOT/'reports/20261020_p3a_reentry_v3'
HOST=ROOT/'.runtime/p3a_data_scale_20261020_v3'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    from research.p3a_data_scale.config import NATIVE_CAPS
    start=read(REPORT/'START.json');q=read(REPORT/'REAL_QUALIFICATION.json');audit=read(REPORT/'QUALIFICATION_SAVED_AUDIT.json')
    if q['status']!='PASS_REAL_ACT_RESTORE_AND_NATIVE_SERVING' or audit['status']!='PASS_SAVED_REAL_QUALIFICATION_AUDIT':raise RuntimeError('Actualqualificationrequired')
    if time.time()-start['start_wall']>=600:raise RuntimeError('Preparation600scap')
    old=read(ROOT/'plans/20261020_standard_reset_labeler_v2a/CONTRACT.json')
    paths={Path(p) for p in old['source_sha256']}
    paths.update((ROOT/'research/p3a_data_scale').glob('*.py'))
    paths.update([Path(__file__),ROOT/'research/p3a_reentry_v3.py',REPORT/'REAL_QUALIFICATION.json',REPORT/'QUALIFICATION_SAVED_AUDIT.json',REPORT/'START.json',
        ROOT/'tests/test_p3a_data_contract.py',ROOT/'tests/test_p3a_protocol.py',ROOT/'operations/p3a_campaign_v3/entry.ps1',
        ROOT/'research/state_robust_visual_control_20261018/recovery_runtime.py',ROOT/'research/state_robust_visual_control_20261018/recovery_evaluation.py',
        ROOT/'research/state_robust_visual_control_20261018/masking.py',ROOT/'research/short01_act_model_20261017.py',ROOT/'research/short01_act_data_20261017.py',
        ROOT/'research/skill_recovery/rollout.py',ROOT/'src/spatial/backend.py',ROOT/'reports/20261020_p3a_data_scale_v1/EXECUTION_DESIGN.md',
        ROOT/'reports/20261020_p3a_data_scale_v1/ROOT_DISJOINTNESS_PRECHECK.json'])
    qual=read(ROOT/'plans/20261020_p3a_reentry_v3/QUALIFICATION_CONTRACT.json')
    paths.update(Path(p) for p in qual['source_sha256'])
    for p,h in qual['source_sha256'].items():
        if Path(p)!=ROOT/'scripts/run.ps1' and sha(p)!=h:raise ValueError('Qualifiedpathdrift:'+p)
    paths.update(ROOT.glob('*_P3A_V3.bat'))
    units=[dict(ordinal=i,key=str(root)+'|'+('home' if i%2==0 else 'target_x_p030'),root=root,condition='home' if i%2==0 else 'target_x_p030',delta=[0.,0.] if i%2==0 else [.03,0.]) for i,root in enumerate(range(2036102100,2036102164))]
    c=dict(schema='p3a-human-resumed-campaign-v3',authority=start['authority'],start_wall=start['start_wall'],start_monotonic=start['start_monotonic'],
        inherited_preparation_s=0,stage_caps_s=dict(original_preparation=0,preparation=600,collection=4800,training=13200,evaluation=1200,audit=1200),total_s=21000,
        max_worker_sessions=4,collection_units=units,dev_roots=list(range(2036102200,2036102212)),
        model_order=[dict(size=size,seed=seed,key=str(size)+'_'+str(seed)) for seed in (7101,7102) for size in (24,48)],
        collection_native_caps=NATIVE_CAPS,collection_per_unit_trial_controls=25000,scene=old['scene'],per_unit_sweeps=25,per_unit_live_cap=1000,
        source_qualification_digest=old['digest'],real_ACT_native_qualification=q['contract_digest'],qualification_costs=q['actual'],
        historical_costs_reference='reports/20261020_p3a_data_scale_v1/ENGINEERING_TERMINAL.json',
        scientific_updates=20000,total_drawn_windows=320000,updates_per_model=5000,batch='4x4microbatch16',
        sampling='conditionequal/episodeequal/legalanchoruniform;sizepairedsameconditionstream',
        normalization='Newbase24executedrowsMEANSTD;fixedImageNetRGB;normalizeonce',
        primary_gate=dict(shift_average_min_pp=10,each_seed_shift_gt_zero=True,home_each_and_average_min_pp=-5),
        statistics=dict(root_clusters=12,bootstrap_repeats=10000,bootstrap_seed=20102061,CI_cross_zero='DEVELOPMENT_DIRECTION_UNCERTAIN'),
        storage=dict(new_cap_bytes=12*1024**3,raw_cap_bytes=4*1024**3,start_free_bytes=16*1024**3,free_floor_bytes=4*1024**3,
            checkpoint_temp_bytes=734003200,checkpoint_generations_per_model=2,max_capsule_bytes=650*1024**2),
        training_model_constructors=7,evaluation_model_constructors=4,evaluation_environment_constructors=4,
        evaluation_units=96,evaluation_max_controls=96000,evaluation_physics_cap=4800000,evaluation_render_cap=192384,
        old_demo_count=0,confirmation_pool_opened=False,no_checkpoint_selection=True,
        qualification_storage_accounting='Remainingqualificationevidenceincludedin12GiB;oneverifiedfixturecapsuleremovedbyexplicitprospectiveauthority',
        source_sha256={str(p):sha(p) for p in sorted(paths)})
    c['digest']=hashlib.sha256(canonical(c).encode()).hexdigest();write(PLAN/'CONTRACT.json',c);return c


def load():
    c=read(PLAN/'CONTRACT.json')
    if hashlib.sha256(canonical({k:v for k,v in c.items() if k!='digest'}).encode()).hexdigest()!=c['digest']:raise ValueError('Campaigndigestdrift')
    for p,h in c['source_sha256'].items():
        if sha(p)!=h:raise ValueError('Campaignsourcedrift:'+p)
    return c


def run(resume=False):
    import psutil
    import threading
    from spatial.runtime import check_runtime,ProjectLock
    from research.p3a_data_scale.ledger import Ledger,Paused
    from research.p3a_data_scale import collection,training,evaluation,audit
    check_runtime();c=load()
    if (ROOT/'STOP').exists() or RUN.exists()!=resume:raise RuntimeError('STOP/new/resumeidentity')
    qualification_bytes=sum(p.stat().st_size for p in (ROOT/'runs/p3a_real_qualification_20261020_v3').rglob('*') if p.is_file())
    class CampaignLedger(Ledger):
        def tick(self,force=False):
            if abs((time.time()-self.wall_start)-(time.monotonic()-self.monotonic_start))>2:raise RuntimeError('Currenthostclockdiscontinuity')
            super().tick(force)
        def storage(self,temp=0,raw_temp=0):return super().storage(temp+qualification_bytes,raw_temp)
    with ProjectLock(RUN):
        if not resume:
            if shutil.disk_usage(ROOT).free<16*1024**3+qualification_bytes:raise RuntimeError('16GiBstartupplusqualificationrequired')
            RUN.mkdir()
        elif (RUN/'STOP').exists():(RUN/'STOP').unlink()
        b=CampaignLedger(c,resume,run=RUN);b.wall_start=time.time();b.monotonic_start=time.monotonic();b.tick()
        if b.s['sessions']>=4:raise RuntimeError('Finiteworkersessions')
        b.s['sessions']+=1;b.s['status']='RUNNING';b.persist()
        owner=dict(pid=os.getpid(),created=psutil.Process().create_time(),run=str(RUN),contract_digest=c['digest']);write(RUN/'owner.json',owner)
        write(RUN/('SESSION_'+str(b.s['sessions'])+'.json'),owner)
        # Explicit destination selection for unchanged generic collection code.
        collection.RUN=RUN
        timer=threading.Timer(max(.001,c['total_s']-sum(b.s['spent_s'].values())),lambda:os._exit(124));timer.daemon=True;timer.start()
        terminal=None
        try:
            if not (RUN/'SELECTION.json').exists():
                b.enter('collection')
                rows=read(RUN/'collection/RESULT.json')['rows'] if (RUN/'collection/RESULT.json').exists() else collection.collect(c,b)
                if not (RUN/'COLLECTION_AUDIT.json').exists():audit.audit_collection(c,b)
                try:selection=training.build_selection(rows)
                except ValueError as exc:terminal=dict(status='COMPLETE',scientific_reading='SUPERVISION_YIELD_NOT_QUALIFIED',reason=str(exc),models_trained=0)
                else:write(RUN/'SELECTION.json',selection)
            if terminal is None:
                selection=read(RUN/'SELECTION.json');b.require_clean_pause()
                from research.deployment_efficiency.g05_train import admit_or_wait
                capacity=admit_or_wait(0)
                if capacity.get('admission')!='capacity_available' or capacity.get('telemetry',{}).get('free_memory_bytes',0)<6000*1024**2:raise RuntimeError('Modelstage6000MiBheadroomrequired')
                if not (RUN/'TRAINING_RESULT.json').exists():
                    b.enter('training');training.train(c,b,selection)
                b.require_clean_pause()
                if not (RUN/'EVALUATION_RESULT.json').exists():
                    b.enter('evaluation');evaluation.evaluate(c,b,selection)
                b.enter('audit');result=audit.audit_evaluation(c,b)
                terminal=dict(status='COMPLETE',scientific_reading=result['status'],development_result=result)
            b.tick(True);b.s['status']='COMPLETE';b.persist()
        except BaseException as exc:
            now=time.monotonic();b.s['spent_s'][b.phase]+=max(0,now-b.anchor);b.anchor=now
            b.s.update(status='PAUSED' if isinstance(exc,Paused) else 'INCOMPLETE',error=repr(exc));b.persist()
            if not isinstance(exc,Paused):
                known={row['key']:row for row in b.s.get('collection_rows',[])};active=(b.s.get('pending') or {}).get('key','').removeprefix('collect:')
                rows=[known.get(u['key'],dict(**u,outcome='UNKNOWN' if u['key']==active else 'NOT_RUN',unknown=u['key']==active,not_run=u['key']!=active,label_qualified=False)) for u in c['collection_units']]
                write(RUN/'COVERAGE_AT_ERROR.json',dict(registered=64,rows=rows,contract_digest=c['digest']))
            write(RUN/('PAUSED_'+str(b.s['sessions'])+'.json' if isinstance(exc,Paused) else 'ERROR.json'),dict(error=repr(exc),pending=b.s['pending'],contract_digest=c['digest']))
            if not isinstance(exc,Paused):raise
        finally:
            if (RUN/'owner.json').exists() and read(RUN/'owner.json')==owner:(RUN/'owner.json').unlink()
            timer.cancel()
    if terminal:
        b.tick(True);b.persist();write(RUN/'FINAL_CLEANUP.json',dict(status='SUCCESS',owner_removed=True,lease_released=True,contract_digest=c['digest']))
        write(RUN/'RESULT.json',dict(**terminal,contract_digest=c['digest'],budget_sha256=sha(RUN/'BUDGET.json'),cleanup_sha256=sha(RUN/'FINAL_CLEANUP.json'),independent_confirmation=False,long_term_goal_achieved=False))
    return b.s['status']


def launch(resume=False):
    c=load()
    if RUN.exists()!=resume or (ROOT/'STOP').exists():raise RuntimeError('Namednew/resume/STOP')
    if resume and (read(RUN/'BUDGET.json')['status']!='PAUSED' or read(RUN/'BUDGET.json')['pending']):raise RuntimeError('OnlycleanPAUSEDresume')
    session=read(RUN/'BUDGET.json')['sessions']+1 if resume else 1
    folder=HOST/str(session);request=folder/'REQUEST.json'
    write(request,dict(module='research.p3a_campaign_v3',args=['supervise']+(['--resume'] if resume else []),log=str(folder/'supervisor.log'),contract_digest=c['digest']))
    answer=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/fte_detach.ps1'),'-Request',str(request)],capture_output=True,text=True,timeout=30)
    if answer.returncode:raise RuntimeError('Dispatchunknown;inspectoriginalrequest:'+answer.stderr)
    return dict(status='DISPATCHED_NOT_COMPLETION',reply=answer.stdout)


def supervise(resume=False):
    import psutil
    c=load();session=read(RUN/'BUDGET.json')['sessions']+1 if resume else 1;folder=HOST/str(session);started=time.monotonic()
    with (folder/'native.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-u','-B','-m','research.p3a_campaign_v3','worker']+(['--resume'] if resume else []),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        created=psutil.Process(child.pid).create_time();write(folder/'CHILD.json',dict(pid=child.pid,created=created,run=str(RUN),contract_digest=c['digest']))
        spent=sum(read(RUN/'BUDGET.json')['spent_s'].values()) if resume else time.time()-c['start_wall']
        expired=False
        try:code=child.wait(timeout=max(.001,c['total_s']-spent))
        except subprocess.TimeoutExpired:expired=True;child.kill();code=child.wait()
    result=dict(exit_code=code,expired=expired,pid=child.pid,created=created,wall_s=time.monotonic()-started,contract_digest=c['digest']);write(folder/'SUPERVISION.json',result);return result


def status():
    b=read(RUN/'BUDGET.json') if (RUN/'BUDGET.json').exists() else {}
    return dict(run=str(RUN),status=b.get('status','NOT_STARTED'),phase=b.get('phase'),collection_done=len(b.get('collection_rows',[])),models_complete=len(b.get('completed_models',{})),evaluation_done=len(b.get('evaluation_completed',{})),cursor=b.get('cursor'),spent_s=b.get('spent_s'),error=b.get('error'),heartbeat=read(RUN/'heartbeat.json') if (RUN/'heartbeat.json').exists() else None)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','resume','supervise','worker','status','stop','monitor']);parser.add_argument('--resume',action='store_true');a=parser.parse_args()
    if a.action=='prepare':result=dict(status='FROZEN',digest=prepare()['digest'])
    elif a.action in ('launch','resume'):result=launch(a.action=='resume')
    elif a.action=='supervise':result=supervise(a.resume)
    elif a.action=='worker':result=dict(status=run(a.resume))
    elif a.action=='stop':
        write(RUN/'STOP',dict(scope=str(RUN),request='cleanboundarypause'));result=dict(status='PAUSE_REQUESTED')
    elif a.action=='monitor':
        import msvcrt
        while True:
            print(json.dumps(status()),flush=True)
            until=time.monotonic()+2
            while time.monotonic()<until:
                if msvcrt.kbhit():
                    key=msvcrt.getwch()
                    if key in ('\x00','\xe0'):msvcrt.getwch()
                    elif key in ('q','Q','\x1b'):return
                time.sleep(.05)
        return
    else:result=status()
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
