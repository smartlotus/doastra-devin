"""Fixed original-teacher development screen; separate from old P2 and students."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import math
import os
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.skill_recovery import common as io

PLAN=ROOT/'plans/20261019_d1a_teacher_screen_v2'
RUN=ROOT/'runs/d1a_fixed_teacher_screen_v2_20261019'
REPORT=ROOT/'reports/20261019_d1a_teacher_screen'
PROPOSAL=ROOT/'reports/20261019_l1_route_decision/D1_TEACHER_SCREEN_PROPOSAL.json'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def exclusive(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def contract(verify=True):
    c=io.read_json(PLAN/'CONTRACT.json')
    if digest({k:v for k,v in c.items() if k!='digest'})!=c['digest']:raise ValueError('Contract identity differs')
    if verify:
        for p,h in c['inputs'].items():
            if io.sha256_file(Path(p))!=h:raise ValueError('Frozen input changed: '+p)
    return c


def prepare():
    if (PLAN/'CONTRACT.json').exists():
        c=contract();print(json.dumps(dict(status='ALREADY_FROZEN',digest=c['digest'])));return
    p=io.read_json(PROPOSAL)
    teacher=dict(p['frozen_teacher'])
    teacher['files']={str(n):dict(sha256=io.sha256_file(n),bytes=n.stat().st_size)
        for n in Path(teacher['path']).iterdir() if n.is_file()}
    paths={Path(n) for n in p['source_hashes']} | {Path(n) for n in teacher['files']}
    for name,expected in p['source_hashes'].items():
        if io.sha256_file(Path(name))!=expected:raise ValueError('Proposal source changed: '+name)
    for name,item in p['frozen_teacher']['files'].items():
        if io.sha256_file(Path(name))!=item['sha256']:raise ValueError('Teacher changed: '+name)
    external=Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
    paths.update(n for n in (external/'work/data/so100-pusht/meta').rglob('*') if n.is_file())
    xml=external/'reference/pushT-so100/chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml'
    paths.update(n for n in xml.parent.rglob('*') if n.is_file() and n.suffix.lower() in ('.xml','.stl','.obj','.png'))
    paths.update([Path(__file__),PROPOSAL,ROOT/'scripts/run.ps1',ROOT/'scripts/fte_detach.ps1',
        ROOT/'scripts/fte_detached_worker.ps1',ROOT/'src/spatial/backend.py',ROOT/'src/spatial/core.py',
        ROOT/'src/spatial/runtime.py',ROOT/'research/skill_recovery/common.py',
        ROOT/'research/deployment_efficiency/g05_train.py',
        external/'envs/so101/Lib/site-packages/lerobot/policies/diffusion/modeling_diffusion.py'])
    prior_run=ROOT/'runs/d1a_fixed_teacher_screen_20261019'
    prior_budget=io.read_json(prior_run/'BUDGET.json')
    if prior_budget['status']!='FAILED' or prior_budget['pending'] or prior_budget['committed_units']:raise ValueError('Only pre-inference loader defect migration permitted')
    c=dict(schema='fixed-teacher-screen-v2',authority=dict(
        user_message='2026-10-19: continue splitting the goals and execute, following explicit presentation of the 20-unit teacher screen as the next action',
        scope='Original teacher development screen and bounded prerequisite qualification only; no D2/student training',
        prior_contract='webhelp/L1_P2_P3下一步执行合同_AI版.md'),teacher=teacher,
        prior_engineering_failure=dict(run=str(prior_run),budget_sha256=io.sha256_file(prior_run/'BUDGET.json'),
            error_sha256=io.sha256_file(prior_run/'ERROR.json'),reason='Complete checkpoint directory identity includes sidecar files; original six scientific model files unchanged',
            inherited_spent_s=prior_budget['spent_s'],inherited_actual=prior_budget['actual']),
        roots=p['proposed_small_screen_roots'],conditions=p['conditions'],inference_seed_offset=1007101,
        max_controls=1000,qualification_controls=6,gate=p['proposed_gate'],
        units=[dict(key=f'{r}|{w["id"]}',root=r,condition=w) for r in p['proposed_small_screen_roots'] for w in p['conditions']],
        caps=dict(attempts=23,qualification_attempts=1,registered_units=20,recovery_margin=2,
            controls=20006,physics=1000300,renders=40096,action_calls=20006,generations=3341,denoising_steps=334100,
            backend_constructors=3,policy_constructors=3,output_bytes=536870912,free_floor_bytes=2147483648,
            gpu_allocated_bytes=6*1024**3,gpu_reserved_bytes=6*1024**3,gpu_headroom_bytes=512*1024**2,
            available_ram_before_load_bytes=1536*1024**2,
            stage_s=dict(preparation=600,screen=14400,audit=600),total_s=15600),
        recovery='Pause at complete unit boundary; no UNKNOWN replay; one retained failed constructor pair plus at most two new construction pairs within inherited cumulative time',
        success='First simultaneous dxy<=.015m and yaw<=5 degrees. Initial success is invalid, retained, never replaced.',
        gate_scope='Small development sample only; not stable performance on all shifted tasks or independent confirmation',
        inputs={str(n):io.sha256_file(n) for n in sorted(paths)})
    c['digest']=digest(c)
    exclusive(PLAN/'CONTRACT.json',c)
    RUN.mkdir(parents=True,exist_ok=True)
    exclusive(RUN/'BUDGET.json',dict(contract_digest=c['digest'],status='PREPARED',actual=dict(prior_budget['actual']),
        spent_s=dict(prior_budget['spent_s']),pending=None,session_open=None,
        committed_units={},qualification=None,registered_units=20))
    print(json.dumps(dict(status='PREPARED',digest=c['digest'],registered=20)))


class Ledger:
    def __init__(self,c,run=RUN):
        self.c=c;self.run=Path(run);self.s=io.read_json(self.run/'BUDGET.json')
        if self.s['contract_digest']!=c['digest']:raise ValueError('Ledger identity differs')
        self.stage='preparation';self.anchor=time.monotonic();self.last_save=0
    def save(self):io.write_json(self.run/'BUDGET.json',self.s);self.last_save=time.monotonic()
    def tick(self,force=False):
        now=time.monotonic();self.s['spent_s'][self.stage]+=now-self.anchor;self.anchor=now
        if force or now-self.last_save>=5:self.save()
        if sum(self.s['spent_s'].values())>=self.c['caps']['total_s']:raise RuntimeError('Aggregate wall budget exhausted')
        if self.s['spent_s'][self.stage]>=self.c['caps']['stage_s'][self.stage]:raise RuntimeError('Stage wall budget exhausted')
    def enter(self,stage):self.tick(True);self.stage=stage
    def count(self,k,n=1):
        if self.s['actual'].get(k,0)+n>self.c['caps'][k]:raise RuntimeError('Counter budget exhausted: '+k)
        self.s['actual'][k]=self.s['actual'].get(k,0)+n;self.tick()
    def storage(self):
        used=sum(p.stat().st_size for p in self.run.rglob('*') if p.is_file())
        if used+4*1024**2>self.c['caps']['output_bytes'] or shutil.disk_usage(ROOT).free<self.c['caps']['free_floor_bytes']+4*1024**2:
            raise RuntimeError('Output/free-floor capacity failed')
    def reserve(self,key,qualification=False):
        if self.s['pending'] or key in self.s['committed_units']:raise RuntimeError('Duplicate or unresolved UNKNOWN unit')
        self.storage();self.count('attempts')
        if qualification:self.count('qualification_attempts')
        self.s['pending']=dict(key=key,qualification=qualification,before=dict(self.s['actual']),
            uncommitted_native_cost='UNKNOWN on abnormal process exit; no replay',
            reserved_control_upper=6 if qualification else 1000)
        self.save()
    def commit(self,key,receipt,qualification=False):
        if not self.s['pending'] or self.s['pending']['key']!=key:raise ValueError('Reservation differs')
        item=dict(path=str(receipt),sha256=io.sha256_file(receipt))
        if qualification:self.s['qualification']=item
        else:self.s['committed_units'][key]=item
        self.s['pending']=None;self.tick(True)


def gate(rows,c):
    # UNKNOWN/invalid units never become zeros or leave the registered denominator.
    complete=len(rows)==20 and all(r['valid'] for r in rows)
    id_rows=[r for r in rows if r['condition']=='home' and r['valid']]
    ood=[r for r in rows if r['condition']!='home' and r['valid']]
    windows={w['id']:sum(r['success'] for r in ood if r['condition']==w['id']) for w in c['conditions'][1:]}
    ok=complete and sum(r['success'] for r in id_rows)>=3 and sum(r['success'] for r in ood)>=12 and min(windows.values())>=2
    return dict(scientific_status='TEACHER_OR_TASK_QUALIFIED_FOR_DEVELOPMENT' if ok else 'TEACHER_OR_TASK_NOT_QUALIFIED',
        registered=20,committed=len(rows),valid=sum(r['valid'] for r in rows),
        id_successes=sum(r['success'] for r in id_rows),id_registered=4,
        ood_successes=sum(r['success'] for r in ood),ood_registered=16,window_successes=windows,
        full_gate_pass=bool(ok),scope=c['gate_scope'])


class NativeTap:
    def __init__(self,backend,budget):
        self.raw=backend;self.b=budget;self.originals=[];self.local={};self.chunks=[];self.selected=[]
        def patch(obj,name,make):
            old=getattr(obj,name);self.originals.append((obj,name,old));setattr(obj,name,make(old))
        def counted(field):
            def wrap(old):
                def call(*a,**kw):self.b.count(field);self.local[field]=self.local.get(field,0)+1;return old(*a,**kw)
                return call
            return wrap
        patch(backend.env.renderer,'render',counted('renders'))
        patch(backend.mj,'mj_step',counted('physics'))
        patch(backend.env,'step',counted('controls'))
        policy=backend.bundle[0]
        def prediction(old):
            def call(*a,**kw):
                self.b.count('generations');self.local['generations']=self.local.get('generations',0)+1
                x=old(*a,**kw);v=x.detach().cpu().numpy()
                if v.shape!=(1,6,2) or not __import__('numpy').isfinite(v).all():raise ValueError('Original DDPM served chunk differs')
                self.chunks.append(v[0].copy());return x
            return call
        def selection(old):
            def call(*a,**kw):
                self.b.count('action_calls');x=old(*a,**kw);self.selected.append(x[0].detach().cpu().numpy().copy());return x
            return call
        patch(policy,'predict_action_chunk',prediction);patch(policy,'select_action',selection)
        patch(policy.diffusion.noise_scheduler,'step',counted('denoising_steps'))
    def reset(self):self.local={};self.chunks=[];self.selected=[]
    def close(self):
        for obj,name,old in reversed(self.originals):setattr(obj,name,old)


def one_unit(backend,tap,b,unit,qualification=False):
    import numpy as np
    import random
    import torch
    key='qualification' if qualification else unit['key']
    b.reserve(key,qualification);tap.reset();before=dict(b.s['actual']);start=time.monotonic()
    random.seed(unit['root']+b.c['inference_seed_offset']);np.random.seed(unit['root']+b.c['inference_seed_offset'])
    torch.manual_seed(unit['root']+b.c['inference_seed_offset']);torch.cuda.manual_seed_all(unit['root']+b.c['inference_seed_offset'])
    backend.bundle[0].reset()
    obs=backend.reset(unit['condition'],unit['root']);initial=backend.truth(obs)
    if not all(np.isfinite(v).all() for v in initial.values()):raise ValueError('Nonfinite initial truth')
    images={cam+'_initial':np.asarray(obs[cam]).copy() for cam in ('cam_top','cam_side')}
    for v in images.values():
        if v.shape!=(224,224,3) or v.dtype!=np.uint8 or float(v.std())<1:raise ValueError('Invalid rendered camera')
    states=[initial];qpos=[backend.env.data.qpos.copy()];actions=[];latency=[];contacts=[]
    initial_success=initial['dxy']<=.015 and initial['yaw_error_deg']<=5
    success=False;limit=6 if qualification else b.c['max_controls']
    if not initial_success:
        for _ in range(limit):
            b.tick();a,ms=backend.action(obs)
            if not np.isfinite(a).all() or np.abs(a).max()>1:raise ValueError('Teacher action outside original physical box')
            obs,_,terminated,truncated,_=backend.env.step(a)
            t=backend.truth(obs);success=t['dxy']<=.015 and t['yaw_error_deg']<=5
            if not all(np.isfinite(v).all() for v in t.values()):raise ValueError('Nonfinite recorded truth')
            if bool(terminated)!=bool(success):raise ValueError('Success predicate differs')
            states.append(t);qpos.append(backend.env.data.qpos.copy());actions.append(a);latency.append(ms)
            block=backend.env.model.body('T_block').id;ee=backend.ee
            contacts.append(any({int(backend.env.model.geom_bodyid[x.geom1]),int(backend.env.model.geom_bodyid[x.geom2])}=={block,ee} for x in backend.env.data.contact[:backend.env.data.ncon]))
            if len(actions)%10==0 or success or truncated:
                b.tick(True);io.write_json(b.run/'progress.json',dict(key=key,steps=len(actions),limit=limit,
                    committed=len(b.s['committed_units']),registered=20,pause_requested=stopping(b.run),updated_utc=io.now_utc()))
            if success or truncated:break
    n=len(actions);queries=(n+5)//6
    for field,value in dict(controls=n,physics=n*50,renders=4+n*2,generations=queries,denoising_steps=100*queries).items():
        if tap.local.get(field,0)!=value:raise ValueError('Native counter differs: '+field)
    if n and not np.array_equal(np.stack(tap.selected),np.concatenate(tap.chunks)[:n]):raise ValueError('Teacher queue own-lane identity differs')
    row=dict(key=key,root=unit['root'],condition=unit['condition']['id'],inference_seed=unit['root']+b.c['inference_seed_offset'],
        steps=n,success=bool(success),valid=not bool(initial_success),initial_success=bool(initial_success),
        timeout=n==limit and not success,wall_s=time.monotonic()-start,final_dxy=float(states[-1]['dxy']),
        final_yaw_error_deg=float(states[-1]['yaw_error_deg']),qualification_only=qualification,
        native_counts=dict(tap.local),latency_p95_ms=float(np.percentile(latency,95)) if latency else None)
    arrays={k:np.asarray([s[k] for s in states]) for k in states[0]}
    arrays.update(qpos=np.asarray(qpos),action_xy=np.asarray(actions).reshape(-1,2),
        normalized_served_chunks=np.asarray(tap.chunks).reshape(-1,6,2),
        normalized_selected_actions=np.asarray(tap.selected).reshape(-1,2),
        replan_steps=np.arange(0,n,6),ee_block_contact=np.asarray(contacts),latency_ms=np.asarray(latency),**images)
    arrays.update({cam+'_final':np.asarray(obs[cam]).copy() for cam in ('cam_top','cam_side')})
    folder=b.run/('qualification' if qualification else 'units');folder.mkdir(exist_ok=True)
    stem=hashlib.sha256(key.encode()).hexdigest();data=folder/(stem+'.npz');receipt=folder/(stem+'.json')
    if data.exists() or receipt.exists():raise FileExistsError('No overwrite or replay')
    io.atomic_npz(data,**arrays)
    exclusive(receipt,dict(contract_digest=b.c['digest'],row=row,arrays_sha256=io.sha256_file(data)))
    b.commit(key,receipt,qualification)
    return row


def stopping(run=RUN):return (ROOT/'STOP').exists() or (Path(run)/'STOP').exists()


def rows_checked(b):
    rows=[]
    for key,item in b.s['committed_units'].items():
        p=Path(item['path']);r=io.read_json(p)
        if io.sha256_file(p)!=item['sha256'] or io.sha256_file(p.with_suffix('.npz'))!=r['arrays_sha256']:raise ValueError('Committed evidence drift')
        if key!=r['row']['key'] or r['contract_digest']!=b.c['digest']:raise ValueError('Receipt identity differs')
        rows.append(r['row'])
    return rows


def execute(resume=False):
    c=contract();b=Ledger(c)
    expected='PAUSED' if resume else 'PREPARED'
    if b.s['status']!=expected or b.s['pending'] or b.s['session_open']:raise RuntimeError('Exact clean '+expected+' required; no UNKNOWN replay')
    if resume and (RUN/'STOP').exists():
        history=RUN/'pause_history';history.mkdir(exist_ok=True);os.replace(RUN/'STOP',history/(str(time.time_ns())+'.STOP'))
    if stopping():raise RuntimeError('Project STOP remains; no automatic override')
    completed=None
    with io.worker_session(RUN,stage='fixed_teacher_screen',device='cpu'):
        from spatial.runtime import ProjectLock,check_runtime
        check_runtime()
        with ProjectLock(RUN):
            from research.deployment_efficiency.g05_train import admit_or_wait
            import psutil
            admission=admit_or_wait(0,need_bytes=c['caps']['gpu_allocated_bytes']+c['caps']['gpu_headroom_bytes'])
            telemetry=admission.get('telemetry',{})
            if telemetry.get('free_memory_bytes',0)<c['caps']['gpu_allocated_bytes']+c['caps']['gpu_headroom_bytes'] or telemetry.get('utilization_pct_int',100)>35:
                raise RuntimeError('Measured capacity not qualified')
            if psutil.virtual_memory().available<c['caps']['available_ram_before_load_bytes']:raise RuntimeError('RAM admission floor not met')
            io.write_json(RUN/'GPU_ADMISSION.json',admission)
            b.storage();b.s.update(status='RUNNING',session_open=dict(pid=os.getpid(),created=psutil.Process().create_time()));b.save()
            backend=None;tap=None
            try:
                pending=RUN/'PENDING_LAUNCH.json'
                if pending.exists():os.replace(pending,RUN/('LAUNCH_ACCEPTED_'+str(time.time_ns())+'.json'))
                import torch
                torch.set_num_threads(2);torch.cuda.reset_peak_memory_stats()
                from spatial.backend import RealBackend
                b.count('backend_constructors');backend=RealBackend('cuda',expected=c['teacher']['files'])
                b.count('policy_constructors');backend.load('diffusion');b.tick(True)
                if backend.bundle[0].config.n_action_steps!=6 or backend.bundle[0].config.n_obs_steps!=2:raise ValueError('Original teacher history/serving differs')
                if str(backend.paths['diffusion'])!=c['teacher']['path']:raise ValueError('Wrong teacher checkpoint')
                if int(.1/backend.env.model.opt.timestep)!=50:raise ValueError('Native physics timing changed')
                tap=NativeTap(backend,b)
                if not b.s['qualification']:
                    r=one_unit(backend,tap,b,c['units'][0],True)
                    if not r['valid'] or r['steps']!=6 or r['native_counts']['generations']!=1:raise RuntimeError('Six-control interface prefix not qualified')
                    peak=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
                    if peak['allocated']>c['caps']['gpu_allocated_bytes'] or peak['reserved']>c['caps']['gpu_reserved_bytes']:raise RuntimeError('GPU peak cap failed')
                    io.write_json(RUN/'RESOURCE_QUALIFICATION.json',dict(status='PASS',peak_bytes=peak,qualification_row=r,
                        cpu_rss=psutil.Process().memory_info().rss,registered_units_started=0,contract_digest=c['digest']))
                    # Exercise the real complete-unit pause/restore boundary once.
                    # This is a registered engineering boundary, not outcome selection.
                    exclusive(RUN/'STOP',dict(reason='QUALIFICATION_COMPLETE_REVIEW_BOUNDARY',
                        requested_utc=io.now_utc(),scope='Pause before any registered scientific unit'))
                elif not (RUN/'RESOURCE_QUALIFICATION.json').exists():raise RuntimeError('Missing completed resource qualification; no retry')
                b.enter('screen')
                for unit in c['units']:
                    if unit['key'] in b.s['committed_units']:continue
                    if stopping():b.s['status']='PAUSED';break
                    r=one_unit(backend,tap,b,unit)
                    if not r['valid']:raise RuntimeError('Registered initial success invalid; retained without replacement')
                    if max(torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved())>c['caps']['gpu_reserved_bytes']:raise RuntimeError('GPU runtime peak cap failed')
                else:
                    b.enter('audit');rows=rows_checked(b);decision=gate(rows,c)
                    completed=dict(status='COMPLETE',contract_digest=c['digest'],**decision,
                        rows=rows,old_p2='INCOMPLETE_799_OF_800',old_p3='CLOSED',D2='NOT_RUN',
                        gpu_peak=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
                    b.s['status']='COMPLETE'
            except BaseException as exc:
                b.s['status']='FAILED'
                if b.s['pending']:
                    exclusive(RUN/('UNKNOWN_'+str(time.time_ns())+'.json'),dict(pending=b.s['pending'],error=str(exc),
                        actual_counters_lower_bound=dict(b.s['actual']),replay_allowed=False))
                io.write_json(RUN/'ERROR.json',dict(type=type(exc).__name__,message=str(exc),contract_digest=c['digest']))
                raise
            finally:
                try:
                    if tap:tap.close()
                    if backend:backend.close()
                finally:
                    b.s['session_open']=None;b.tick(True)
    if completed:
        exclusive(RUN/'RESULT.json',completed)
        exclusive(RUN/'COMPLETE.json',dict(contract_digest=c['digest'],result_sha256=io.sha256_file(RUN/'RESULT.json'),
            budget_sha256=io.sha256_file(RUN/'BUDGET.json'),owner_closed=not (RUN/'owner.json').exists()))
        print(json.dumps(dict(status='COMPLETE',**gate(completed['rows'],c))))


def status():
    b=io.read_json(RUN/'BUDGET.json') if (RUN/'BUDGET.json').exists() else dict(status='NOT_PREPARED')
    result=io.read_json(RUN/'RESULT.json') if (RUN/'RESULT.json').exists() else None
    return dict(run=str(RUN),owner_alive=io.owner_alive(RUN),state=b.get('status'),committed=len(b.get('committed_units',{})),
        registered=20,pending=b.get('pending'),pause_requested=stopping(),actual=b.get('actual'),spent_s=b.get('spent_s'),
        progress=io.read_json(RUN/'progress.json') if (RUN/'progress.json').exists() else None,
        scientific=result['scientific_status'] if result else 'NOT_YET_DETERMINED')


def monitor(once=False):
    import msvcrt
    while True:
        if not once:os.system('cls')
        print(json.dumps(status(),indent=2));print('Read only. Q/Esc closes this monitor only. Other keys ignored.')
        if once:return
        for _ in range(20):
            if msvcrt.kbhit():
                key=msvcrt.getwch()
                if key in ('\x00','\xe0'):
                    if msvcrt.kbhit():msvcrt.getwch()
                elif key.lower()=='q' or key=='\x1b':return
            time.sleep(.1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','resume','pause','status','monitor'])
    p.add_argument('--detach',action='store_true');p.add_argument('--run',default=str(RUN));p.add_argument('--once',action='store_true');a=p.parse_args()
    if Path(a.run).resolve()!=RUN:raise ValueError('Only the named frozen run is allowed')
    if a.action=='prepare':return prepare()
    if a.action in ('run','resume') and a.detach:
        c=contract();b=Ledger(c)
        if io.owner_alive(RUN) or b.s['pending'] or b.s['session_open'] or b.s['status']!=('PAUSED' if a.action=='resume' else 'PREPARED'):raise RuntimeError('No duplicate or UNKNOWN dispatch')
        exclusive(RUN/'PENDING_LAUNCH.json',dict(action=a.action,requested_utc=io.now_utc(),contract_digest=c['digest']))
        io.detach_entry('research.teacher_task_screen_20261019',[a.action,'--run',str(RUN),'--detach'],RUN);return
    if a.action in ('run','resume'):return execute(a.action=='resume')
    if a.action=='pause':
        if not io.owner_alive(RUN):raise RuntimeError('No live named worker to pause')
        exclusive(RUN/'STOP',dict(requested_utc=io.now_utc(),safe_boundary='current complete unit, at most1000controls; scientific unit never replayed'));print('Pause requested; current unit finishes before pause.');return
    if a.action=='status':print(json.dumps(status(),indent=2));return
    if a.action=='monitor':monitor(a.once)


if __name__=='__main__':main()
