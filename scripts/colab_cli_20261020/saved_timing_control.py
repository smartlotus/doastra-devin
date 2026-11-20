"""Finite single-assignment lifecycle for the proposed PushT timing diagnostic."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
SESSION='pusht-mainline-timing-diagnostic-cpu-20261021'
PLAN=ROOT/'plans/pusht_pool_a160_20261021_v1'
REPORT=ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/timing_lifecycle'
LOCAL=ROOT/'.runtime/pusht_pool_a160_20261021_v1/timing_lifecycle'
PRIVATE=ROOT/'.runtime/colab_cli_20261020/private'
ENTRY=ROOT/'scripts/colab_cli_20261020/Colab_Timing_CLI.ps1'


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write(path,value,replace=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name('.'+path.name+'.tmp') if replace else path
    with temp.open('w' if replace else 'x',encoding='utf8') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    if replace:os.replace(temp,path)


def cmd(*args):return ['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ENTRY),*map(str,args)]


def cli(*args,timeout=30):
    p=subprocess.run(cmd(*args),cwd=ROOT,capture_output=True,text=True,encoding='utf8',errors='replace',timeout=timeout)
    require(p.returncode==0,'CLI operation failed; inspect private exact-operation log without relaunch')
    return p.stdout


def usage(text):
    b=re.search(r'Current balance:\s*([0-9.]+)',text);r=re.search(r'Usage rate:\s*([0-9.]+)/hr',text)
    require(b is not None and r is not None,'Actual shared account usage unavailable')
    return float(b.group(1)),float(r.group(1))


def verify_prepared(lifecycle,authorization,now):
    require(lifecycle['lifecycle_id']==digest({k:v for k,v in lifecycle.items() if k!='lifecycle_id'}),
            'Lifecycle source/input identity changed')
    require(authorization.get('status')=='USER_AUTHORIZED' and
            authorization.get('lifecycle_id')==lifecycle['lifecycle_id'] and
            authorization.get('contract_id')==lifecycle['diagnostic_contract_id'] and
            authorization.get('direct_human_authorization_reference'),
            'Fresh explicit finite resource authorization missing')
    for key,value in dict(maximum_cpu_assignments=1,maximum_gpu_assignments=0,
            maximum_lease_seconds=900,maximum_shared_account_decrease_cu=.5,native_seconds=180).items():
        require(authorization.get(key)==value,'Authorized resource scope differs: '+key)
    expiry=authorization.get('allocation_authorization_expires_wall')
    require(type(expiry) in (int,float) and math.isfinite(expiry) and now<expiry,
            'Fresh allocation authority expired')
    for filename,expected in lifecycle['source_sha256'].items():
        require(sha(ROOT/'scripts/colab_cli_20261020'/filename)==expected,'Lifecycle source drift: '+filename)
    archive=(ROOT/lifecycle['bundle_relative_path']).resolve();archive.relative_to(ROOT)
    require(archive.is_file() and sha(archive)==lifecycle['bundle_sha256'],'Exact prepared bundle unavailable')
    return archive


def exact_owner(allocation):
    candidate=read(PRIVATE/'sessions.json').get(SESSION)
    require(candidate is not None and candidate.get('name')==SESSION and
            candidate.get('endpoint')==allocation['endpoint'],'Exact owned alias/endpoint is absent or changed')
    return candidate


def inventory_proves_absent(inventory,endpoint):
    """Recognize actual official inventory formats, otherwise retain UNKNOWN."""
    if SESSION in inventory or endpoint in inventory:return False
    text=inventory.strip()
    if text=='[colab] No active sessions found on server.':return True
    rows=text.splitlines()
    pattern=r'\[[^\]\r\n]+\]\s+[A-Za-z0-9][A-Za-z0-9-]+\s+\|\s+Hardware:\s+[^|]+\|\s+Shape:\s+[^|]+\|\s+Variant:\s+[^|]+'
    return bool(rows) and all(re.fullmatch(pattern,row.strip()) is not None for row in rows)


def release_owned(allocation,call=None):
    call=cli if call is None else call
    try:
        exact_owner(allocation)
        response=call('stop','-s',SESSION,timeout=25)
        inventory=call('sessions',timeout=25)
        return dict(status='RELEASE_CONFIRMED' if inventory_proves_absent(inventory,allocation['endpoint']) else 'RELEASE_UNKNOWN',
            endpoint=allocation['endpoint'],observed_wall=time.time(),response=response.strip())
    except Exception as exc:
        return dict(status='RELEASE_UNKNOWN',endpoint=allocation.get('endpoint'),
                    observed_wall=time.time(),error_type=type(exc).__name__)


def cost_control(allocation,balance,rate,now):
    decrease=max(0.,allocation['balance_before']-balance)
    remaining=.5-decrease
    require(all(math.isfinite(v) and v>=0 for v in (balance,rate)), 'Invalid real account observation')
    return dict(contract_id=allocation['contract_id'],endpoint=allocation['endpoint'],observed_wall=now,
        valid_until=min(now+90,allocation['hard_deadline']-210),
        continue_work=remaining>max(.01,rate*90/3600) and now<allocation['hard_deadline']-210,
        shared_balance=balance,shared_rate=rate,shared_account_decrease=decrease,
        own_exact_fee='UNKNOWN_SHARED_ACCOUNT',hard_deadline=allocation['hard_deadline'])


def mounted(allocation):
    path=PRIVATE/'history'/(SESSION+'.jsonl')
    if not path.exists():return False
    for line in reversed(path.read_text(encoding='utf8').splitlines()):
        d=json.loads(line)
        if d.get('event_type')!='automation_result' or d.get('op')!='drivemount':continue
        import datetime
        if datetime.datetime.fromisoformat(d['timestamp']).timestamp()<allocation['allocated_wall']:return False
        outputs=d.get('outputs',[])
        return not any(v.get('output_type')=='error' for v in outputs) and any(
            'Mounted at /content/drive' in v.get('text','') for v in outputs)
    return False


def fetch(name,remote,deadline):
    path=REPORT/name
    try:
        remaining=min(25,deadline-time.time())
        if remaining<=0:return None
        cli('download','-s',SESSION,remote+'/'+name,path.relative_to(ROOT).as_posix(),timeout=remaining)
        return read(path)
    except Exception:return None


def allocate():
    lifecycle=read(PLAN/'SAVED_TIMING_LIFECYCLE.json')
    authority=read(PLAN/'SAVED_TIMING_RESOURCE_AUTHORIZATION.json')
    verify_prepared(lifecycle,authority,time.time())
    review=read(REPORT/'LOCAL_CODE_ADMISSION.json')
    require(review['lifecycle_id']==lifecycle['lifecycle_id'] and review['status']=='ACCEPTED_FOR_AUTHORIZED_FINITE_EXECUTION',
            'Exact prepared lifecycle not locally reviewed')
    inventory=cli('sessions');sessions=read(PRIVATE/'sessions.json')
    require(SESSION not in sessions and SESSION not in inventory,'Existing alias/request; never duplicate')
    balance,rate=usage(cli('usage'))
    require((rate+.1)*900/3600<=.45,'Observed shared rate cannot fit finite.5CU scope with reserve')
    LOCAL.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    write(LOCAL/'ALLOCATION_REQUEST.json',dict(lifecycle_id=lifecycle['lifecycle_id'],wall=time.time(),new_requests=1))
    began=time.time();allocation=None
    try:
        cli('new','-s',SESSION,timeout=60)
        candidate=read(PRIVATE/'sessions.json').get(SESSION)
        require(candidate is not None and candidate.get('name')==SESSION and
                candidate['endpoint'] not in inventory,'New assignment ownership unresolved')
        allocation=dict(session=SESSION,endpoint=candidate['endpoint'],allocated_wall=began,
            hard_deadline=began+900,balance_before=balance,contract_id=lifecycle['diagnostic_contract_id'],
            lifecycle_id=lifecycle['lifecycle_id'],maximum_assignments=1)
        write(LOCAL/'ALLOCATION.json',allocation);write(REPORT/'ALLOCATION.json',allocation)
        status=cli('status','-s',SESSION)
        require(candidate.get('accelerator')=='NONE' and 'Hardware: CPU' in status and candidate['endpoint'] in status,
                'Actual CPU hardware not verified')
        runtime_auth=dict(authority,endpoint=candidate['endpoint'],hard_deadline=allocation['hard_deadline'])
        write(LOCAL/'RUNTIME_AUTHORIZATION.json',runtime_auth)
        print(json.dumps(dict(status='ALLOCATED_CPU_WAITING_DRIVE',**allocation)))
    except BaseException:
        if allocation is None:
            candidate=read(PRIVATE/'sessions.json').get(SESSION)
            if candidate and candidate.get('name')==SESSION and candidate['endpoint'] not in inventory:
                allocation=dict(endpoint=candidate['endpoint'])
        cleanup=release_owned(allocation) if allocation else dict(status='OWNERSHIP_UNKNOWN_NO_GUESSED_STOP')
        write(REPORT/'ALLOCATION_FAILURE.json',cleanup);raise


def _serve(a):
    l=read(PLAN/'SAVED_TIMING_LIFECYCLE.json')
    verify_prepared(l,read(PLAN/'SAVED_TIMING_RESOURCE_AUTHORIZATION.json'),time.time())
    exact_owner(a)
    archive=ROOT/l['bundle_relative_path'];remote='/content/drive/MyDrive/doastra_round2/mainline_pusht/timing_diagnostic_'+a['contract_id'][:16]
    child=None;log=None;dispatched=False;cloud=None;error=None;last_cost=0.
    stop_io=a['hard_deadline']-120
    try:
        while time.time()<a['hard_deadline']-210:
            now=time.time();exact_owner(a)
            require(not (LOCAL/'STOP_REQUEST').exists(),'Scoped manual stop requested; no replay')
            if now-last_cost>=30:
                balance,rate=usage(cli('usage',timeout=20));control=cost_control(a,balance,rate,time.time())
                write(LOCAL/'CONTROL.json',control,replace=True);write(REPORT/'ACCOUNT_GUARD.json',control,replace=True)
                require(control['continue_work'],'Finite account/lease stop')
                if mounted(a):cli('upload','-s',SESSION,(LOCAL/'CONTROL.json').relative_to(ROOT).as_posix(),
                                 '/content/pusht_saved_timing_control.json',timeout=25)
                last_cost=time.time()
            if not dispatched:
                require(time.time()<a['allocated_wall']+300,'Drive authorization300s bound')
                if mounted(a):
                    require(time.time()<a['hard_deadline']-450,'Insufficient deployment/native/closeout reserve')
                    for local,remote_path in [(archive,'/content/pusht_saved_timing_bundle.tar'),
                            (PLAN/'SAVED_TIMING_LIFECYCLE.json','/content/pusht_saved_timing_lifecycle.json'),
                            (LOCAL/'RUNTIME_AUTHORIZATION.json','/content/pusht_saved_timing_authorization.json')]:
                        cli('upload','-s',SESSION,local.relative_to(ROOT).as_posix(),remote_path,timeout=30)
                    log=(LOCAL/'execution.log').open('x')
                    child=subprocess.Popen(cmd('exec','-s',SESSION,'--timeout',str(max(1,int(a['hard_deadline']-time.time()-210))),
                        '--env','PUSHT_TIMING_LIFECYCLE_SHA='+sha(PLAN/'SAVED_TIMING_LIFECYCLE.json'),
                        '-f','scripts/colab_cli_20261020/cloud_saved_timing.py'),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    dispatched=True
                    write(REPORT/'DISPATCH.json',dict(pid=child.pid,endpoint=a['endpoint'],wall=time.time(),contract_id=a['contract_id']))
            elif child.poll() is not None:
                cloud=fetch('CLOUD_EXIT.json',remote,stop_io)
                if cloud is None:cloud=fetch('CLOUD_EXIT.json','/content/pusht_saved_timing_20261021_v1',stop_io)
                break
            time.sleep(2)
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if dispatched:
            if error or time.time()>=a['hard_deadline']-210:
                stop=dict(contract_id=a['contract_id'],endpoint=a['endpoint'],valid_until=a['hard_deadline'],
                          continue_work=False,reason='CONTROLLER_STOP_OR_LEASE_CLOSEOUT')
                write(LOCAL/'CONTROL_STOP.json',stop,replace=True)
                try:
                    cli('upload','-s',SESSION,(LOCAL/'CONTROL_STOP.json').relative_to(ROOT).as_posix(),
                        '/content/pusht_saved_timing_control.json',timeout=20)
                except Exception:pass
            for name in ('CLOUD_EXIT.json','DRIVE_PROBE.json','ENVIRONMENT_RESTORED.json','WORKER_DISPATCH.json',
                         'run/RESULT.json','run/OWNER_EXIT.json','run/NATIVE_LEDGER.json','run/OPENED.json'):
                (REPORT/name).parent.mkdir(parents=True,exist_ok=True)
                fetch(name,remote,stop_io)
        release=release_owned(a)
        write(REPORT/'CONTROLLER_EXIT.json',dict(status=release['status'],release=release,error=error,
            cloud_observed=cloud is not None,dispatched=dispatched,contract_id=a['contract_id'],
            wall=time.time(),formal_updates=0,other_owner_vms_controlled=False))
        if log:log.close()


def serve():
    a=read(LOCAL/'ALLOCATION.json')
    # Duplicate starts must not release the first controller's active machine.
    write(LOCAL/'CONTROLLER_OWNER.json',dict(pid=os.getpid(),wall=time.time(),endpoint=a['endpoint']))
    try:_serve(a)
    except BaseException as exc:
        if not (REPORT/'CONTROLLER_EXIT.json').exists():
            release=release_owned(a)
            write(REPORT/'CONTROLLER_EXIT.json',dict(status=release['status'],release=release,
                error_type=type(exc).__name__,reason='CONTROLLER_STARTUP_FAILURE',formal_updates=0))
        raise


def prepare():
    contract=read(PLAN/'SAVED_TIMING_DIAGNOSTIC_CONTRACT_REVISION003.json')
    bundle=read(ROOT/'reports/pusht_pool_a160_20261021_v1/attempt002/SAVED_TIMING_BUNDLE_REVISION003.json')
    l=dict(status='PREPARED_NOT_AUTHORIZED_NOT_LIFECYCLE_QUALIFIED',session=SESSION,
        diagnostic_contract_id=contract['contract_id'],bundle_relative_path=bundle['archive'],bundle_sha256=bundle['sha256'],
        source_sha256={n:sha(ROOT/'scripts/colab_cli_20261020'/n) for n in
            ('saved_timing_control.py','cloud_saved_timing.py','saved_timing_native.py','cli.py',
             'timing_cli.py','Colab_Timing_CLI.ps1','Launch_Timing_Diagnostic.ps1',
             'Launch_Timing_Diagnostic.bat','Mount_Timing_Diagnostic_Drive.bat',
             'Status_Timing_Diagnostic.bat','Monitor_Timing_Diagnostic.bat','Stop_Timing_Diagnostic.bat')},
        maximum_cpu_assignments=1,maximum_gpu_assignments=0,maximum_lease_seconds=900,
        native_seconds=180,maximum_shared_account_decrease_cu=.5,
        cloud_release='LocalWindowscontroller required; cloud self-release not implemented',
        persistence='Drive mount readback; provider/freshVM qualification unverified')
    l['lifecycle_id']=digest(l);write(PLAN/'SAVED_TIMING_LIFECYCLE.json',l)
    write(PLAN/'SAVED_TIMING_RESOURCE_AUTHORIZATION_PROPOSAL.json',dict(status='PROPOSAL_ONLY_NOT_AUTHORIZED',
        lifecycle_id=l['lifecycle_id'],contract_id=contract['contract_id'],maximum_cpu_assignments=1,
        maximum_gpu_assignments=0,maximum_lease_seconds=900,native_seconds=180,
        maximum_shared_account_decrease_cu=.5,direct_human_authorization_reference=None,
        allocation_authorization_expires_wall=None))
    print(json.dumps(l))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','allocate','serve','status','stop','monitor','release-unstarted']);a=p.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='allocate':allocate()
    elif a.mode=='serve':serve()
    elif a.mode=='release-unstarted':
        require(not (LOCAL/'CONTROLLER_OWNER.json').exists(),'Controller already claimed; request scoped stop instead')
        print(json.dumps(release_owned(read(LOCAL/'ALLOCATION.json'))))
    elif a.mode=='stop':
        require((LOCAL/'ALLOCATION.json').exists(),'No existing own allocation')
        (LOCAL/'STOP_REQUEST').touch(exist_ok=True)
        print('Stop requested. Diagnostic cannot resume; unfinished native work remains UNKNOWN.')
    elif a.mode=='monitor':
        import msvcrt
        print('READ ONLY: Q/Esc closes this monitor only. Other keys ignored.')
        last=None
        while True:
            values={n:read(REPORT/n) for n in ('ALLOCATION.json','DISPATCH.json','ACCOUNT_GUARD.json','CONTROLLER_EXIT.json') if (REPORT/n).exists()}
            if values!=last:print(json.dumps(values,indent=2));last=values
            for _ in range(20):
                if msvcrt.kbhit():
                    key=msvcrt.getwch()
                    if key in ('\x00','\xe0'):msvcrt.getwch()
                    elif key.lower()=='q' or key=='\x1b':return
                time.sleep(.1)
    else:
        for name in ('ALLOCATION.json','DISPATCH.json','ACCOUNT_GUARD.json','CONTROLLER_EXIT.json'):
            if (REPORT/name).exists():print(json.dumps(dict(file=name,**read(REPORT/name))))


if __name__=='__main__':main()
