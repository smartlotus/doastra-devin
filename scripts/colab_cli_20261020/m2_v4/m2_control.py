"""Sole Windows M2 lease controller; public T1 runs in an owned WSL child."""
from pathlib import Path
from datetime import datetime
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import traceback
import io

from scripts.colab_cli_20261020.m2_v4.m2_common import *
from scripts.colab_cli_20261020 import saved_timing_control as legacy

ENTRY = ROOT/'scripts/colab_cli_20261020/m2_v4/M2_CLI.ps1'
REMOTE = '/content/pusht_m2_collect_v4_20261021/'


def command(*args):
    return ['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ENTRY),*map(str,args)]


def cli(*args,timeout=60):
    started=time.time();error=None
    try:
        p=subprocess.run(command(*args),cwd=ROOT,capture_output=True,text=True,encoding='utf8',errors='replace',timeout=timeout)
        require(p.returncode==0,'Owned M2 CLI failed; inspect local operation trace')
        return p.stdout
    except BaseException as exc:
        error=type(exc).__name__;raise
    finally:
        REPORT.mkdir(parents=True,exist_ok=True)
        with (REPORT/'CLI_OPERATIONS.jsonl').open('a',encoding='utf8') as out:
            out.write(json.dumps(dict(op=args[0],started_wall=started,ended_wall=time.time(),timeout=timeout,error_type=error))+'\n')


def bind():
    legacy.SESSION,legacy.ENTRY=SESSION,ENTRY
    legacy.cli=cli


def verify_contract():
    c=read(PLAN/'EXECUTION_CONTRACT.json')
    require(c['contract_id']==digest({k:v for k,v in c.items() if k!='contract_id'}),'M2 contract content drift')
    for path,checksum in c['source_sha256'].items():require(sha(ROOT/path)==checksum,'Frozen M2 source drift:'+path)
    require(sha(PLAN/'NAMESPACE.json')==c['namespace_sha256'],'Namespace drift')
    require(sha(PLAN/'OBSERVATION_CONTRACT.json')==c['observation_contract_sha256'],'Observation contract drift')
    require(sha(PLAN/'T0.json')==c['t0_sha256'],'T0 drift')
    require(0 < c['maximum_lease_seconds'] <= 10800 and c['prior_lease_seconds']+c['maximum_lease_seconds'] <= c['cumulative_lease_cap_seconds']==14400 and c['maximum_shared_account_decrease_cu']==2
            and c['collection_active_wall_seconds']==7200 and len(c['collection_units'])==32,
            'Approved M2 scope differs')
    return c


def preflight():
    c=verify_contract()
    ticket=read(PLAN/'PUBLIC_TICKET.json')
    require(ticket['status']=='LAUNCH_ADMITTED_TO_ORIGINAL_OWNER' and ticket['task_id']=='M2_COLLECT'
            and ticket['owner_thread']==OWNER and ticket['contract_id']==c['contract_id']
            and ticket['maximum_cpu_assignments']==1 and ticket['maximum_gpu_assignments']==0
            and ticket['maximum_lease_seconds']==c['maximum_lease_seconds'] and ticket['maximum_shared_account_decrease_cu']==2
            and time.time()<ticket['allocation_authorization_expires_wall']
            and time.time()<=c['latest_allocation_epoch'],'Fresh M2 public ticket/day window required')
    quota_admission(ticket,c['capacity']['provider_required_free_bytes'])
    bootstrap=LOCAL/'private/bootstrap_access.json'
    value=read(bootstrap)
    short_credential(bootstrap,sha(bootstrap),time.time()+900)
    require(not any(key in value for key in ('refresh_token','client_secret')),'Master credentials forbidden on VM')
    return c


def raw_usage():
    # The Linux probe kills only its retained read-only CLI process groups.
    # Files, not inherited pipes, prevent a failed Windows parent from waiting
    # for unrelated descendant stdout. Two queries share one45s observation.
    nonce=str(time.time_ns())
    linux_root=subprocess.run(['wsl.exe','-d','Ubuntu-24.04','--exec','wslpath','-u',str(ROOT)],capture_output=True,text=True,timeout=10,check=True).stdout.strip()
    private=LOCAL/'private/budget_probe';private.mkdir(parents=True,exist_ok=True)
    stdout=private/(nonce+'.out');stderr=private/(nonce+'.err')
    began=time.time()
    with stdout.open('xb') as out,stderr.open('xb') as err:
        child=subprocess.Popen(['wsl.exe','-d','Ubuntu-24.04','--cd',linux_root,'--exec',
            linux_root+'/.runtime/colab_cli_20261020/venv/bin/python','-u','-B','-m',
            'scripts.colab_cli_20261020.m2_v4.budget_probe',nonce],cwd=ROOT,stdout=out,stderr=err)
        try:child.wait(timeout=43)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:child.wait(timeout=1)
            except subprocess.TimeoutExpired:pass
            raise TimeoutError('Budget observation45s host bound; no new work') from None
    ended=time.time()
    write(REPORT/'budget_receipts'/(nonce+'.json'),dict(host_before=began,host_after=ended,
        exit_code=child.returncode,raw_stdout=stdout.read_text(errors='replace') if child.returncode==0 else None,
        private_error_file=stderr.relative_to(ROOT).as_posix(),no_allocation_by_probe=True))
    require(child.returncode==0 and ended-began<=45,'Budget observation unavailable within45s')
    value=json.loads(stdout.read_text())
    require(value['status']=='EXACT_OFFICIAL_BUDGET_SAMPLE','Official raw budget sample missing')
    return value


def runtime_deadline(began,c):
    require(c['prior_lease_seconds']+c['maximum_lease_seconds']<=c['cumulative_lease_cap_seconds'],
            'Previous paid rental must stay inside cumulative cap')
    value=min(began+c['maximum_lease_seconds'],c['original_hard_deadline'])
    require(value>began,'Original absolute lease window expired')
    return value


def allocate():
    c=preflight();inventory=cli('sessions',timeout=45)
    require(SESSION not in read(legacy.PRIVATE/'sessions.json') and SESSION not in inventory,'Existing owned alias; no duplicate')
    sample=raw_usage();cost=cost_decision(sample,c['original_baseline_raw'],time.time(),c['initial_peak_shared_drawdown'])
    require(cost['allow_root'],'Fresh launch account does not fit root/closeout')
    write(LOCAL/'ALLOCATION_REQUEST.json',dict(contract_id=c['contract_id'],requested_wall=time.time(),maximum_assignments=1))
    began=time.time();allocation=None
    try:
        cli('new','-s',SESSION,timeout=90)
        candidate=read(legacy.PRIVATE/'sessions.json').get(SESSION)
        require(candidate and candidate['name']==SESSION and candidate['endpoint'] not in inventory,'New owned endpoint unresolved')
        allocation=dict(session=SESSION,endpoint=candidate['endpoint'],contract_id=c['contract_id'],
            allocated_wall=began,hard_deadline=runtime_deadline(began,c),baseline_raw=c['original_baseline_raw'],
            baseline_precision_source=PRECISION)
        write(LOCAL/'ALLOCATION.json',allocation);write(REPORT/'ALLOCATION.json',allocation)
        status=cli('status','-s',SESSION,timeout=45)
        require(candidate.get('accelerator')=='NONE' and 'Hardware: CPU' in status
                and candidate['endpoint'] in status,'Actual standard CPU not verified')
        auth=dict(allocation,maximum_cpu_assignments=1,maximum_gpu_assignments=0,maximum_lease_seconds=c['maximum_lease_seconds'],
                  maximum_shared_account_decrease_cu=2,authority='CURRENT_DISPATCH_R0_M2_COLLECT_CONDITIONAL_EXECUTION')
        write(LOCAL/'AUTHORIZATION.json',auth);write(REPORT/'RUNTIME_AUTHORIZATION.json',auth)
        print(json.dumps(dict(status='M2_CPU_ALLOCATED',**allocation)))
    except BaseException:
        if allocation is None:
            candidate=read(legacy.PRIVATE/'sessions.json').get(SESSION)
            if candidate and candidate['endpoint'] not in inventory:allocation=dict(endpoint=candidate['endpoint'])
        release=legacy.release_owned(allocation) if allocation else dict(status='OWNERSHIP_UNKNOWN_NO_GUESSED_STOP')
        write(REPORT/'ALLOCATION_FAILURE.json',release);raise


def payload(c,allocation,cost):
    files={remote:(ROOT/local).read_bytes() for remote,local in c['payload_sources'].items()}
    files.update({'EXECUTION_CONTRACT.json':(PLAN/'EXECUTION_CONTRACT.json').read_bytes(),
                  'AUTHORIZATION.json':(LOCAL/'AUTHORIZATION.json').read_bytes(),
                  'NAMESPACE.json':(PLAN/'NAMESPACE.json').read_bytes(),
                  'OBSERVATION_CONTRACT.json':(PLAN/'OBSERVATION_CONTRACT.json').read_bytes()})
    deploy='/content/m2_deployment/'
    config=dict(contract_path=deploy+'EXECUTION_CONTRACT.json',authorization_path=deploy+'AUTHORIZATION.json',
        namespace_path=deploy+'NAMESPACE.json',observation_contract_path=deploy+'OBSERVATION_CONTRACT.json',
        transport_path=deploy+'drive_transport.py',gate_path=deploy+'m2_gate.py',child_path=deploy+'m2_child.py',
        auditor_path=deploy+'m2_raw_audit.py',bootstrap_access_path='/content/m2_bootstrap_access.json',
        bootstrap_access_sha256=sha(LOCAL/'private/bootstrap_access.json'),
        heartbeat_paths=['/content/m2_heartbeat_A.json','/content/m2_heartbeat_B.json'],
        stop_path='/content/m2_STOP_'+c['contract_id'][:16]+'.json',
        payload_members={name:sha(ROOT/local) for name,local in c['payload_sources'].items()})
    config['payload_members'].update({name:digest_bytes(data) for name,data in files.items() if name not in config['payload_members']})
    raw=json.dumps(config,indent=2).encode();files['CONFIG.json']=raw
    target=LOCAL/'deployment.tar'
    with tarfile.open(target,'x') as archive:
        for name,data in files.items():
            require(name not in ('access.json','bootstrap_access.json'),'Credential in payload')
            item=tarfile.TarInfo(name);item.size=len(data);archive.addfile(item,io.BytesIO(data))
    require(target.stat().st_size<=256*1024,'Small deployment budget exceeded')
    write(LOCAL/'CONFIG.json',config)
    return target,digest_bytes(raw)


def digest_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def heartbeat(a,sequence,cost):
    value=message(dict(contract_id=a['contract_id'],endpoint=a['endpoint'],sequence=sequence,
        observed_wall=time.time(),valid_until=min(time.time()+300,a['hard_deadline']-600),cost=cost,
        stop_new_work=(LOCAL/'STOP_REQUEST').exists()))
    path=LOCAL/('HEARTBEAT_'+str(sequence%2)+'.json');write(path,value,replace=True)
    cli('upload','-s',SESSION,path.relative_to(ROOT).as_posix(),
        '/content/m2_heartbeat_'+('A' if sequence%2==0 else 'B')+'.json',timeout=30)


def helper(request,a):
    rqid=request['request_id']
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,80}',rqid) is not None,'Unsafe request identity')
    require(request['kind'] in {'qualify','root','salvage','final'},'Unknown T1 boundary')
    if request['kind']=='root':require(request['root'] in range(2036104000,2036104032),'Unregistered root')
    verify_message(request,a['contract_id'],a['endpoint'])
    rq=LOCAL/'private'/('request-'+rqid+'.json');response=LOCAL/'private'/('response-'+rqid+'.json')
    write(rq,request)
    linux_root=subprocess.run(['wsl.exe','-d','Ubuntu-24.04','--exec','wslpath','-u',str(ROOT)],
        capture_output=True,text=True,timeout=10,check=True).stdout.strip()
    relative=rq.relative_to(ROOT).as_posix();output=response.relative_to(ROOT).as_posix()
    log=(LOCAL/('auth-'+rqid+'.log')).open('x',encoding='utf8')
    child=subprocess.Popen(['wsl.exe','-d','Ubuntu-24.04','--cd',linux_root,'--exec',
        linux_root+'/.runtime/colab_cli_20261020/venv/bin/python','-u','-B','-m',
        'scripts.colab_cli_20261020.m2_v4.m2_auth_tick',linux_root+'/'+relative,linux_root+'/'+output],
        cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    return dict(child=child,log=log,request=request,response=response,deadline=min(time.time()+190,a['hard_deadline']-60))


def serve():
    a=read(LOCAL/'ALLOCATION.json')
    write(LOCAL/'CONTROLLER_OWNER.json',dict(pid=os.getpid(),wall=time.time(),endpoint=a['endpoint']))
    remote=None;auth_job=None;log=None;error=None;peak=read(PLAN/'EXECUTION_CONTRACT.json')['initial_peak_shared_drawdown'];sequence=0;served=set()
    try:
        c=verify_contract();legacy.exact_owner(a)
        sample=raw_usage();cost=cost_decision(sample,a['baseline_raw'],time.time(),peak);peak=cost['peak_drawdown']
        require(cost['continue_work'] and cost['allow_root'],'Initial exact budget/root reserve refused')
        archive,config_sha=payload(c,a,cost)
        for source,destination in [(archive,'/content/m2_payload.tar'),
                (LOCAL/'private/bootstrap_access.json','/content/m2_bootstrap_access.json')]:
            require(time.time()<a['allocated_wall']+300,'Bounded initial deployment300s')
            cli('upload','-s',SESSION,source.relative_to(ROOT).as_posix(),destination,timeout=60)
        heartbeat(a,sequence,cost)
        log=(LOCAL/'execution.log').open('x')
        remote=subprocess.Popen(command('exec','-s',SESSION,'--timeout',str(max(1,int(a['hard_deadline']-time.time()-60))),
            '--env','M2_CONFIG_SHA256='+config_sha,'-f','scripts/colab_cli_20261020/m2_v4/m2_entry.py'),
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        write(REPORT/'DISPATCH.json',dict(cli_pid=remote.pid,wall=time.time(),endpoint=a['endpoint'],contract_id=a['contract_id']))
        last=0.
        while remote.poll() is None and time.time()<a['hard_deadline']-600:
            legacy.exact_owner(a)
            now=time.time()
            if now-last>=30:
                sample=raw_usage();cost=cost_decision(sample,a['baseline_raw'],time.time(),peak);peak=cost['peak_drawdown']
                write(REPORT/'ACCOUNT_GUARD.json',dict(sample=sample,decision=cost),replace=True)
                require(cost['continue_work'],'Exact shared-account stop')
                sequence+=1;heartbeat(a,sequence,cost)
                try:
                    target=LOCAL/'REQUEST_OBSERVED.json'
                    cli('download','-s',SESSION,REMOTE+'REQUEST.json',target.relative_to(ROOT).as_posix(),timeout=15)
                    request=read(target);verify_message(request,a['contract_id'],a['endpoint'])
                    if request['request_id'] not in served and auth_job is None:
                        auth_job=helper(request,a);served.add(request['request_id'])
                except (ValueError,OSError,subprocess.TimeoutExpired):pass
                try:cli('download','-s',SESSION,REMOTE+'STATE.json',(REPORT/'STATE.json').relative_to(ROOT).as_posix(),timeout=10)
                except Exception:pass
                last=time.time()
            if auth_job is not None and (auth_job['child'].poll() is not None or time.time()>=auth_job['deadline']):
                if auth_job['child'].poll() is None:
                    # Only terminate the retained helper; cloud has not received admission.
                    auth_job['child'].terminate()
                if auth_job['response'].exists():t1=read(auth_job['response'])
                else:t1=dict(status='T1_HELPER_UNAVAILABLE',decision=dict(start_new_work=False,sync_allowed=False))
                sample=raw_usage();cost=cost_decision(sample,a['baseline_raw'],time.time(),peak);peak=cost['peak_drawdown']
                if not cost['continue_work']:t1['decision']['start_new_work']=False
                rqid=auth_job['request']['request_id']
                value=message(dict(contract_id=a['contract_id'],endpoint=a['endpoint'],request_id=rqid,
                    valid_until=min(time.time()+180,a['hard_deadline']-600),t1=t1,cost=cost,
                    stop_new_work=(LOCAL/'STOP_REQUEST').exists()))
                path=LOCAL/('RESPONSE_'+rqid+'.json');write(path,value)
                cli('upload','-s',SESSION,path.relative_to(ROOT).as_posix(),'/content/m2_response_'+rqid+'.json',timeout=30)
                write(REPORT/'t1_responses'/(rqid+'.json'),value)
                auth_job['log'].close();auth_job=None
            time.sleep(1)
    except BaseException as exc:
        error=type(exc).__name__;traceback.print_exc()
    finally:
        try:
            stop=LOCAL/'STOP_NATIVE.json';write(stop,dict(contract_id=a['contract_id'],endpoint=a['endpoint']),replace=True)
            cli('upload','-s',SESSION,stop.relative_to(ROOT).as_posix(),'/content/m2_STOP_'+a['contract_id'][:16]+'.json',timeout=20)
        except Exception:pass
        if remote is not None and remote.poll() is None:
            try:remote.wait(timeout=max(.01,min(360,a['hard_deadline']-180-time.time())))
            except subprocess.TimeoutExpired:pass
        for name in ['RESULT.json','OWNER_EXIT.json','OWNER.json','ENVIRONMENT_RESTORED.json',
                     'T1_QUALIFICATION.json','FINAL_PROVIDER_RECEIPT.json','FINAL_PERSISTENCE_ERROR.json','STATE.json']:
            if time.time()>=a['hard_deadline']-90:break
            try:cli('download','-s',SESSION,REMOTE+name,(REPORT/name).relative_to(ROOT).as_posix(),timeout=15)
            except Exception:pass
        try:release=legacy.release_owned(a)
        except BaseException as exc:release=dict(status='RELEASE_UNKNOWN',endpoint=a['endpoint'],error_type=type(exc).__name__)
        write(REPORT/'CONTROLLER_EXIT.json',dict(release=release,error_type=error,contract_id=a['contract_id'],
            peak_shared_drawdown=peak,own_exact_fee='UNKNOWN_SHARED_ACCOUNT',formal_updates=0,
            cloud_self_release='NOT_VERIFIED_WINDOWS_WSL_NETWORK_REQUIRED'))
        if log:log.close()
        if auth_job is not None:auth_job['log'].close()


def main():
    bind()
    mode=sys.argv[1]
    if mode=='preflight':preflight();print('M2 local frozen inputs and exact ticket admitted; no allocation yet')
    elif mode=='allocate':raise ValueError('Use the persistent launcher; foreground allocation is disabled')
    elif mode=='launch':
        # The detached bootstrap owns allocation AND execution. The interactive
        # launch cell no longer has a paid request awaiting its continued life.
        require((LOCAL/'LAUNCHER_OWNER.json').exists(),'Persistent pre-allocation owner missing')
        allocate()
        serve()
    elif mode=='serve':serve()
    elif mode=='startup-probe':raise RuntimeError('INTENTIONAL_REAL_M2_STARTUP_PROBE_NO_CLOUD')
    elif mode=='stop':require((LOCAL/'ALLOCATION.json').exists(),'No M2 allocation');(LOCAL/'STOP_REQUEST').touch(exist_ok=True)
    elif mode=='release-unstarted':
        require(not (LOCAL/'CONTROLLER_OWNER.json').exists(),'Controller claimed; use scoped stop')
        print(json.dumps(legacy.release_owned(read(LOCAL/'ALLOCATION.json'))))
    elif mode in ('status','monitor'):
        import msvcrt
        print('READ ONLY: Q/Esc closes monitor only; STOP uses the separate control.')
        last=None
        while True:
            value={}
            for p in REPORT.glob('*.json'):
                if p.name not in {'ALLOCATION.json','DISPATCH.json','STATE.json','ACCOUNT_GUARD.json','CONTROLLER_EXIT.json'}:continue
                try:value[p.name]=read(p)
                except (OSError,ValueError):value[p.name]={'observation':'READ_PENDING_OR_UNAVAILABLE'}
            if value!=last:print(json.dumps(value,indent=2));last=value
            if mode=='status':break
            for _ in range(20):
                if msvcrt.kbhit():
                    key=msvcrt.getwch()
                    if key in ('\x00','\xe0'):msvcrt.getwch()
                    elif key.lower()=='q' or key=='\x1b':return
                time.sleep(.1)
    else:raise ValueError('Unknown M2 control mode')


if __name__=='__main__':main()
