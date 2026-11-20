"""Sole independent Windows controller for the reviewed CPU32 scope."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from . import sdk as adapter
from .runtime.m2_common import read,write,sha,require,message,verify_message
from scripts.colab_cli_20261020.m2_v4.owner_identity import identity

ROOT,PLAN,LOCAL,REPORT=adapter.ROOT,adapter.PLAN,adapter.LOCAL,adapter.REPORT
REMOTE='/content/pusht_data_extension_20261022/'
DEPLOY='/content/ext32_deployment/'


def command(*args):
    return [sys.executable,'-u','-B','-m','research.pusht_data_extension_20261022.sdk',*map(str,args)]


def sdk(*args):
    for attempt in range(2 if args[0]=='download' else 1):
        try:
            result=subprocess.run(command(*args),cwd=ROOT,capture_output=True,text=True,
                                  encoding='utf8',errors='replace',timeout=45 if args[0] in ('upload','download') else 90)
            if result.returncode==0:return result.stdout
            error=result.stdout+'\n'+result.stderr
        except subprocess.TimeoutExpired:
            error='OWNED_SDK_TIMEOUT_OUTCOME_NOT_REPLAYED'
        path=LOCAL/'private/errors'/(str(time.time_ns())+'.log');path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(error,encoding='utf8')
        transient=any(x in error for x in ('SSLError','ReadTimeout','ConnectTimeout'))
        if args[0]!='download' or attempt==1 or not transient:raise RuntimeError('Own SDK operation unavailable: '+args[0])
        time.sleep(2)


def build_payload(c,a,bootstrap):
    files={name:(ROOT/source).read_bytes() for name,source in c['payload_sources'].items()}
    auth=dict(contract_id=c['contract_id'],endpoint=a['endpoint'],allocated_wall=a['requested_wall'],
              maximum_cpu_assignments=1,maximum_gpu_assignments=0,hard_deadline=None,policy_mode=c['policy_mode'])
    files.update({'EXECUTION_CONTRACT.json':(PLAN/'EXECUTION_CONTRACT.json').read_bytes(),
        'AUTHORIZATION.json':json.dumps(auth,indent=2).encode(),
        'NAMESPACE.json':(PLAN/'NAMESPACE.json').read_bytes(),
        'OBSERVATION_CONTRACT.json':(PLAN/'OBSERVATION_CONTRACT.json').read_bytes(),
        'HISTORY.json':(PLAN/'HISTORY_160.json').read_bytes()})
    cfg=dict(contract_path=DEPLOY+'EXECUTION_CONTRACT.json',authorization_path=DEPLOY+'AUTHORIZATION.json',
        namespace_path=DEPLOY+'NAMESPACE.json',observation_contract_path=DEPLOY+'OBSERVATION_CONTRACT.json',
        history_path=DEPLOY+'HISTORY.json',transport_path=DEPLOY+'drive_transport.py',
        gate_path=DEPLOY+'m2_gate.py',child_path=DEPLOY+'m2_child.py',auditor_path=DEPLOY+'m2_raw_audit.py',
        bootstrap_access_path='/content/m2_bootstrap_access.json',bootstrap_access_sha256=sha(bootstrap),
        heartbeat_paths=['/content/ext32_heartbeat_A.json','/content/ext32_heartbeat_B.json'],
        stop_path='/content/ext32_STOP_'+c['contract_id'][:16]+'.json',
        payload_members={name:hashlib.sha256(data).hexdigest() for name,data in files.items()})
    config=json.dumps(cfg,indent=2).encode();files['CONFIG.json']=config
    archive=LOCAL/'deployment.tar'
    with tarfile.open(archive,'x') as tf:
        for name,data in files.items():
            item=tarfile.TarInfo(name);item.size=len(data);tf.addfile(item,io.BytesIO(data))
    require(archive.stat().st_size<=1024**2,'Small source/history payload exceeds1MiB')
    write(LOCAL/'CONFIG.json',cfg)
    return archive,hashlib.sha256(config).hexdigest()


def heartbeat(c,a,sequence):
    value=message(dict(contract_id=c['contract_id'],endpoint=a['endpoint'],sequence=sequence,
        observed_wall=time.time(),valid_until=time.time()+300,
        cost=dict(continue_work=True,allow_root=True,policy='NO_USER_CAP',own_exact_fee='UNKNOWN_SHARED_ACCOUNT'),
        stop_new_work=(LOCAL/'STOP_REQUEST').exists()))
    path=LOCAL/('HEARTBEAT_'+str(sequence%2)+'.json');write(path,value,replace=True)
    sdk('upload',path,'/content/ext32_heartbeat_'+('A' if sequence%2==0 else 'B')+'.json')


def serve_request(c,a,request):
    from .access_tick import serve
    result=serve(request,a,c,LOCAL,sdk)
    response=message(dict(contract_id=c['contract_id'],endpoint=a['endpoint'],request_id=request['request_id'],
        valid_until=time.time()+180,t1=result,cost=dict(continue_work=True,allow_root=True,policy='NO_USER_CAP'),
        stop_new_work=(LOCAL/'STOP_REQUEST').exists()))
    path=LOCAL/'responses'/(request['request_id']+'.json');write(path,response)
    sdk('upload',path,'/content/m2_response_'+request['request_id']+'.json')


def fault_closeout(c,a):
    """Tell this exact worker to preserve a failed prefix, then await its terminal."""
    stop=LOCAL/'FAULT_STOP.json'
    write(stop,dict(contract_id=c['contract_id'],endpoint=a['endpoint'],requested_wall=time.time(),mode='FAULT_PRESERVE_UNKNOWN'))
    try:sdk('upload',stop,'/content/ext32_STOP_'+c['contract_id'][:16]+'.json')
    except Exception:pass  # Existing heartbeat expiry also closes owned native work.
    end=time.monotonic()+600
    while time.monotonic()<end:
        try:
            sdk('download',REMOTE+'TERMINAL.json',LOCAL/'FAULT_TERMINAL.json')
            require(read(LOCAL/'FAULT_TERMINAL.json')['contract_id']==c['contract_id'],'Different fault terminal')
            for name in ('RESULT.json','OWNER.json','OWNER_EXIT.json','FINAL_PROVIDER_RECEIPT.json','TERMINAL.json'):
                try:sdk('download',REMOTE+name,REPORT/name)
                except Exception:pass
            return 'TERMINAL_RECONCILED'
        except Exception:
            try:
                if not json.loads(sdk('observe'))['endpoint_present']:return 'PROVIDER_ENDPOINT_GONE'
            except Exception:pass
        time.sleep(15)
    return 'TERMINAL_UNKNOWN_AFTER_BOUNDED_FAULT_CLOSEOUT'


def run():
    allocation=None;remote=None;error=None
    try:
        c=adapter.grant()
        from scripts.colab_maintenance_20261021.storage.mainline_access_v2 import export_mainline
        audit=export_mainline(LOCAL/'private/BOOTSTRAP_EXPORT.json',minimum=3500)
        require(audit['status']=='MAINLINE_ACCESS_V2_READY','Existing bootstrap credential unavailable')
        bootstrap=LOCAL/'private/bootstrap_access.json';data=Path(audit['access_path']).read_bytes()
        require(hashlib.sha256(data).hexdigest()==audit['access_sha256'],'Bootstrap snapshot changed')
        bootstrap.write_bytes(data)
        sdk('allocate');allocation=read(LOCAL/'ALLOCATION.json')
        archive,config_sha=build_payload(c,allocation,bootstrap)
        sdk('upload',bootstrap,'/content/m2_bootstrap_access.json')
        check=LOCAL/'private/bootstrap_readback.json';sdk('download','/content/m2_bootstrap_access.json',check)
        require(sha(check)==sha(bootstrap),'Actual bootstrap private readback differs')
        sdk('upload',archive,'/content/ext32_deployment.tar')
        script=LOCAL/'remote_entry.py'
        script.write_text("from pathlib import Path\nimport hashlib,tarfile,sys,os,runpy\n"
            "p=Path('/content/ext32_deployment.tar')\n"
            "if hashlib.sha256(p.read_bytes()).hexdigest()!="+repr(sha(archive))+":raise ValueError('Deployment bytes differ')\n"
            "root=Path('/content/ext32_deployment');root.mkdir(exist_ok=False)\n"
            "with tarfile.open(p) as tf:\n for member in tf:\n  name=Path(member.name)\n"
            "  if name.is_absolute() or '..' in name.parts or not member.isfile():raise ValueError('Unsafe deployment member')\n"
            "  target=root/name\n  with tf.extractfile(member) as source,target.open('xb') as out:out.write(source.read())\n"
            "sys.path.insert(0,str(root));os.environ['M2_CONFIG_SHA256']="+repr(config_sha)+"\n"
            "sys.argv=[str(root/'m2_collect_cloud.py'),str(root/'CONFIG.json')]\nrunpy.run_path(sys.argv[0],run_name='__main__')\n",encoding='utf8')
        sequence=0;heartbeat(c,allocation,sequence);served=set()
        with (LOCAL/'remote_exec.log').open('x',encoding='utf8') as log:
            remote=subprocess.Popen(command('exec',script),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            write(REPORT/'DISPATCH.json',dict(cli_pid=remote.pid,endpoint=allocation['endpoint'],contract_id=c['contract_id'],wall=time.time()))
            while True:
                if remote.poll() is not None and not (LOCAL/'CLOUD_EXECUTE_INTENT.json').exists():
                    raise RuntimeError('Entry failed before native payload')
                try:
                    sdk('download',REMOTE+'TERMINAL.json',LOCAL/'TERMINAL_OBSERVED.json')
                    terminal=read(LOCAL/'TERMINAL_OBSERVED.json')
                    require(terminal['contract_id']==c['contract_id'],'Terminal belongs to another scope')
                    break
                except RuntimeError:pass
                sequence+=1
                try:heartbeat(c,allocation,sequence)
                except RuntimeError:pass
                try:
                    sdk('download',REMOTE+'REQUEST.json',LOCAL/'REQUEST_OBSERVED.json')
                    request=read(LOCAL/'REQUEST_OBSERVED.json');verify_message(request,c['contract_id'],allocation['endpoint'])
                    if request['request_id'] not in served:
                        served.add(request['request_id']);serve_request(c,allocation,request)
                except RuntimeError:pass
                try:sdk('download',REMOTE+'STATE.json',REPORT/'STATE.json')
                except RuntimeError:pass
                if remote.poll() is not None:
                    observed=json.loads(sdk('observe'))
                    if not observed['endpoint_present']:raise RuntimeError('Exact VM disappeared; preserve UNKNOWN')
                    if observed['kernel_states'] and all(x=='idle' for x in observed['kernel_states']):
                        raise RuntimeError('Cloud entry returned without a terminal receipt')
                time.sleep(15)
        for name in ('RESULT.json','OWNER.json','OWNER_EXIT.json','FINAL_PROVIDER_RECEIPT.json','T1_QUALIFICATION.json','ENVIRONMENT_RESTORED.json','TERMINAL.json'):
            try:sdk('download',REMOTE+name,REPORT/name)
            except RuntimeError:pass
        try:sdk('download',REMOTE+'qualification/RESULT.json',REPORT/'SOURCE_QUALIFICATION.json')
        except RuntimeError:pass
        require((REPORT/'RESULT.json').exists(),'Actual final denominator unavailable')
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc))
        if allocation is None and (LOCAL/'INTENT.json').exists():
            try:sdk('reconcile');allocation=read(LOCAL/'ALLOCATION.json')
            except Exception:pass
        if allocation is not None and (LOCAL/'CLOUD_EXECUTE_INTENT.json').exists():
            try:error['fault_closeout']=fault_closeout(c,allocation)
            except Exception as close_error:error['fault_closeout_error']=type(close_error).__name__
    finally:
        release=dict(status='NO_PROVEN_OWNED_ENDPOINT_NO_GUESSED_STOP')
        if allocation is not None:
            try:sdk('release');release=read(LOCAL/'RELEASE.json')
            except Exception:release=dict(status='RELEASE_UNKNOWN',endpoint=allocation['endpoint'])
        if remote is not None and remote.poll() is None and release['status']=='RELEASE_CONFIRMED':
            remote.terminate();remote.wait(timeout=10)
        write(REPORT/'CONTROLLER_EXIT.json',dict(error=error,release=release,wall=time.time(),formal_updates=0))
        if (REPORT/'FINAL_PROVIDER_RECEIPT.json').exists() and release['status']=='RELEASE_CONFIRMED':
            try:sdk('verify-final')
            except Exception as exc:write(REPORT/'FINAL_READBACK_ERROR.json',dict(error_type=type(exc).__name__))


def main():
    LOCAL.mkdir(parents=True,exist_ok=True);(LOCAL/'private').mkdir(exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    write(LOCAL/'OWNER.json',dict(identity(os.getpid()),role='PUSHT_DATA32_PERSISTENT_OWNER',started_wall=time.time()))
    from contextlib import redirect_stdout,redirect_stderr
    with (LOCAL/'controller.log').open('x',encoding='utf8',buffering=1) as log:
        with redirect_stdout(log),redirect_stderr(log):run()


if __name__=='__main__':main()
