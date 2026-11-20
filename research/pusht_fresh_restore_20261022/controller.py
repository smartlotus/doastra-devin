"""One persistent Windows owner; no artificial CU/time/day stop for this new job."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import traceback

from scripts.colab_cli_20261020.allocation_intent import record,read
from scripts.colab_cli_20261020.m2_v4.owner_identity import identity

ROOT=Path(__file__).resolve().parents[2]
PARENT_LOCAL=ROOT/'.runtime/pusht_min_train_20261021'
LOCAL=ROOT/'.runtime/pusht_fresh_restore_20261022/attempt001'
PLAN=ROOT/'plans/pusht_fresh_restore_20261022'
REPORT=ROOT/'reports/pusht_fresh_restore_20261022/attempt001'
WORK='/content/pusht_fresh_restore_20261022'


def command(*args):
    return [sys.executable,'-u','-B','-m','research.pusht_fresh_restore_20261022.sdk',*map(str,args)]


def sdk(*args):
    for attempt in range(2 if args[0]=='download' else 1):
        p=subprocess.run(command(*args),cwd=ROOT,capture_output=True,text=True,encoding='utf8',errors='replace')
        if not p.returncode:return p.stdout
        private=LOCAL/'private/operation_errors';private.mkdir(parents=True,exist_ok=True)
        error=p.stdout+'\n'+p.stderr
        (private/(str(time.time_ns())+'.log')).write_text(error,encoding='utf8')
        transient=any(name in error for name in ('SSLError','ReadTimeout','ConnectTimeout'))
        if args[0]!='download' or attempt==1 or not transient:
            raise RuntimeError('Owned SDK operation failed: '+args[0]+'; raw details retained privately')
        time.sleep(2)  # Only replay an idempotent read, never a payload or allocation.


def main():
    LOCAL.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    record(LOCAL/'OWNER.json',dict(identity(os.getpid()),role='PUSHT_MIN_TRAIN_PERSISTENT_OWNER',started_wall=time.time()))
    with (LOCAL/'controller.log').open('x',buffering=1,encoding='utf8') as log:
        from contextlib import redirect_stdout,redirect_stderr
        with redirect_stdout(log),redirect_stderr(log):run()


def run():
    allocation=None;remote=None;error=None
    try:
        sdk('allocate');allocation=read(LOCAL/'ALLOCATION.json');contract=read(PLAN/'CONTRACT.json')
        access=PARENT_LOCAL/'private/bootstrap_access.json'
        if read(access)['expires_at_epoch']<=time.time()+300:
            raise RuntimeError('Actual Drive credential cannot cover safe initial operations; no fabricated VM lease')
        public=ROOT/contract['transport_path'];cloud=ROOT/contract['cloud_source_path']
        sdk('upload',access.relative_to(ROOT).as_posix(),'/content/pusht_min_access.json')
        sdk('download','/content/pusht_min_access.json',(LOCAL/'private/access_readback.json').relative_to(ROOT).as_posix())
        if access.read_bytes()!=(LOCAL/'private/access_readback.json').read_bytes():raise ValueError('Actual private access upload readback differs')
        sdk('upload',public.relative_to(ROOT).as_posix(),'/content/pusht_min_transport.py')
        sdk('upload',cloud.relative_to(ROOT).as_posix(),'/content/pusht_min_cloud.py')
        sdk('upload',contract['driver_source_path'],'/content/pusht_min_driver.py')
        cfg=dict(storage_budget=contract['storage_budget'],parent_recovery=contract['parent_recovery'],parent_boot_id=contract['parent_boot_id'],parent_endpoint=contract['parent_endpoint'],parent_runtime_contract_id=contract['parent_runtime_contract_id'],work=WORK,transport_path='/content/pusht_min_transport.py',access_path='/content/pusht_min_access.json',
                 namespace=contract['namespace'],endpoint=allocation['endpoint'],environment=contract['environment'],bundle=contract['bundle'],
                 contract_id=contract['contract_id'],driver_source_path='/content/pusht_min_driver.py',
                 driver_source_sha256=contract['source_sha256'][contract['driver_source_path']])
        record(LOCAL/'CONFIG.json',cfg);sdk('upload',(LOCAL/'CONFIG.json').relative_to(ROOT).as_posix(),'/content/pusht_min_config.json')
        from hashlib import sha256
        script=LOCAL/'remote_entry.py'
        script.write_text("from pathlib import Path\nimport hashlib,runpy,sys\nPath('/content/pusht_min_access.json').chmod(0o600)\nassert hashlib.sha256(Path('/content/pusht_min_cloud.py').read_bytes()).hexdigest()=="+
            repr(sha256(cloud.read_bytes()).hexdigest())+"\nsys.argv=['/content/pusht_min_cloud.py','/content/pusht_min_config.json']\nrunpy.run_path(sys.argv[0],run_name='__main__')\n",encoding='utf8')
        with (LOCAL/'remote_exec.log').open('x',encoding='utf8') as out:
            remote=subprocess.Popen(command('exec',str(script)),
                                    cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
            record(REPORT/'DISPATCH.json',dict(cli_pid=remote.pid,endpoint=allocation['endpoint'],
                contract_id=contract['contract_id'],wall=time.time(),provider_VM_lease='NOT_EXPOSED_BY_INSTALLED_SDK',
                proxy_expiry_is_VM_lease=False))
            while remote.poll() is None:
                time.sleep(30)
                try:sdk('download',WORK+'/STATE.json',(REPORT/'STATE.json').relative_to(ROOT).as_posix())
                except Exception as exc:print('Read-only observation unavailable',type(exc).__name__,flush=True)
            if remote.returncode:print('Exec observation ended nonzero; reconcile actual files before claiming remote failure',flush=True)
        if remote.returncode and not (LOCAL/'CLOUD_EXECUTE_INTENT.json').exists():
            record(REPORT/'ENTRY_GATE_TERMINAL.json',dict(status='FAILED_BEFORE_CLOUD_PAYLOAD',
                   actual_model_loads=0,optimizer_updates=0,training_forward=0,wall=time.time(),
                   WSS_probe_returned=(LOCAL/'WSS_EXECUTION_PROBE.json').exists()))
            raise RuntimeError('Actual entry failed before cloud payload; preserve evidence and release')
        terminal=False
        while not terminal:
            try:
                sdk('download',WORK+'/STATE.json',(REPORT/'STATE.json').relative_to(ROOT).as_posix())
                terminal=read(REPORT/'STATE.json')['phase']=='FINISHED'
            except Exception as exc:
                print('Same-attempt outcome observation unavailable',type(exc).__name__,flush=True)
                try:
                    observation=json.loads(sdk('observe'))
                except Exception:observation=None
                if observation is not None:
                    if not observation['endpoint_present']:raise RuntimeError('Actual owned endpoint no longer present')
                    if observation['kernel_states'] and all(x=='idle' for x in observation['kernel_states']):
                        raise RuntimeError('Actual kernel idle without terminal result; preserve failure')
                time.sleep(60)
                continue
            if not terminal:time.sleep(30)
        for name in ('OWNER.json','LOCAL_RESULT.json','FINAL_PROVIDER_RECEIPT.json','PERSISTENCE_ERROR.json','FINAL.json'):
            try:sdk('download',WORK+'/'+name,(REPORT/name).relative_to(ROOT).as_posix())
            except Exception:pass
        if not (REPORT/'FINAL_PROVIDER_RECEIPT.json').exists():
            # Exact existing result archive, not a training replay or new allocation.
            try:sdk('download',WORK+'/final.tar',(LOCAL/'RECOVERED_FINAL.tar').relative_to(ROOT).as_posix())
            except Exception as exc:print('Fault save archive download unavailable',type(exc).__name__)
            raise RuntimeError('Actual terminal provider commit not verified; preserve failure/UNKNOWN')
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc));traceback.print_exc()
        if allocation is None and (LOCAL/'INTENT.json').exists():
            try:sdk('reconcile');allocation=read(LOCAL/'ALLOCATION.json')
            except Exception:pass
    finally:
        release={'status':'NO_PROVEN_OWNED_ENDPOINT_NO_GUESSED_STOP'}
        if allocation is not None:
            try:sdk('release');release=read(LOCAL/'RELEASE.json')
            except Exception as exc:release=dict(status='RELEASE_UNKNOWN',error_type=type(exc).__name__,endpoint=allocation['endpoint'])
        record(REPORT/'CONTROLLER_EXIT.json',dict(error=error,release=release,wall=time.time(),formal_updates=0,
            old_unknown_CPU_controlled=False,policy_mode='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS'))
        if error is None and release['status']=='RELEASE_CONFIRMED':
            try:
                sdk('verify-final');value=read(REPORT/'FINAL.json')
                passed=(value.get('local_training_pass') is True and value.get('actual_optimizer_updates')==1
                        and value.get('training_forward')==4 and value.get('terminal_provider_commit') is True)
                record(REPORT/'FINAL_ACCEPTANCE.json',dict(status='FRESH_VM_RESTORE_PASS' if passed else 'FRESH_VM_RESTORE_FAIL',
                    actual_model_loads=value.get('model_loads','UNKNOWN'),actual_optimizer_updates=value.get('actual_optimizer_updates','UNKNOWN'),
                    training_forward=value.get('training_forward','UNKNOWN'),formal_updates=0,
                    independent_post_release_readback=True,release=release,wall=time.time()))
            except Exception as exc:
                record(REPORT/'FINAL_READBACK_ERROR.json',dict(error_type=type(exc).__name__,release=release))


if __name__=='__main__':main()
