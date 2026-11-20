"""Single independent MX controller; reuse SDK/Drive and confirm exact release."""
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
PLAN=ROOT/'plans/act_time_mix_20261021'
REPORT=ROOT/'reports/act_time_mix_20261021'
LOCAL=REPORT/'local/execution'
WORK='/content/mx01_min_20261021'


def command(*args):
    linux='/mnt/c/Users/28389/Desktop/doastraforgpt'
    return ['wsl.exe','-d','Ubuntu-24.04','--cd',linux,'--exec',linux+'/.runtime/colab_cli_20261020/venv/bin/python',
        '-B','-m','research.act_time_mix_20261021.sdk',*map(str,args)]


def sdk(*args):
    p=subprocess.run(command(*args),cwd=ROOT,text=True,capture_output=True,encoding='utf8',errors='replace')
    if p.returncode:
        private=LOCAL/'private/errors';private.mkdir(parents=True,exist_ok=True)
        (private/(str(time.time_ns())+'.log')).write_text(p.stdout+'\n'+p.stderr,encoding='utf8')
        raise RuntimeError('MX SDK '+args[0]+' failed; details retained privately')
    return p.stdout


def run():
    allocation=None;error=None
    try:
        # Own public grant/source checks happen before allocation inside SDK.
        c=read(PLAN/'CONTRACT.json')
        access=LOCAL/'private/bootstrap_access.json'
        if read(access)['expires_at_epoch']<=time.time()+900:
            raise RuntimeError('Actual initial access validity insufficient before allocation')
        sdk('allocate');allocation=read(LOCAL/'ALLOCATION.json')
        for local,remote in ((access,'/content/mx_access.json'),(ROOT/c['transport_path'],'/content/mx_transport.py'),
            (ROOT/'research/act_time_mix_20261021/bootstrap.py','/content/mx_bootstrap.py')):
            sdk('upload',local.relative_to(ROOT).as_posix(),remote)
        sdk('download','/content/mx_access.json',(LOCAL/'private/access_readback.json').relative_to(ROOT).as_posix())
        if access.read_bytes()!=(LOCAL/'private/access_readback.json').read_bytes():raise ValueError('Private credential transfer differs')
        cfg=dict(work_root=WORK,transport_path='/content/mx_transport.py',access_path='/content/mx_access.json',
            namespace=c['namespace'],line_id=c['line_id'],endpoint=allocation['endpoint'],environment=c['environment'],
            bundle=c['bundle'],storage=c['storage'])
        record(LOCAL/'CONFIG.json',cfg)
        sdk('upload',(LOCAL/'CONFIG.json').relative_to(ROOT).as_posix(),'/content/mx_config.json')
        from hashlib import sha256
        entry=LOCAL/'entry.py';entry.write_text("from pathlib import Path\nimport hashlib,runpy,sys\nassert hashlib.sha256(Path('/content/mx_bootstrap.py').read_bytes()).hexdigest()=="+
            repr(sha256((ROOT/'research/act_time_mix_20261021/bootstrap.py').read_bytes()).hexdigest())+
            "\nsys.argv=['/content/mx_bootstrap.py','/content/mx_config.json']\nrunpy.run_path(sys.argv[0],run_name='__main__')\n",encoding='utf8')
        with (LOCAL/'remote_exec.log').open('x',encoding='utf8') as log:
            child=subprocess.Popen(command('exec','/mnt/c/Users/28389/Desktop/doastraforgpt/'+entry.relative_to(ROOT).as_posix()),cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT)
            record(REPORT/'DISPATCH.json',dict(endpoint=allocation['endpoint'],contract_id=c['contract_id'],
                child_pid=child.pid,wall=time.time(),scope='MX01_ENGINEERING_TWO_ARMS_3_PLUS_1_NOT_FORMAL'))
            while child.poll() is None:
                time.sleep(30)
                try:sdk('download',WORK+'/STATE.json',(REPORT/'STATE.json').relative_to(ROOT).as_posix())
                except Exception:pass
        # Reconcile terminal state; an exec transport exit is not proof of worker exit.
        while True:
            try:
                sdk('download',WORK+'/STATE.json',(REPORT/'STATE.json').relative_to(ROOT).as_posix())
                if read(REPORT/'STATE.json')['phase']=='FINISHED':break
            except Exception:pass
            try:observation=json.loads(sdk('observe'))
            except Exception:
                time.sleep(60);continue
            if not observation['endpoint_present']:raise RuntimeError('Owned endpoint disappeared; preserve UNKNOWN')
            if observation['kernel_states'] and all(x=='idle' for x in observation['kernel_states']):
                raise RuntimeError('Kernel idle without terminal state')
            time.sleep(30)
        for src,dest in [('BOOT_PROVIDER.json','BOOT_PROVIDER.json'),('BOOT_FAILURE.json','BOOT_FAILURE.json'),
            ('job/RESULT.json','TRAINING_RESULT.json'),('job/EVIDENCE_PROVIDER.json','EVIDENCE_PROVIDER.json')]:
            try:sdk('download',WORK+'/'+src,(REPORT/dest).relative_to(ROOT).as_posix())
            except Exception:pass
        if not (REPORT/'EVIDENCE_PROVIDER.json').is_file():raise RuntimeError('Actual MX training evidence not provider committed')
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc));traceback.print_exc()
        if allocation is None and (LOCAL/'INTENT.json').exists():
            try:sdk('reconcile');allocation=read(LOCAL/'ALLOCATION.json')
            except Exception:pass
    finally:
        release=dict(status='NO_PROVEN_OWNED_ENDPOINT_NO_GUESSED_STOP')
        if allocation is not None:
            try:sdk('release');release=read(LOCAL/'RELEASE.json')
            except Exception as exc:release=dict(status='RELEASE_UNKNOWN',type=type(exc).__name__,endpoint=allocation['endpoint'])
        record(REPORT/'CONTROLLER_EXIT.json',dict(error=error,release=release,wall=time.time(),formal_updates=0))
        if error is None and release['status']=='RELEASE_CONFIRMED':
            verify=LOCAL/'independent_readback.py'
            verify.write_text('''from pathlib import Path
import importlib.util,json
root=Path.cwd();c=json.loads((root/'plans/act_time_mix_20261021/CONTRACT.json').read_text())
s=importlib.util.spec_from_file_location('mx_readback',root/c['transport_path']);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
report=root/'reports/act_time_mix_20261021';r=json.loads((report/'EVIDENCE_PROVIDER.json').read_text())
api=m.DriveAPI(m.LocalAuth());assert api.verify_bytes(r['file_id'],r['sha256'],r['bytes'])==r['bytes']
v=json.loads((report/'TRAINING_RESULT.json').read_text())
for receipt in v['receipts']:assert api.verify_bytes(receipt['file_id'],receipt['sha256'],receipt['bytes'])==receipt['bytes']
print(json.dumps(dict(status='FULL_SHA_POST_RELEASE_EVIDENCE_AND_ALL_STATE_READBACK',checkpoint_receipts=len(v['receipts']))))
''',encoding='utf8')
            # Reuse installed CLI Python, without configuring another SDK session.
            cmd=command('inventory');cmd=cmd[:cmd.index('-m')]+['-B',str('/mnt/c/Users/28389/Desktop/doastraforgpt/'+verify.relative_to(ROOT).as_posix())]
            p=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,encoding='utf8',errors='replace')
            if p.returncode==0:
                evidence=json.loads(p.stdout);record(REPORT/'INDEPENDENT_READBACK.json',evidence)
                result=read(REPORT/'TRAINING_RESULT.json');calls=result['calls']
                passed=(result['status']=='MX01_MINIMAL_LOOP_PROVIDER_SAVED_PENDING_RELEASE' and
                    calls==dict(current_forward=8,anchor_forward=8,backward=8,optimizer_returned=8))
                record(REPORT/'FINAL_ACCEPTANCE.json',dict(status='MINIMAL_TRAINING_LOOP_PASS' if passed else 'MINIMAL_TRAINING_LOOP_FAIL',
                    actual_call_counts=calls,release=release,independent_readback=evidence,formal_updates=0,native_rollouts=0))
            else:record(REPORT/'READBACK_FAILED.json',dict(status='POST_RELEASE_READBACK_FAILED',returncode=p.returncode))


def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    record(LOCAL/'OWNER.json',dict(identity(os.getpid()),role='MX01_PERSISTENT_OWNER',wall=time.time()))
    from contextlib import redirect_stdout,redirect_stderr
    with (LOCAL/'controller.log').open('x',encoding='utf8',buffering=1) as log:
        with redirect_stdout(log),redirect_stderr(log):run()


if __name__=='__main__':main()
