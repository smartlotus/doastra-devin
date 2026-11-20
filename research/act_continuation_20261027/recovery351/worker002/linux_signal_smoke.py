"""Real Linux signal/descendant tests with CPU-only work and archive substitutes."""
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
from unittest.mock import patch
from types import ModuleType

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from research.act_time_mix_20261021.formal_v1.cloud_entry import linux_identity
from research.act_eval_suffix_kaggle_20261026.prospective_mainline001 import owned
# CPU-only fixture replaces scientific admission imports, not process control.
# Bare WSL lacks NumPy; no scientific validation is claimed or invoked here.
evidence_stub=ModuleType('research.act_continuation_20261027.recovery351.evidence')
def fixture_require(value,message):
    if not value:raise ValueError(message)
evidence_stub.require=fixture_require
evidence_stub.checked=lambda *args: (_ for _ in ()).throw(AssertionError('Scientific check not part of signal fixture'))
sys.modules[evidence_stub.__name__]=evidence_stub
production=ModuleType('research.act_continuation_20261027.recovery351.worker002.production')
production.validate=lambda *args: (_ for _ in ()).throw(AssertionError('Fixture validator must be explicit'))
sys.modules[production.__name__]=production
from research.act_continuation_20261027.recovery351.worker002 import supervisor
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files


def save(path,value):Path(path).write_text(json.dumps(value))


def child(base,stage,case):
    output=base/'work';terminal=base/'terminal'
    if stage=='work':
        (output/'RAW.txt').write_text('partial scientific substitute; no model/native/provider')
        if case=='during_work':
            grand=subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(20)'],start_new_session=True)
            save(base/'WORK_READY.json',dict(worker=linux_identity(os.getpid()),grandchild=linux_identity(grand.pid)))
            time.sleep(20)
    else:
        save(base/'CLOSEOUT_READY.json',linux_identity(os.getpid()))
        time.sleep(1 if case=='during_work' else 20)
        archive_files(terminal/'RETURN.tar',{'RAW.txt':output/'RAW.txt','SUPERVISOR_WORK_EXIT.json':output/'SUPERVISOR_WORK_EXIT.json'})


def driver(base,case):
    config=dict(output=str((base/'work').relative_to(ROOT)),terminal_output=str((base/'terminal').relative_to(ROOT)),closeout_reserve_seconds=4,stop_grace_seconds=.25)
    save(base/'CONFIG.json',config)
    scope=dict(started_wall=time.time(),budget=dict(wall_seconds=10))
    original=owned.supervise
    def dispatch(argv,*args,**kwargs):
        stage=argv[-1]
        return original([sys.executable,'-B',__file__,'child',str(base),stage,case],*args,**kwargs)
    error=None
    with patch.object(production,'validate',return_value=(scope,{},{})),patch.object(owned,'supervise',dispatch):
        try:supervisor.supervise(ROOT,base/'CONFIG.json')
        except RuntimeError as exc:error=str(exc)
    save(base/'DRIVER_RESULT.json',dict(error=error,descendants=owned.descendants()))


def run(base):
    base.mkdir(parents=True,exist_ok=False)
    assert ctypes.CDLL(None,use_errno=True).prctl(36,1,0,0,0)==0
    rows=[]
    for case in ('during_work','during_closeout'):
        folder=base/case;folder.mkdir();driver_process=None;identities=[]
        try:
            with (folder/'DRIVER.log').open('wb') as log:
                driver_process=subprocess.Popen([sys.executable,'-B',__file__,'driver',str(folder),case],stdout=log,stderr=log)
                identity=linux_identity(driver_process.pid)
                ready=folder/('WORK_READY.json' if case=='during_work' else 'CLOSEOUT_READY.json')
                end=time.monotonic()+5
                while not ready.exists() and time.monotonic()<end and driver_process.poll() is None:time.sleep(.02)
                value=json.loads(ready.read_text())
                identities=list(value.values()) if case=='during_work' else [value]
                owned.exact_signal(identity['pid'],identity['start_ticks'],signal.SIGTERM)
                # Repeated requests arrive while the closeout child is sleeping.
                if case=='during_work':
                    end=time.monotonic()+3
                    while not (folder/'CLOSEOUT_READY.json').exists() and time.monotonic()<end:time.sleep(.02)
                    for _ in range(3):owned.exact_signal(identity['pid'],identity['start_ticks'],signal.SIGTERM);time.sleep(.03)
                rc=driver_process.wait(timeout=8)
            assert rc==0,(case,(folder/'DRIVER.log').read_text())
            result=json.loads((folder/'DRIVER_RESULT.json').read_text());assert not result['descendants']
            terminal=json.loads((folder/'terminal/SUPERVISOR_TERMINAL.json').read_text())
            exit_record=json.loads((folder/'work/SUPERVISOR_WORK_EXIT.json').read_text());assert exit_record['writer_closure_confirmed']
            for item in identities:
                assert not Path('/proc/'+str(item['pid'])).exists(),item
            if case=='during_work':
                assert terminal['work_error']['type']=='SupervisorTermination' and terminal['closeout_error'] is None
                with tarfile.open(folder/'terminal/RETURN.tar') as archive:assert archive.extractfile('RAW.txt').read().startswith(b'partial')
            else:
                assert terminal['work_error'] is None and terminal['closeout_error']['type']=='SupervisorTermination'
                assert not (folder/'terminal/RETURN.tar').exists()
            rows.append(dict(case=case,passed=True,owned_descendants_remaining=0,terminal=terminal))
        finally:
            for item in identities:
                owned.exact_signal(item['pid'],item['start_ticks'],signal.SIGKILL)
                try:os.waitpid(item['pid'],os.WNOHANG)
                except ChildProcessError:pass
            if driver_process and driver_process.poll() is None:driver_process.kill();driver_process.wait()
    save(base/'RESULT.json',rows);print(json.dumps(rows))

if __name__=='__main__':
    mode=sys.argv[1];base=Path(sys.argv[2]).resolve()
    if mode=='driver':driver(base,sys.argv[3])
    elif mode=='child':child(base,sys.argv[3],sys.argv[4])
    else:run(base)
