"""Local file-only Can Windows status/monitor and the existing scoped STOP."""
from pathlib import Path
import argparse,json,os,time
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/branch3_can_r2_20261020/can_windows_r4_host_20261022'
BINDING=REPORT/'HOST_BINDING_ACCESS_GENERATION002.json'
EXPECTED='d0545dd497c0b94ec1a3c30e6e5b4a3b0c4b73a672e39721e727132618366cee'

def read(path):
    if not path.exists():return None
    try:return json.loads(path.read_text(encoding='utf-8-sig'))
    except (json.JSONDecodeError,OSError):return {'status':'LOCAL_FILE_UNAVAILABLE_RECHECK_NOT_WORKER_FAILURE'}

def run_path():
    import hashlib
    if hashlib.sha256(BINDING.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('Exact selected Can binding differs')
    b=read(BINDING)
    if b['owner_thread']!='01a15680-b37d-7193-9190-f5410765f9a7' or b['scope']!='CAN-WIN-DIAG-R4-HOST':raise ValueError('Wrong Can owner/scope')
    path=Path(b['run_dir']).resolve();path.relative_to(REPORT.resolve())
    return path

def snapshot():
    run=run_path();observations=[]
    if run.is_dir():
        observations=[p for p in run.glob('OBSERVATION_*.json') if p.stem.removeprefix('OBSERVATION_').isdigit()]
    latest=max(observations,key=lambda p:int(p.stem.removeprefix('OBSERVATION_'))) if observations else None
    view=read(latest) if latest else {};view=view or {};files=view.get('files',{})
    outcome=files.get('SUPERVISOR_RESULT.json',{}).get('outcome',{})
    result=outcome.get('native_result',{})
    return dict(scope='Can four-reset/one-control diagnostic only',read_only=True,local_observed_epoch=time.time(),
      run_dir=str(run),run_exists=run.exists(),guard_record=read(run/'guard/OWNER.json'),
      assignment_intent=read(run/'INTENT.json'),assignment=read(run/'BINDING.json'),
      compute_dispatch_intent=read(run/'COMPUTE_DISPATCH_INTENT.json'),
      remote_observed_epoch=view.get('epoch'),remote_identity=files.get('HOST_REMOTE_IDENTITY.json'),
      diagnostic_status=result.get('status'),completed=result.get('completed'),controls_completed=result.get('controls_completed'),
      native_confirmed_counts=result.get('native_counts',{}).get('confirmed'),
      persistence=files.get('PERSISTENCE_RESULT.json'),remote_exit=files.get('OWNER_EXIT.json'),
      controller_final=read(run/'CONTROLLER_FINAL.json'),guard_final=read(run/'guard/FINAL.json'),
      acceptance=read(run/'FINAL_ACCEPTANCE.json'),full_C1='UNQUALIFIED_BY_THIS_DIAGNOSTIC',optimizer_updates=0,
      note='Recorded identities/intent are not claims of current liveness or scientific success')

def stop():
    run=run_path()
    if not run.is_dir():raise ValueError('No allocated run to stop; launch remains a separate action')
    final=read(run/'CONTROLLER_FINAL.json') or {}
    if final.get('release',{}).get('status')=='RELEASE_CONFIRMED':
        print('This exact run is already closed and released; no STOP file written');return
    if not (run/'guard/OWNER.json').is_file():raise ValueError('No exact retained guard receipt')
    target=run/'STOP'
    if target.exists():print('Existing scoped STOP retained');return
    with target.open('x',encoding='utf8') as f:
        f.write('Can Windows diagnostic owner STOP\n');f.flush();os.fsync(f.fileno())
    print('Scoped STOP requested; existing guard owns save/release and terminal confirmation')

def monitor():
    import msvcrt
    while True:
        print('\033[2J\033[H'+json.dumps(snapshot(),ensure_ascii=False,indent=2)+'\nQ/Esc closes this read-only monitor.',flush=True)
        end=time.monotonic()+2
        while time.monotonic()<end:
            if msvcrt.kbhit():
                key=msvcrt.getwch()
                if key in ('\x00','\xe0'):msvcrt.getwch()
                elif key.lower()=='q' or key=='\x1b':return
            time.sleep(.05)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['status','monitor','stop']);a=p.parse_args()
    if a.operation=='status':print(json.dumps(snapshot(),ensure_ascii=False,indent=2))
    elif a.operation=='monitor':monitor()
    else:stop()
