import sys
from pathlib import Path
sys.dont_write_bytecode=True
_TASK=Path(__file__).resolve().parent
_ROOT=_TASK.parents[3]
_LEGACY=_ROOT/'reports/three_lines_completion_20261031/act/recovery026_native/input_visibility_diagnosis'
sys.path[:0]=[str(_LEGACY/'transport030'),str(_LEGACY),str(_ROOT)]
"""Reuse verified independent process launch and receiver for exact ACT030."""
import argparse, importlib.util, json, subprocess, time
from pathlib import Path
from provider030 import A,H,ROOT,PRIVATE,TX,read,put

def module():
    spec=importlib.util.spec_from_file_location('act030_verified_native_observer',A/'collect026.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.PRIVATE=PRIVATE;m.TX=TX;m.__file__=__file__
    def collect(output):
        path=ROOT/'reports/three_lines_completion_20261031/smolvla/recovery043_native/watch043.py'
        spec2=importlib.util.spec_from_file_location('act030_verified_requests_receiver',path)
        receiver=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(receiver)
        receiver.PRIVATE=PRIVATE;receiver.OUT=Path(output);receiver.collect()
    m.collect=collect;return m

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['launch','observe','collect']);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    m=module()
    if args.mode=='launch':m.launch(args.output);return
    assert (TX/'save/SAVE_RESPONSE.json').is_file();PRIVATE.mkdir(parents=True,exist_ok=True)
    if args.mode=='collect':m.collect(args.output);return
    deadline=time.monotonic()+2700;delay=45;last=None
    with (PRIVATE.parent/'OBSERVATIONS.jsonl').open('x',encoding='utf8') as stream:
        while time.monotonic()<deadline:
            try:
                r=subprocess.run([str(m.SDK),'-B',str(m.DNS),str(H/'provider030.py'),'snapshot'],cwd=ROOT,capture_output=True,timeout=150)
                if r.returncode:
                    (PRIVATE/'LAST_SNAPSHOT_FAILURE.stderr.private').write_bytes(r.stderr)
                    value=dict(provider_status='READ_ERROR',error_type='SnapshotProcessFailed',observed_epoch=time.time(),provider_mutations=0)
                else:value=json.loads(r.stdout.decode().splitlines()[-1])
            except Exception as exc:value=dict(provider_status='READ_ERROR',error_type=type(exc).__name__,observed_epoch=time.time(),provider_mutations=0)
            stream.write(json.dumps(value)+'\n');stream.flush();__import__('os').fsync(stream.fileno())
            status=value['provider_status']
            if status in ('COMPLETE','ERROR','CANCELLED'):m.collect(args.output);return
            delay=45 if status!=last else min(120,delay+15);last=status
            time.sleep(min(delay,max(0,deadline-time.monotonic())))
    put(PRIVATE.parent/'TIMEOUT.json',dict(status='FINITE_TIMEOUT_UNKNOWN_NO_RESEND',provider_mutations=0,observed_epoch=time.time()))

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        PRIVATE.parent.mkdir(parents=True,exist_ok=True)
        failure=PRIVATE.parent/'FAILURE.json'
        if not failure.exists():put(failure,dict(error_type=type(exc).__name__,provider_mutations=0,automatic_replay=False,observed_epoch=time.time()))
        raise

