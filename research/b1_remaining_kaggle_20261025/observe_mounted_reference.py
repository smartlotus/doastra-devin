"""Bounded standalone observation of one submitted mounted reference.

No allocation, cancellation, restart or successor admission. A query failure or
observation deadline means unknown; it never means the cloud job has stopped.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha
from .accept_mounted_reference import source_identity,NOTEBOOK_SHA
from .provider_lifecycle import normalize_ref
from .reference_outputs import TERMINAL
from .segment_controller import _mutation_lock

ROOT=Path(__file__).resolve().parents[2]
SDK=ROOT/'.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe'


def query(ref,timeout):
    process=subprocess.run([str(SDK),'-B','-m','research.b1_remaining_kaggle_20261025.provider_snapshot',
        '--ref',ref],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=timeout)
    if process.returncode:raise RuntimeError('Provider snapshot unavailable')
    return json.loads(process.stdout)


def observe(prepared,submission_path,destination,*,seconds=2700,fetch=query,clock=time.monotonic,sleep=time.sleep):
    if type(seconds) is not int or not 0<seconds<=2700:raise ValueError('Bounded observation window required')
    prepared,submission_path,destination=map(Path,(prepared,submission_path,destination))
    if sha(prepared/'notebook.ipynb')!=NOTEBOOK_SHA:raise ValueError('Exact frozen notebook required')
    submission=read(submission_path);ref=normalize_ref(submission['ref'])
    destination.mkdir(parents=True,exist_ok=True)
    with _mutation_lock(destination/'OBSERVER.json'):
        # Existing attempts are inspected, not silently reset to another 2700s.
        if (destination/'INTENT.json').exists():raise FileExistsError('Existing observer; inspect its result before another observation')
        atomic(destination/'INTENT.json',dict(submission=submission,seconds=seconds,
            observed_utc=datetime.now(timezone.utc).isoformat(),notebook_sha256=NOTEBOOK_SHA,
            source_submission_sha256=sha(submission_path),automatic_replay=False))
        started=clock();delay=30;attempt=0
        with (destination/'OBSERVATIONS.jsonl').open('x',encoding='utf-8') as log:
            while clock()-started<seconds:
                remaining=seconds-(clock()-started)
                if remaining<=0:break
                row=dict(observed_utc=datetime.now(timezone.utc).isoformat(),attempt=attempt)
                try:value=fetch(ref,min(120,remaining))
                except (subprocess.TimeoutExpired,RuntimeError,ValueError,OSError) as error:
                    row.update(status='QUERY_UNKNOWN_NOT_TERMINAL',error_type=type(error).__name__)
                else:
                    atomic(destination/('SNAPSHOT_'+str(attempt)+'.json'),value)
                    try:source_identity(prepared,submission,value,require_complete=False)
                    except (ValueError,KeyError,TypeError) as error:
                        result=dict(status='IDENTITY_MISMATCH_NO_REPLAY',error_type=type(error).__name__,
                            cloud_state_unknown=True,resource_release_verified=False)
                        atomic(destination/'RESULT.json',result);return result
                    status_row=value.get('status')
                    status=status_row.get('status') if isinstance(status_row,dict) else None
                    if not isinstance(status,str) or not status:
                        status='QUERY_UNKNOWN_NOT_TERMINAL'
                    row['status']=status
                    if status in TERMINAL:
                        log.write(json.dumps(row)+'\n');log.flush()
                        atomic(destination/'TERMINAL_SNAPSHOT.json',value)
                        result=dict(status='TERMINAL_OBSERVED_NOT_ACCEPTED',provider_status=status,
                            resource_release_verified=False,formal_campaign_admitted=False)
                        atomic(destination/'RESULT.json',result);return result
                log.write(json.dumps(row)+'\n');log.flush();attempt+=1
                remaining=seconds-(clock()-started)
                if remaining>0:sleep(min(delay,remaining))
                delay=min(120,delay*2)
        result=dict(status='OBSERVATION_WINDOW_ENDED_CLOUD_STATE_UNKNOWN',resource_release_verified=False,
            automatic_replay=False)
        atomic(destination/'RESULT.json',result);return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['observe','download'])
    for name in ('prepared','submission','destination'):p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if a.action=='observe':result=observe(a.prepared,a.submission,a.destination)
    else:
        # Independent source check before invoking the SDK-only download process.
        submission=read(a.submission);value=query(normalize_ref(submission['ref']),120)
        source_identity(a.prepared,submission,value,require_complete=False)
        if value['status']['status'] not in TERMINAL:raise ValueError('Provider still active or unknown')
        try:
            process=subprocess.run([str(SDK),'-B','-m','research.b1_remaining_kaggle_20261025.reference_outputs',
                '--submission',a.submission,'--notebook',str(Path(a.prepared)/'notebook.ipynb'),
                '--destination',a.destination],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=600)
        except subprocess.TimeoutExpired:
            print(json.dumps(dict(status='DOWNLOAD_TIMEOUT_PARTIAL_RETAINED_NO_TASK_REPLAY')));return
        if process.returncode:raise RuntimeError('Download failed; preserve attempt, no task replay')
        result=json.loads(process.stdout)
    print(json.dumps(result))


if __name__=='__main__':main()
