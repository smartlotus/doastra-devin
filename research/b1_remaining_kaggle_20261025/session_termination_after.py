"""One independent bounded source/status read after a persisted-log probe failure."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from . import session_termination_probe as probe

ORIGINALS=('INTENT.json','REQUEST.json','HTTP.json','LOG_TRANSPORT.json',
           'RESPONSE.private.json','BEFORE.private.json','ERROR.json')


def originals(directory):
    error=json.loads((directory/'ERROR.json').read_text())
    if not error.get('phase','').startswith('AFTER_SNAPSHOT'):
        raise ValueError('Only original after-snapshot failure may be supplemented')
    if (directory/'RESULT.json').exists():raise ValueError('Original probe already completed')
    return {name:probe.hash_file(directory/name) for name in ORIGINALS}


def observe(snapshot,submission,notebook,directory,dest):
    start=time.monotonic();intent=json.loads((dest/'INTENT.json').read_text())
    if intent['originals']!=originals(directory):raise ValueError('Original probe changed')
    value=snapshot(submission['ref']);probe.save(dest/'AFTER.private.json',value)
    probe.exact(value,submission,notebook)
    elapsed=time.monotonic()-start
    if elapsed>=60:raise TimeoutError('Independent after deadline')
    if intent['originals']!=originals(directory):raise ValueError('Original probe changed during after')
    result=dict(schema='b1.independent-after.v1',observed_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=elapsed,intent_sha256=probe.hash_file(dest/'INTENT.json'),
                snapshot_sha256=probe.hash_file(dest/'AFTER.private.json'),
                source_verified=True,tool_sha256=probe.hash_file(Path(__file__)),
                original_probe_failed=True,original_probe_reclassified=False)
    probe.save(dest/'RESULT.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('probe','submission','notebook','dest'):p.add_argument('--'+name,required=True)
    p.add_argument('--transport',choices=('sdk','native'),default='sdk')
    p.add_argument('--child',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    root=Path(__file__).resolve().parents[2];directory=Path(a.probe).resolve();directory.relative_to(root/'.runtime')
    dest=Path(a.dest).resolve();dest.relative_to(directory)
    notebook=Path(a.notebook).resolve();notebook.relative_to(root)
    subpath=Path(a.submission).resolve();subpath.relative_to(root)
    sub=json.loads(subpath.read_text(encoding='utf-8-sig'))
    from .reference_outputs import normalize_ref
    sub['ref']=normalize_ref(sub['ref'])
    if not a.child:
        pinned=originals(directory);dest.mkdir(exist_ok=False)
        probe.save(dest/'INTENT.json',dict(schema='b1.independent-after-intent.v1',
             observed_utc=datetime.now(timezone.utc).isoformat(),ref=sub['ref'],version=sub['version'],
             submission_sha256=probe.hash_file(subpath),notebook_sha256=probe.hash_file(notebook),
             originals=pinned,original_probe=str(directory),wall_seconds=60,automatic_retry=False,
             transport=a.transport,tool_sha256=probe.hash_file(Path(__file__))))
        command=[sys.executable,'-B','-m',__spec__.name,*sys.argv[1:],'--child']
        with (dest/'STDOUT.private').open('xb') as stdout,(dest/'STDERR.private').open('xb') as stderr:
            try:result=subprocess.run(command,cwd=root,stdout=stdout,stderr=stderr,timeout=60)
            except subprocess.TimeoutExpired:
                probe.save(dest/'ERROR.json',dict(error_type='TimeoutExpired',state='UNKNOWN',automatic_retry=False));raise SystemExit(1)
        if result.returncode:raise SystemExit(result.returncode)
        print(json.dumps(json.loads((dest/'RESULT.json').read_text())));return
    try:
        from unittest.mock import patch
        from research.kaggle_adapter_20261024.account import authenticated_api
        from . import provider_snapshot
        api=authenticated_api();probe.PHASE='INDEPENDENT_AFTER'
        with patch.object(provider_snapshot,'read_retry',side_effect=lambda action,**kw:action()):
            snapshot=(lambda ref:probe.sdk_snapshot(api,sub)) if a.transport=='sdk' else provider_snapshot.snapshot
            observe(snapshot,sub,notebook,directory,dest)
    except Exception as error:
        probe.save(dest/'ERROR.json',probe.safe_error(error));raise SystemExit(1)


if __name__=='__main__':main()
