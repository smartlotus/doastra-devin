"""One explicit CPU contract through versioned collection, audit and publication."""
from pathlib import Path
import hashlib
import json
import os
import time
import psutil
from . import io

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/20261020_p3a_prod_integration_v1'


def load(run):
    run=Path(run).resolve();run.relative_to(OUT/'fixtures')
    c=json.loads((run/'CONTRACT.json').read_text());body={k:v for k,v in c.items() if k!='digest'}
    if hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=c['digest']:raise ValueError('contract drift')
    if c['kind']!='CPU_ONLY_PRODUCTION_CALLGRAPH_FIXTURE' or [u['root'] for u in c['collection_units']]!=[-901,-902]:raise ValueError('Science/backend forbidden')
    manifest=json.loads((OUT/'SOURCE_MANIFEST.json').read_text())
    for p,h in manifest.items():
        if io.sha(ROOT/p)!=h:raise ValueError('source drift:'+p)
    return c


def run_case(run,resume=False):
    from spatial.runtime import ProjectLock
    from .ledger import Ledger,Paused
    from . import collection,audit
    from .fake import FakeWorld,paths
    from .terminal import publish
    run=Path(run).resolve();c=load(run);store=io.bind(run)
    store.crash_after_reserve=c.get('crash_after_reserve',False);store.fail_commit=c.get('fail_commit',False)
    with ProjectLock(run):
        b=Ledger(c,resume,run=run)
        if resume and (run/'STOP').exists():store.remove(run/'STOP')
        b.s['sessions']+=1;b.s['status']='RUNNING';b.persist()
        owner=dict(pid=os.getpid(),created=psutil.Process().create_time(),contract_digest=c['digest'],run=str(run))
        io.write(run/'owner.json',owner);store.event('worker_start',owner=owner,resume=resume,real_native=0)
        try:
            b.enter('collection');collection.collect(c,b,world_factory=FakeWorld,path_provider=paths)
            b.enter('audit');audit.audit_collection(c,b)
            publish(run,c,b)
        except BaseException as exc:
            b.s['status']='PAUSED' if isinstance(exc,Paused) else 'INCOMPLETE';b.s['error']=repr(exc);b.persist()
            io.write(run/('PAUSED.json' if isinstance(exc,Paused) else 'ERROR.json'),dict(error=repr(exc),pending=b.s['pending'],contract_digest=c['digest']),replace=True)
            if not isinstance(exc,Paused):raise
        finally:
            store.remove(run/'owner.json');store.reconcile()
    # No required artifact or budget tick after the actual lease release.
    return b.s['status']
