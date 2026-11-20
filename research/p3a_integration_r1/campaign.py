"""Explicit new-contract production chain, with no path to old closed campaigns."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import time
import psutil
from . import io, terminal
from .ledger import Ledger, Paused

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'p3a-integration-r1'


def load(contract, run):
    run = Path(run).resolve()
    run.relative_to(ROOT)
    c = terminal.read(contract)
    body = {k:v for k,v in c.items() if k != 'digest'}
    from research.matched_labeler.packet import canonical
    if hashlib.sha256(canonical(body).encode()).hexdigest() != c.get('digest') or c.get('schema') != SCHEMA or c.get('run') != str(run):
        raise ValueError('Explicit new contract/run identity required')
    if c.get('kind') not in {'CPU_ONLY_PRODUCTION_CALLGRAPH_FIXTURE', 'MATCHED_SUPPORT_DATA_SCALE'}:
        raise ValueError('Unknown task kind')
    expected = {str(p.resolve()) for p in Path(__file__).parent.glob('*.py')}
    if not expected <= set(c.get('source_sha256', {})):
        raise ValueError('Complete repaired source manifest required')
    for p, digest in c['source_sha256'].items():
        if io.sha(p) != digest:
            raise ValueError('Strict source identity: ' + p)
    if c['kind'] == 'MATCHED_SUPPORT_DATA_SCALE':
        if c.get('evaluation_scope') != 'matched_support_new_root':
            raise ValueError('This design is matched support, not heldout spatial generalization')
        if c.get('authority') != 'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016' or not c.get('qualification_receipts'):
            raise ValueError('New contract requires authority and exact qualification evidence')
        for p, digest in c['qualification_receipts'].items():
            if io.sha(p) != digest:
                raise ValueError('Qualification evidence changed')
    else:
        if [u['root'] for u in c['collection_units']] != [-901, -902]:
            raise ValueError('CPU fixture roots cannot be confused with science')
    return c


def validate_entry(run, c, resume):
    run = Path(run)
    if (ROOT/'STOP').exists():
        raise RuntimeError('Project STOP active')
    if (run/'owner.json').exists():
        raise RuntimeError('Existing owner; never guess it is stale')
    path = run/'BUDGET.json'
    if not resume:
        if path.exists() or (run/'RESULT.json').exists():
            raise RuntimeError('New entry cannot reuse a consumed run')
        if (run/'STOP').exists():
            raise RuntimeError('Run STOP active')
        return
    s = terminal.read(path)
    if s.get('runtime_revision') != SCHEMA or s.get('contract_digest') != c['digest'] or s.get('status') != 'PAUSED' or s.get('pending') is not None:
        raise RuntimeError('Only this exact clean PAUSED revision may resume')
    if s['sessions'] >= c['max_worker_sessions']:
        raise RuntimeError('Session cap exhausted')
    native = run/'collection/native_transactions'
    if native.exists():
        if (native/'WRITER.json').exists():
            raise RuntimeError('Native writer is still owned')
        from .transactions import read_history
        summary, _ = read_history(native)
        if summary['pending'] is not None or summary['failed'] or summary['charged'] != summary['confirmed']:
            raise RuntimeError('Native UNKNOWN cannot resume/replay')
    if s.get('cursor') is not None:
        cursor = s['cursor']
        pointer = terminal.read(run/'models'/cursor['key']/'CURRENT.json')
        capsule = Path(pointer['path']).resolve()
        capsule.relative_to(run.resolve())
        if pointer['step'] != cursor['step'] or io.sha(capsule) != pointer['sha256']:
            raise ValueError('Exact sampler/checkpoint cursor required')


def pipeline(c, b):
    from . import collection, audit
    if c['kind'] == 'CPU_ONLY_PRODUCTION_CALLGRAPH_FIXTURE':
        from .fixture import FakeWorld, paths
        world_options = dict(world_factory=FakeWorld, path_provider=paths)
    else:
        world_options = {}
    if not (b.run/'collection/RESULT.json').exists():
        b.enter('collection')
        collection.collect(c, b, **world_options)
    b.enter('audit')
    collection_audit = audit.audit_collection(c, audit.Inputs(b))
    b.tick(True)
    if not (b.run/'COLLECTION_AUDIT.json').exists():
        io.write(b.run/'COLLECTION_AUDIT.json', collection_audit)
    artifacts = {'COLLECTION_AUDIT.json': io.sha(b.run/'COLLECTION_AUDIT.json')}
    if c['kind'] == 'CPU_ONLY_PRODUCTION_CALLGRAPH_FIXTURE':
        return dict(kind=c['kind'], real_native=0, models_trained=0, artifacts_sha256=artifacts)
    from . import training, evaluation
    selection_path = b.run/'SELECTION.json'
    if selection_path.exists():
        selection = terminal.read(selection_path)
    else:
        try:
            selection = training.build_selection(terminal.read(b.run/'collection/RESULT.json')['rows'])
        except ValueError as exc:
            return dict(kind=c['kind'], scientific_reading='SUPERVISION_YIELD_NOT_QUALIFIED', reason=str(exc), models_trained=0, artifacts_sha256=artifacts)
        io.write(selection_path, selection)
    b.require_clean_pause()
    from research.deployment_efficiency.g05_train import admit_or_wait
    capacity = admit_or_wait(0)
    if capacity.get('admission') != 'capacity_available' or capacity.get('telemetry', {}).get('free_memory_bytes', 0) < 6000*1024**2:
        raise RuntimeError('Model stage requires measured 6000MiB headroom')
    if not (b.run/'TRAINING_RESULT.json').exists():
        b.enter('training')
        training.train(c, b, selection)
    b.require_clean_pause()
    if not (b.run/'EVALUATION_RESULT.json').exists():
        b.enter('evaluation')
        evaluation.evaluate(c, b, selection)
    b.enter('audit')
    result = audit.audit_evaluation(c, audit.Inputs(b))
    b.tick(True)
    io.write(b.run/'DEVELOPMENT_RESULT.json', dict(result, contract_digest=c['digest'], evaluation_scope='matched_support_new_root'))
    artifacts.update({n:io.sha(b.run/n) for n in ('TRAINING_RESULT.json','EVALUATION_RESULT.json','DEVELOPMENT_RESULT.json')})
    return dict(kind=c['kind'], scientific_reading=result['status'], evaluation_scope='matched_support_new_root', artifacts_sha256=artifacts)


def execute(contract, run, resume=False, *, task=pipeline):
    run = Path(run).resolve()
    c = load(contract, run)
    validate_entry(run, c, resume)
    store = io.bind(run, c['storage'])
    # The run owner is exclusive even for CPU fixtures. Native work also uses
    # the existing global resource lease, which is never replaced by a fixture.
    owner = dict(pid=os.getpid(), created=psutil.Process().create_time(), run=str(run), contract_digest=c['digest'])
    store.write(run/'owner.json', owner)
    b = None
    try:
        if c['kind'] == 'MATCHED_SUPPORT_DATA_SCALE':
            from spatial.runtime import ProjectLock, check_runtime
            check_runtime()
            lease = ProjectLock(run)
        else:
            lease = nullcontext()
        with lease:
            b = Ledger(c, resume, run=run)
            if b.s['sessions'] >= c['max_worker_sessions']:
                raise RuntimeError('Finite session cap')
            if resume and (run/'STOP').exists():
                store.register(run/'STOP')
                store.remove(run/'STOP', expected_sha256=io.sha(run/'STOP'))
            b.s['sessions'] += 1
            b.s['status'] = 'RUNNING'
            b.persist()
            io.write(run/('SESSION_'+str(b.s['sessions'])+'.json'), owner)
            try:
                result = task(c, b)
                terminal.prepare(b, result)
            except BaseException as exc:
                # Account the final unpersisted interval without repeating an
                # exhausted budget check or disguising it as a clean pause.
                now = time.monotonic()
                b.s['spent_s'][b.phase] += max(0, now-b.anchor)
                b.anchor = now
                b.s['status'] = 'PAUSED' if isinstance(exc, Paused) and b.s['pending'] is None else 'INCOMPLETE'
                b.s['error'] = repr(exc)
                b.persist()
                io.write(run/('PAUSED_'+str(b.s['sessions'])+'.json' if b.s['status']=='PAUSED' else 'ERROR.json'),
                         dict(contract_digest=c['digest'], error=repr(exc), pending=b.s['pending']))
                if b.s['status'] != 'PAUSED':
                    raise
    finally:
        # No completion claim while this lease/owner is held.
        if terminal.read(run/'owner.json') != owner:
            raise RuntimeError('Worker owner changed')
        store.remove(run/'owner.json', expected_sha256=io.sha(run/'owner.json'))
        store.register(run/'STOP')
        store.reconcile()
    return b.s['status']
