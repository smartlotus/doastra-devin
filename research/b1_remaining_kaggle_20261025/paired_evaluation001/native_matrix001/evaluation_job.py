"""Offline16 and native evaluation are stages of one finite, supervised job.

No allocation/standalone diagnostic entrypoint. Production lifecycle hooks must
reserve the whole job, supervise children and persist full archives. This module
does not claim those provider hooks are implemented by its CPU test fixtures.
"""
from copy import deepcopy
from pathlib import Path
import math
import sys
import time
import hashlib
import tarfile
from .contract import digest, read, sha, validate_matrix, verify_diagnostic
from .execution import immutable, run_phase

HISTORICAL = 'dose30_seed886101'
MODULE = __package__ + '.diagnostic_worker'


def verify_reservation(directory):
    directory=Path(directory)
    receipt=read(directory/'JOB_PROVIDER_RECEIPT.json')
    started=directory/'JOB_STARTED.json'
    if (receipt.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not receipt.get('file_id') or
            receipt.get('bytes')!=started.stat().st_size or receipt.get('sha256')!=sha(started)):
        raise ValueError('Actual provider readback of whole-job reservation required')


def validate_job(job, registration):
    if job['schema'] != 'doastra.b1.bounded_evaluation_job.v1':
        raise ValueError('Actual bounded evaluation job required')
    if job['job_id'] != digest({k:v for k,v in job.items() if k != 'job_id'}):
        raise ValueError('Frozen job digest differs')
    matrix = job['matrix_blueprint']
    validate_matrix(matrix, registration)
    if matrix.get('offline16') != {HISTORICAL: job['historical_reference']}:
        raise ValueError('Only original historical diagnostic may preexist in blueprint')
    if job['phase'] != 'development':
        raise ValueError('New diagnostics must precede development, never confirmation')
    pending = set(matrix['models']) - {HISTORICAL}
    if set(job['diagnostics']) != pending or len(pending) != 5:
        raise ValueError('Exactly remaining five models; historical replay forbidden')
    for model_id, row in job['diagnostics'].items():
        if type(row['inference_seed']) is not int or row['max_attempted_queries'] != 16:
            raise ValueError('Explicit fixed seed and exactly16 attempted-query cap required')
        if not any(c['model_id'] == model_id and c['phase'] == 'development' and
                   c['disposition'] == 'NOT_RUN_ADMITTED' for c in matrix['cases'].values()):
            raise ValueError('Diagnostics cannot be a standalone GPU task')
        seconds = row['reserved_seconds']
        if type(seconds) not in (float,int) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('Finite per-model complete-operation time required')
    budget = job['budget']
    for key in ('max_job_seconds','closeout_seconds'):
        if type(budget[key]) not in (float,int) or not math.isfinite(budget[key]) or budget[key] <= 0:
            raise ValueError('Finite complete job and closeout bounds required')
    if budget['max_attempted_queries'] != 80:
        raise ValueError('Exactly80 new attempted queries; no retry allowance')
    if (sum(r['reserved_seconds'] for r in job['diagnostics'].values()) +
            matrix['budget']['max_new_native_seconds'] + budget['closeout_seconds'] > budget['max_job_seconds']):
        raise ValueError('Diagnostics/native/closeout must fit the same job budget')
    if matrix['budget']['max_new_cases'] <= 0 or matrix['budget']['max_new_native_seconds'] <= 0:
        raise ValueError('Actual native evaluation allocation required')
    from . import diagnostic_worker, model_diagnostics
    if job['diagnostic_worker_sha256'] != sha(diagnostic_worker.__file__) or job['diagnostic_source_sha256'] != sha(model_diagnostics.__file__):
        raise ValueError('Actual diagnostic execution source differs')
    return pending


def bind_results(job, refs, registration):
    """Only output references and their enclosing digest may change after compute."""
    if set(refs) != set(job['matrix_blueprint']['models']):
        raise ValueError('All six real persisted diagnostics required')
    if refs[HISTORICAL] != job['historical_reference']:
        raise ValueError('Original historical diagnostic reference changed')
    matrix = deepcopy(job['matrix_blueprint'])
    matrix['offline16'] = deepcopy(refs)
    matrix['contract_id'] = digest({k:v for k,v in matrix.items() if k != 'contract_id'})
    validate_matrix(matrix, registration)
    return matrix


def verify_full_diagnostic(base, ref):
    """All34 offline records must survive, not just the summary/finished rows."""
    from research.pusht_formal_act_20261024.portable_unit.manifest import inside
    archive = inside(Path(base).resolve(), ref['archive_path'])
    names = ['OPENED.json','RESULT.json'] + [f'FRAME_{i:02d}_{kind}.json'
             for i in range(16) for kind in ('STARTED','RESULT')]
    with tarfile.open(archive) as stream:
        for name in names:
            hits = [m for m in stream.getmembers() if m.name == 'offline_prefix/'+name]
            path = Path(base)/'model_offline16'/name
            if len(hits) != 1 or not hits[0].isfile() or hits[0].size != path.stat().st_size:
                raise ValueError('Complete34 diagnostic records required')
            with stream.extractfile(hits[0]) as content:
                if hashlib.file_digest(content,'sha256').hexdigest() != sha(path):
                    raise ValueError('Complete diagnostic archive member differs')


def run_job(job, registration, directory, hooks, *, started_epoch=None):
    """Run inside the existing controller's exclusive job lock.

    hooks.reserve_job(JOB_STARTED, job) must persist/read back the full frozen
    job and reserve its ENTIRE wall budget before returning; it writes the real
    JOB_PROVIDER_RECEIPT.json for JOB_STARTED.json. prepare_diagnostic
    stages verified deployment/inference/offline inputs in the returned base.
    run(command, base, bound) is the existing PID+creation-time supervisor; STOP
    and timeout must terminate/observe that exact child. persist_diagnostic
    (base, finished) preserves ALL files, including partial/failed outputs and
    returns an ARCHIVE_MEMBER ref only after provider full-byte readback.
    hooks.native_hooks(matrix, remaining_seconds) supplies existing run_phase
    hooks with the same STOP/deadline/supervisor and provider. persist_job runs
    in finally, including failures. Hook errors propagate; no successor or retry.
    """
    validate_job(job, registration)
    directory = Path(directory).resolve(); directory.mkdir(parents=True, exist_ok=True)
    if (directory/'JOB_STARTED.json').exists():
        raise RuntimeError('Existing evaluation attempt: reconcile original outputs; no automatic replay')
    if (directory/'STOP').exists():
        raise RuntimeError('STOP before job reservation')
    prior_elapsed = 0 if started_epoch is None else time.time()-started_epoch
    if prior_elapsed < 0:raise ValueError('Job start cannot be in the future')
    started = time.monotonic()-prior_elapsed
    deadline_epoch = (time.time() if started_epoch is None else started_epoch) + job['budget']['max_job_seconds']
    immutable(directory/'JOB.json', job)
    immutable(directory/'REGISTRATION.json', registration)
    immutable(directory/'JOB_STARTED.json', dict(job_id=job['job_id'], deadline_epoch=deadline_epoch,
              reserved_seconds=job['budget']['max_job_seconds'], attempted_queries_reserved=80))
    refs = {HISTORICAL: job['historical_reference']}; error = None; outcomes = None
    def remaining():
        return job['budget']['max_job_seconds'] - (time.monotonic()-started) - job['budget']['closeout_seconds']
    def ensure(seconds):
        if (directory/'STOP').exists(): raise RuntimeError('STOP_NO_REPLAY')
        if remaining() < seconds: raise TimeoutError('Complete operation does not fit remaining job budget')
    try:
        hooks.reserve_job(directory/'JOB_STARTED.json', job)
        verify_reservation(directory)
        historical = Path(hooks.historical_base(job['historical_reference']))
        verify_diagnostic(historical, job['matrix_blueprint'], HISTORICAL)
        for model_id, spec in job['diagnostics'].items():
            ensure(spec['reserved_seconds'])
            base = Path(hooks.prepare_diagnostic(model_id, job)).resolve()
            # The job reservation exists before any child can allocate a model.
            immutable(base/'DIAGNOSTIC_DISPATCH.json', dict(job_id=job['job_id'], model_id=model_id,
                      job_directory=str(directory), deadline_epoch=deadline_epoch,
                      reserved_seconds=spec['reserved_seconds'], max_attempted_queries=16))
            code = None; child_error = None; ref = None
            try:
                code = hooks.run([sys.executable,'-m',MODULE,'--base',str(base)], base, spec['reserved_seconds'])
            except Exception as exc:
                child_error = dict(type=type(exc).__name__, message=str(exc))
            terminal = base/'DIAGNOSTIC_FINISHED.json'
            immutable(terminal, dict(exit_code=code,error=child_error,job_id=job['job_id'],model_id=model_id))
            # Persist failure evidence too. Missing receipts can never advance.
            ref = hooks.persist_diagnostic(base, terminal)
            if child_error or code != 0:
                raise RuntimeError('Diagnostic incomplete/unknown; no replay: '+model_id)
            result = read(base/'DIAGNOSTIC_WORKER_RESULT.json')
            if (result['status'],result['job_id'],result['model_id'],result['attempted_queries']) != (
                    'OFFLINE16_COMPLETE',job['job_id'],model_id,16):
                raise ValueError('Exact supervised diagnostic terminal required')
            if ref.get('persistence_kind') != 'ARCHIVE_MEMBER':
                raise ValueError('Full diagnostic archive persistence required')
            candidate = deepcopy(job['matrix_blueprint']);candidate['offline16'][model_id] = ref
            verify_diagnostic(base, candidate, model_id)
            verify_full_diagnostic(base, ref)
            immutable(base/'DIAGNOSTIC_DURABLE.json',dict(reference=ref,finished_sha256=sha(terminal)))
            refs[model_id] = ref
        matrix = bind_results(job, refs, registration)
        immutable(directory/'MATRIX_CONTRACT.json', matrix)
        ensure(1)
        native = hooks.native_hooks(matrix, remaining())
        class GuardedNative:
            def prepare(self,*args):
                ensure(1);return native.prepare(*args)
            def reserve(self,*args):
                ensure(read(args[0])['reserved_native_seconds']);return native.reserve(*args)
            def run(self,command,base,bound):
                ensure(bound);return native.run(command,base,bound)
            def persist(self,*args):return native.persist(*args)
        outcomes = run_phase(matrix, registration, directory/'matrix', 'development', GuardedNative())
    except Exception as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        final = dict(job_id=job['job_id'], status='JOB_STOPPED_OR_UNKNOWN_NO_REPLAY' if error else 'BOUNDED_JOB_RETURNED',
                     error=error,elapsed_seconds=time.monotonic()-started,diagnostics_durable=list(refs),
                     attempted_queries_reserved=80,native_outcomes=outcomes,scientific_matrix_complete=False)
        immutable(directory/'JOB_FINISHED.json', final)
        hooks.persist_job(directory, directory/'JOB_FINISHED.json')
    return final
