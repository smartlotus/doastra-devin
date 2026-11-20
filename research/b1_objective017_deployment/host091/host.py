"""Root-owned Objective017 host transaction using the existing lifecycle journal.

No provider client, launch CLI or second experiment controller. Root supplies
bounded provider adapters; the fixed lifecycle is this pair's sole transaction.
"""
from pathlib import Path
import math
import time

from research.b1_objective017_deployment import request
from research.b1_remaining_kaggle_20261025 import provider_lifecycle as journal
from research.b1_remaining_kaggle_20261025.batch_parallel_closeout import audit_persisted_log
from research.b1_remaining_kaggle_20261025.session_termination_probe import exact
from research.b1_remaining_kaggle_20261025.segment_controller import _mutation_lock
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, digest

CANDIDATE = '3423e646b6ceda566a2b711b4d0d906bbe463d74bf1314d2ca91470291007094'
TIMING = dict(total_seconds=2400, setup_seconds=900, child_seconds=600,
              closeout_seconds=900, operation_seconds=300)
LIFECYCLE = request.BASE/'host091'/'objective017-pair001'


def stop_paths():
    return (LIFECYCLE.parent/'STOP', request.BASE/'STOP', request.BASE.parents[1]/'STOP')


def ensure_not_stopped():
    if any(path.exists() for path in stop_paths()):
        raise InterruptedError('Objective017/project STOP; no successor or replay')


def request_stop():
    """Sticky scoped STOP, serialized with intent/commit, never claims cancel."""
    LIFECYCLE.parent.mkdir(parents=True, exist_ok=True)
    with _mutation_lock(LIFECYCLE.parent/'transaction'):
        journal.publish_exact(stop_paths()[0], dict(candidate_id=CANDIDATE,
            status='STOP_NO_SUCCESSOR_CURRENT_BATCH_CANCEL_NOT_CONFIRMED', automatic_replay=False))


def binding_value():
    binding = read(LIFECYCLE/'HOST_BINDING.json')
    intent = read(LIFECYCLE/'INTENT.json')
    if (binding['candidate_id'] != CANDIDATE or binding['kernel_ref'] != request.KERNEL
            or binding['lifecycle'] != str(LIFECYCLE.resolve()) or binding['timing'] != TIMING
            or intent['runtime_revision_sha256'] != digest(binding)
            or intent['unit'] != {'id': CANDIDATE} or intent['kernel_ref'] != request.KERNEL
            or intent['budget_seconds'] != 2400 or intent['budget_snapshot_sha256'] != digest(TIMING)
            or intent['notebook_sha256'] != binding['notebook_sha256']):
        raise ValueError('Original fixed transaction binding differs')
    return binding


def submit(notebook, readback, send, *, clock=time.time):
    """Prepare exact request and register one fixed-journal save attempt.

    send(fields) must be Root's bounded, no retry, no redirect SaveKernel
    adapter. Neither credentials nor such an adapter are supplied here.
    No prior live VM receipt is required: the notebook verifies its allocated
    runtime before either arm. Full overlay readback is required first.
    """
    fields = request.prepare(notebook, readback)
    lifecycle = LIFECYCLE
    binding = dict(candidate_id=CANDIDATE, kernel_ref=request.KERNEL,
                   lifecycle=str(lifecycle.resolve()), notebook_sha256=sha(notebook),
                   request_sha256=digest(fields), readback_sha256=sha(readback),
                   timing=TIMING, automatic_replay=False)
    started = clock()
    if not math.isfinite(started):
        raise ValueError('Finite original host clock required')
    lifecycle.parent.mkdir(parents=True, exist_ok=True)
    with _mutation_lock(lifecycle.parent/'transaction'):
        ensure_not_stopped()
        if lifecycle.exists():
            raise ValueError('Canonical lifecycle already exists; reconcile only, no replay')
        journal.create(lifecycle, unit={'id': CANDIDATE}, kernel_ref=request.KERNEL,
            notebook_sha256=binding['notebook_sha256'], runtime_revision_sha256=digest(binding),
            budget_seconds=2400, budget_snapshot_sha256=digest(TIMING))
        journal.publish_exact(lifecycle/'HOST_BINDING.json', binding)
        journal.publish_exact(lifecycle/'DISPATCH_CLOCK.json',
                              dict(submitted_at_epoch=started, total_seconds=2400))
        # Same canonical journal/schema as save_once. Its current implementation
        # holds STATE.lock through send, so this narrow adaptation records the
        # attempt under the STOP/intent lock and releases it before the network.
        # This is the linearization point. STOP after it cannot promise that
        # the current accepted CLI batch was never submitted or was cancelled.
        journal.publish_exact(lifecycle/'SAVE_ATTEMPT.json',
                              dict(kernel_ref=request.KERNEL, automatic_replay=False))
    try:
        raw = send(fields)
        journal.publish_exact(lifecycle/'SAVE_RESPONSE.json', raw)
        return reconcile()
    except BaseException as error:
        journal.publish_exact(lifecycle/'SAVE_ERROR.json',
            dict(status='UNKNOWN_RECONCILE_NO_RETRY', error_type=type(error).__name__))
        raise


def reconcile():
    """Consume an already saved SDK response only. Never submit, retry or rename."""
    lifecycle = LIFECYCLE
    binding_value()
    raw = read(lifecycle/'SAVE_RESPONSE.json')
    if (type(raw['kernelId']) is not int or raw['kernelId'] <= 0
            or type(raw['versionNumber']) is not int or raw['versionNumber'] != 1
            or journal.normalize_ref(raw['ref']) != request.KERNEL):
        raise ValueError('Exact first-version target response required; reconcile only')
    return journal.reconcile_save(lifecycle)


def audit_output(*, output, schedule, dataset, contract_path, notebook,
                 provider_source, provider_terminal, submission):
    # Lazy import keeps journal and rejection checks independent of NumPy.
    from research.b1_objective017_deployment.accept import accept
    return accept(output, schedule, dataset, contract_path, notebook,
                  provider_source, provider_terminal, submission)


def close(*, notebook, output, schedule, dataset, contract_path,
          before, after, log_receipt, log_body, terminal_path, source_path,
          audit=audit_output):
    """Recompute full acceptance + exact source/terminal/log task closure.

    Inputs are persisted read-only observations, not booleans asserting PASS.
    Collection is allowed after STOP; STOP blocks final closure commitment.
    UNKNOWN or invalid output keeps the original attempt unresolved.
    """
    lifecycle = LIFECYCLE
    notebook, output = map(Path, (notebook, output))
    binding = binding_value()
    if binding['notebook_sha256'] != sha(notebook) or binding['timing'] != TIMING:
        raise ValueError('Original notebook/timing changed')
    state = journal.read_state(lifecycle)
    submission = read(lifecycle/'SUBMISSION.json')
    raw = read(lifecycle/'SAVE_RESPONSE.json')
    if ((raw['kernelId'], raw['versionNumber'], journal.normalize_ref(raw['ref'])) !=
            (submission['kernel_id'], submission['version'], submission['ref'])
            or submission['version'] != 1 or submission['ref'] != request.KERNEL
            or binding['candidate_id'] != CANDIDATE):
        raise ValueError('Exact original first-version pair required')
    if state['status'] not in ('SUBMITTED_UNVERIFIED', 'TERMINAL_COMPLETE',
                               'COLLECTED_READY_FOR_ACCEPTANCE'):
        raise ValueError('Original submission must reconcile before acceptance')
    evidence_paths = dict(before=before, after=after, log_receipt=log_receipt,
        log_body=log_body, terminal=terminal_path, source=source_path, notebook=notebook,
        archive=output/'RESULTS.tar', manifest=output/'ARCHIVE.json',
        provider_clock=output/'PROVIDER_CLOCK.json')
    evidence_hashes = {name: sha(path) for name, path in evidence_paths.items()}
    exact(read(before), submission, notebook)
    exact(read(after), submission, notebook)
    facts = audit_persisted_log(read(log_receipt), Path(log_body).read_bytes(), submission)
    clock = read(output/'PROVIDER_CLOCK.json')
    if (clock.get('candidate_id') != CANDIDATE or clock.get('automatic_replay') is not False
            or any(clock.get(k) != v for k, v in TIMING.items() if k != 'operation_seconds')):
        raise ValueError('Original provider budget differs')
    # Existing accept performs source identity, environment inventory, archive,
    # original targets, both restores, 2000 updates and all 1816 predictions.
    accepted = audit(output=output, schedule=schedule, dataset=dataset,
        contract_path=contract_path, notebook=notebook, provider_source=source_path,
        provider_terminal=terminal_path, submission=lifecycle/'SAVE_RESPONSE.json')
    if (accepted.get('status') != 'PAIRED_FIT_AUDITED_HOST_CLOSURE_AND_RELEASE_NOT_CERTIFIED'
            or accepted.get('provider_identity_verified') is not True
            or (accepted.get('kernel_id'), accepted.get('version')) !=
               (submission['kernel_id'], 1)):
        raise ValueError('Full original pair acceptance required')
    archive = output/'RESULTS.tar'
    manifest = read(output/'ARCHIVE.json')
    if sha(archive) != manifest['sha256'] or archive.stat().st_size != manifest['bytes']:
        raise ValueError('Accepted archive changed')
    if evidence_hashes != {name: sha(path) for name, path in evidence_paths.items()}:
        raise ValueError('Evidence changed during acceptance')
    journal.publish_exact(lifecycle/'OBJECTIVE017_ACCEPTANCE.json', accepted)
    if state['status'] == 'SUBMITTED_UNVERIFIED':
        journal.terminal(lifecycle, kernel_id=submission['kernel_id'], version=1, status='COMPLETE')
    journal.collect(lifecycle, archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
                    source_verified=True)
    closure = dict(schema='b1.objective017-task-closure-candidate.v1',
        candidate_id=CANDIDATE, provider=submission, task_session_terminated=True,
        account_resource_release='UNKNOWN', interactive_sessions_enumerated=False,
        release_scope='EXACT_SUBMITTED_BATCH_SESSION', automatic_replay=False,
        acceptance_sha256=sha(lifecycle/'OBJECTIVE017_ACCEPTANCE.json'),
        archive_sha256=sha(archive), log_facts=facts, evidence=evidence_hashes)
    journal.publish_exact(lifecycle/'OBJECTIVE017_CLOSURE.json', closure)
    with _mutation_lock(lifecycle.parent/'transaction'):
        ensure_not_stopped()
        journal.publish_exact(lifecycle/'TASK_COMMITTED.json',
            dict(status='OBJECTIVE017_ACCEPTED_AND_EXACT_TASK_CLOSED',
                 closure_sha256=sha(lifecycle/'OBJECTIVE017_CLOSURE.json'),
                 candidate_id=CANDIDATE, automatic_replay=False))
    return closure
