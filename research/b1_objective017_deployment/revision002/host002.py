"""Root-owned Objective017 attempt 002 host transaction; offline, journal only.

Same fixed single-transaction lifecycle shape as
``research/b1_objective017_deployment/host091/host.py``: one canonical journal
directory, one scoped sticky STOP, one no-retry ``send`` and no provider client,
launch CLI or second experiment controller here. What differs is the identity
and the pre-flight guard.

* ``LIFECYCLE`` is ``.runtime/b1_objective017_deployment/revision002/objective017-pair002``,
  so attempt 002 never touches attempt 001's journal.
* ``request002.KERNEL`` is the slug Kaggle derives from the attempt 002 title,
  which is the first Objective017 request whose identity gate can actually be
  satisfied by a real provider response.
* ``pair001_replay_condition`` refuses to run when attempt 001's journal says
  attempt 002 would replay it rather than repair it.

Attempt 001's module is imported for read-only constants only; nothing here
assigns to it.
"""
from pathlib import Path
import math
import time

from research.b1_objective017_deployment import request as request001
from research.b1_objective017_deployment.overlay import BASE
from research.b1_objective017_deployment.revision002 import request002
from research.b1_remaining_kaggle_20261025 import provider_lifecycle as journal
from research.b1_remaining_kaggle_20261025.batch_parallel_closeout import audit_persisted_log
from research.b1_remaining_kaggle_20261025.session_termination_probe import exact
from research.b1_remaining_kaggle_20261025.segment_controller import _mutation_lock
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha, digest

CANDIDATE = '3423e646b6ceda566a2b711b4d0d906bbe463d74bf1314d2ca91470291007094'
TIMING = dict(total_seconds=2400, setup_seconds=900, child_seconds=600,
              closeout_seconds=900, operation_seconds=300)
LIFECYCLE = BASE/'revision002'/'objective017-pair002'
PAIR001_JOURNAL = request002.PAIR001_JOURNAL
FROZEN_KERNEL_001 = request002.FROZEN_KERNEL_001


def stop_paths():
    return (LIFECYCLE.parent/'STOP', BASE/'STOP', BASE.parents[1]/'STOP')


def ensure_not_stopped():
    if any(path.exists() for path in stop_paths()):
        raise InterruptedError('Objective017/project STOP; no successor or replay')


def request_stop():
    """Sticky scoped STOP for attempt 002 only; never claims cancel."""
    LIFECYCLE.parent.mkdir(parents=True, exist_ok=True)
    with _mutation_lock(LIFECYCLE.parent/'transaction'):
        journal.publish_exact(stop_paths()[0], dict(candidate_id=CANDIDATE,
            status='STOP_NO_SUCCESSOR_CURRENT_BATCH_CANCEL_NOT_CONFIRMED', automatic_replay=False))


def pair001_replay_condition(notebook_sha256=None):
    """Return why attempt 002 would replay attempt 001, or None when it would not.

    Attempt 002 is legitimate only as a *repair*: the same frozen candidate and
    the same scientific contract, carried by a notebook attempt 001 never
    submitted, into a kernel attempt 001 never created. Each condition below
    fails closed on one of those three points.
    """
    if not PAIR001_JOURNAL.is_dir():
        return ('Attempt 001 journal is absent; revision002 presumes the closed '
                'pair001 transaction and cannot establish that it is not being re-opened')
    binding = read(PAIR001_JOURNAL/'HOST_BINDING.json')
    if binding['kernel_ref'] != FROZEN_KERNEL_001:
        return ('Attempt 001 HOST_BINDING kernel_ref no longer equals the frozen constant '
                '(a rewrite of a consumed transaction; repair the journal first)')
    if binding['candidate_id'] != CANDIDATE:
        return 'Attempt 001 binds a different candidate; the revision002 premise is invalid'
    if (PAIR001_JOURNAL/'TASK_COMMITTED.json').exists():
        return ('Attempt 001 already committed an accepted task for this candidate; '
                'resubmitting it would double-run a closed transaction')
    if (PAIR001_JOURNAL.parent/'STOP').exists():
        return ('Attempt 001 carries a scoped STOP whose own status says '
                'STOP_NO_SUCCESSOR; attempt 002 may not treat that as a successor')
    saved = PAIR001_JOURNAL/'SAVE_RESPONSE.json'
    if saved.exists():
        consumed = journal.normalize_ref(read(saved)['ref'])
        if consumed == request002.KERNEL:
            return ('Attempt 002 title derives attempt 001\'s consumed kernel; the send would '
                    'create version 2 of a closed attempt instead of a new transaction')
    if notebook_sha256 is not None and notebook_sha256 == binding['notebook_sha256']:
        return ('Attempt 002 would resend the exact notebook attempt 001 consumed '
                '(the kernelspec-less shape), which is a replay, not a repair')
    return None


def ensure_not_replaying(notebook_sha256=None):
    reason = pair001_replay_condition(notebook_sha256)
    if reason:
        raise ValueError(reason)


def binding_value():
    binding = read(LIFECYCLE/'HOST_BINDING.json')
    intent = read(LIFECYCLE/'INTENT.json')
    if (binding['candidate_id'] != CANDIDATE or binding['kernel_ref'] != request002.KERNEL
            or binding['lifecycle'] != str(LIFECYCLE.resolve()) or binding['timing'] != TIMING
            or intent['runtime_revision_sha256'] != digest(binding)
            or intent['unit'] != {'id': CANDIDATE} or intent['kernel_ref'] != request002.KERNEL
            or intent['budget_seconds'] != 2400 or intent['budget_snapshot_sha256'] != digest(TIMING)
            or intent['notebook_sha256'] != binding['notebook_sha256']):
        raise ValueError('Attempt 002 fixed transaction binding differs')
    return binding


def submit(notebook, readback, send, *, clock=time.time):
    """Prepare the exact attempt 002 request and register one fixed-journal save.

    ``send(fields)`` must be Root's bounded, no-retry, no-redirect SaveKernel
    adapter. Neither credentials nor such an adapter is supplied here, and this
    module makes no provider call. The attempt 001 replay guard and the pinned
    notebook structure are both checked before the journal exists.
    """
    ensure_not_replaying()
    fields = request002.prepare(notebook, readback)
    ensure_not_replaying(sha(notebook))
    lifecycle = LIFECYCLE
    binding = dict(candidate_id=CANDIDATE, kernel_ref=request002.KERNEL,
                   lifecycle=str(lifecycle.resolve()), notebook_sha256=sha(notebook),
                   request_sha256=digest(fields), readback_sha256=sha(readback),
                   timing=TIMING, derived_slug_basis=request002.DERIVATION_EVIDENCE,
                   automatic_replay=False)
    started = clock()
    if not math.isfinite(started):
        raise ValueError('Finite original host clock required')
    lifecycle.parent.mkdir(parents=True, exist_ok=True)
    with _mutation_lock(lifecycle.parent/'transaction'):
        ensure_not_stopped()
        ensure_not_replaying(binding['notebook_sha256'])
        if lifecycle.exists():
            raise ValueError('Attempt 002 lifecycle already exists; reconcile only, no replay')
        journal.create(lifecycle, unit={'id': CANDIDATE}, kernel_ref=request002.KERNEL,
            notebook_sha256=binding['notebook_sha256'], runtime_revision_sha256=digest(binding),
            budget_seconds=2400, budget_snapshot_sha256=digest(TIMING))
        journal.publish_exact(lifecycle/'HOST_BINDING.json', binding)
        journal.publish_exact(lifecycle/'DISPATCH_CLOCK.json',
                              dict(submitted_at_epoch=started, total_seconds=2400))
        # One durable attempt recorded under the STOP/intent lock and released
        # before the network, exactly as in host091: this is the linearization
        # point, so a later STOP cannot promise the batch was never submitted.
        journal.publish_exact(lifecycle/'SAVE_ATTEMPT.json',
                              dict(kernel_ref=request002.KERNEL, automatic_replay=False))
    try:
        raw = send(fields)
        journal.publish_exact(lifecycle/'SAVE_RESPONSE.json', raw)
        return reconcile()
    except BaseException as error:
        journal.publish_exact(lifecycle/'SAVE_ERROR.json',
            dict(status='UNKNOWN_RECONCILE_NO_RETRY', error_type=type(error).__name__))
        raise


def reconcile():
    """Consume an already saved SDK response only; never submit, retry or rename."""
    lifecycle = LIFECYCLE
    binding_value()
    raw = read(lifecycle/'SAVE_RESPONSE.json')
    if (type(raw['kernelId']) is not int or raw['kernelId'] <= 0
            or type(raw['versionNumber']) is not int or raw['versionNumber'] != 1
            or journal.normalize_ref(raw['ref']) != request002.KERNEL):
        raise ValueError('Exact first-version target response required; reconcile only')
    return journal.reconcile_save(lifecycle)


def audit_output(*, output, schedule, dataset, contract_path, notebook,
                 provider_source, provider_terminal, submission):
    # Lazy import keeps the journal and rejection checks independent of NumPy.
    from research.b1_objective017_deployment.accept import accept
    return accept(output, schedule, dataset, contract_path, notebook,
                  provider_source, provider_terminal, submission)


def close(*, notebook, output, schedule, dataset, contract_path,
          before, after, log_receipt, log_body, terminal_path, source_path,
          audit=audit_output):
    """Recompute full acceptance plus exact source/terminal/log task closure.

    Inputs are persisted read-only observations, not booleans asserting PASS.
    Collection is allowed after STOP; STOP blocks the final commitment. An
    UNKNOWN or invalid output leaves attempt 002 unresolved.
    """
    lifecycle = LIFECYCLE
    notebook, output = map(Path, (notebook, output))
    binding = binding_value()
    if binding['notebook_sha256'] != sha(notebook) or binding['timing'] != TIMING:
        raise ValueError('Attempt 002 notebook/timing changed')
    state = journal.read_state(lifecycle)
    submission = read(lifecycle/'SUBMISSION.json')
    raw = read(lifecycle/'SAVE_RESPONSE.json')
    if ((raw['kernelId'], raw['versionNumber'], journal.normalize_ref(raw['ref'])) !=
            (submission['kernel_id'], submission['version'], submission['ref'])
            or submission['version'] != 1 or submission['ref'] != request002.KERNEL
            or binding['candidate_id'] != CANDIDATE):
        raise ValueError('Exact attempt 002 first-version pair required')
    if state['status'] not in ('SUBMITTED_UNVERIFIED', 'TERMINAL_COMPLETE',
                               'COLLECTED_READY_FOR_ACCEPTANCE'):
        raise ValueError('Attempt 002 submission must reconcile before acceptance')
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
        raise ValueError('Attempt 002 provider budget differs')
    # The existing accept performs source identity, environment inventory,
    # archive, original targets, both restores, 2000 updates and all 1816
    # predictions; it is bound to the notebook the provider saved, not a copy.
    accepted = audit(output=output, schedule=schedule, dataset=dataset,
        contract_path=contract_path, notebook=notebook, provider_source=source_path,
        provider_terminal=terminal_path, submission=lifecycle/'SAVE_RESPONSE.json')
    if (accepted.get('status') != 'PAIRED_FIT_AUDITED_HOST_CLOSURE_AND_RELEASE_NOT_CERTIFIED'
            or accepted.get('provider_identity_verified') is not True
            or (accepted.get('kernel_id'), accepted.get('version')) !=
               (submission['kernel_id'], 1)):
        raise ValueError('Full attempt 002 pair acceptance required')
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
        attempt='002', kernel_ref=request002.KERNEL,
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
