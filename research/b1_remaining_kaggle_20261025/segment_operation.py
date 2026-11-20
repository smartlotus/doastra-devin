"""Bind a provider attempt and verified collection to one canonical controller.

The save boundary accepts an already admitted provider callback. It does not
grant quota/runtime admission, implement a stop service, or expose a launch CLI.
Formal003 dispatch remains disabled until its mounted runtime is qualified.
"""
from datetime import datetime, timezone
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha, digest
from .segment_controller import _mutation_lock, load, next_unit, accept
from .provider_lifecycle import save_once, read_state, publish_exact, normalize_ref
from .segment_collection import prepared
from .prepare_unit import TIMING


def save_next_once(controller, directory, lifecycle, send, *, contract, prefix):
    """Record one attempt under the controller lock, then call save_once.

    The durable controller record is the dispatch linearization point: STOP
    before it rejects; STOP after it prevents successors and requires stopping
    the existing provider task once its exact identity can be reconciled.
    Failure, UNKNOWN and a new lifecycle directory never permit another send.
    """
    controller, directory, lifecycle = map(Path, (controller, directory, lifecycle))
    binding = read(directory/'BINDING.json')
    intent = read(lifecycle/'INTENT.json')
    with _mutation_lock(controller):
        state = load(controller)
        unit = next_unit(controller, contract=contract, prefix=prefix)
        if unit is None:
            raise ValueError('STOP/completion forbids provider attempt')
        if any(row['unit_id'] == unit['id'] for row in state['provider_operations']):
            raise ValueError('Existing controller attempt; reconcile only, no replay')
        if (state['budget'] != 105600 or binding['unit'] != unit
                or binding['status'] != 'SEGMENT003_PREPARED_NOT_ADMITTED'
                or binding['timing'] != TIMING
                or binding['runtime_revision_sha256'] != state['runtime_revision_sha256']
                or binding['runtime_revision_sha256'] != digest(dict(
                    bootstrap_sha256=binding['bootstrap_sha256'], renderer_sha256=binding['renderer_sha256'],
                    overlay=binding['overlay'], timing=binding['timing']))
                or sha(directory/'notebook.ipynb') != binding['notebook_sha256']
                or any(intent[k] != binding[k] for k in ('unit','runtime_revision_sha256','notebook_sha256'))
                or intent['budget_seconds'] != 2400
                or read_state(lifecycle)['status'] != 'INTENT_CREATED'
                or (lifecycle/'SAVE_ATTEMPT.json').exists()):
            raise ValueError('Exact prepared controller/intent binding required')
        # Do not allow a new unit while a prior registered task lacks both
        # collection and independent release confirmation.
        if any(row['status'] != 'COLLECTED_AND_RELEASE_VERIFIED' for row in state['provider_operations']):
            raise ValueError('Prior provider operation remains unresolved')
        operation = dict(unit_id=unit['id'], index=state['next_index'],
            status='ATTEMPT_RECORDED_RECONCILE_ONLY', lifecycle=str(lifecycle.resolve()),
            prepared=str(directory.resolve()), intent_sha256=sha(lifecycle/'INTENT.json'),
            binding_sha256=sha(directory/'BINDING.json'), notebook_sha256=binding['notebook_sha256'],
            runtime_revision_sha256=binding['runtime_revision_sha256'],
            observed_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False)
        state['provider_operations'].append(operation)
        atomic(controller, state, replace=True)
    # Keep the network call outside the controller lock so STOP stays writable.
    # The prior durable attempt means a crash here requires reconciliation, not
    # a second invocation, even when SAVE_ATTEMPT.json has not been written yet.
    return save_once(lifecycle, send)


def release_receipt(path, submission):
    """Check the existing operator-observed Chrome release evidence format.

    A terminal API response alone is intentionally insufficient. The operator
    must have observed zero active events for the exact notebook/version.
    This validates recorded evidence, not a new live browser observation.
    """
    value = read(path)
    if (value.get('schema') != 'doastra.kaggle.release-confirmation.v1'
            or (value.get('kernel_id'),value.get('version')) !=
               (submission['kernel_id'],submission['version'])
            or normalize_ref(value.get('kernel_ref')) != submission['ref']
            or value.get('release_confirmed') is not True
            or type(value.get('browser_active_events')) is not int or value['browser_active_events'] != 0
            or value.get('browser_terminal') not in ('Complete','Completed','Cancelled','Error','Failed')
            or value.get('public_api_status') not in ('COMPLETE','CANCEL_ACKNOWLEDGED','CANCELLED','ERROR')
            or value.get('kernel_deleted') is not False or value.get('resubmitted') is not False):
        raise ValueError('Exact independently observed provider release required')
    for name in ('observed_utc','public_api_observed_utc'):
        if datetime.fromisoformat(value[name]).utcoffset() is None:
            raise ValueError('Timestamped release evidence required')
    return value


def resume_collected(controller, directory, lifecycle, accepted, release, *, contract, prefix,
                     expected_controller_sha256, host_error, old_owner_pids):
    """Reconcile an accepted unit after host failure; never clear a user STOP or resend."""
    import psutil
    controller, directory, lifecycle = map(Path,(controller,directory,lifecycle))
    host_error=Path(host_error)
    before=load(controller)
    if sha(controller)!=expected_controller_sha256:
        raise ValueError('Stopped controller changed before recovery')
    if not old_owner_pids or any(type(pid) is not int or pid<=0 or psutil.pid_exists(pid) for pid in old_owner_pids):
        raise ValueError('Prior owners must have exited before recovery')
    if (controller.parent/'STOP').exists():raise ValueError('User STOP remains authoritative')
    failure=read(host_error)
    alert_path=host_error.parent/'MANUAL_CANCEL_REQUIRED.json'
    alert=read(alert_path) if alert_path.exists() else None
    submission=read(lifecycle/'SUBMISSION.json')
    if (not before['stop_requested'] or before['status']!='STOP_REQUESTED_NO_SUCCESSOR'
            or failure.get('submission')!=submission or failure.get('automatic_replay') is not False
            or (alert is not None and (alert.get('submission')!=submission
                or alert.get('reason')!='HOST_SUPERVISION_ERROR'))
            or (alert is None and failure.get('release_verified') is not True)):
        raise ValueError('Exact host-failure stop required; no user-stop recovery')
    # Post-release download failures have no manual-cancel alert by design.
    # The actual bound release and full archive still pass commit_collected below.
    if read(release).get('schema') not in ('doastra.kaggle.batch-closeout.v1','b1.task-session-closeout.v1'):
        raise ValueError('User-approved batch closeout required')
    try:
        commit_collected(controller,directory,lifecycle,accepted,release,contract=contract,prefix=prefix)
    except ValueError as error:
        if str(error)!='Controller forbids successor admission after stop/completion':raise
    else:raise ValueError('Expected stopped commitment boundary')
    stopped=load(controller);evidence=read(lifecycle/'COMMIT_EVIDENCE.json')
    expected=dict(before,provider_operations=stopped['provider_operations'])
    if stopped!=expected or evidence not in stopped['provider_operations']:
        raise ValueError('Controller changed beyond verified operation reconciliation')
    with _mutation_lock(controller):
        if load(controller)!=stopped or (controller.parent/'STOP').exists():
            raise ValueError('Stop/controller changed during recovery')
        if any(psutil.pid_exists(pid) for pid in old_owner_pids):raise ValueError('Prior owner is live')
        journal=dict(schema='b1.host-failure-recovery.v1',authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
            reason='Existing cloud unit fully accepted and released after host transport failure',
            original_stopped_state=before,reconciled_stopped_state=stopped,
            host_error_sha256=sha(host_error),release_sha256=sha(release),old_owner_pids=old_owner_pids,
            observed_utc=datetime.now().astimezone().isoformat(),provider_resubmitted=False)
        recovery_path=lifecycle/'HOST_FAILURE_RECOVERY.json'
        if recovery_path.exists():
            prior=read(recovery_path)
            pinned=('schema','authorization','reason','reconciled_stopped_state',
                    'host_error_sha256','release_sha256','old_owner_pids','provider_resubmitted')
            if (any(prior.get(k)!=journal[k] for k in pinned)
                    or dict(prior['original_stopped_state'],provider_operations=stopped['provider_operations'])!=stopped):
                raise ValueError('Existing recovery journal differs; preserve for reconciliation')
            journal=prior
        else:atomic(recovery_path,journal)
        state=dict(stopped,stop_requested=False,
                   status='READY_FOR_FIRST_SEGMENT' if stopped['next_index']==0 else 'READY_FOR_NEXT_SEGMENT',
                   recovery_events=stopped.get('recovery_events',[])+[digest(journal)])
        atomic(controller,state,replace=True)
    if (controller.parent/'STOP').exists():
        from .segment_controller import request_stop
        request_stop(controller);raise ValueError('User STOP wins before recovered commitment')
    return commit_collected(controller,directory,lifecycle,accepted,release,contract=contract,prefix=prefix)


def commit_collected(controller, directory, lifecycle, accepted, release, *, contract, prefix):
    """Commit the verified local export, with provider identity and release.

    Collection remains allowed during STOP; this commitment never advances a
    stopped controller. Repeated identical commitment is read-only/idempotent.
    """
    controller, directory, lifecycle, accepted, release = map(
        Path, (controller, directory, lifecycle, accepted, release))
    binding, submission = prepared(directory, lifecycle)
    receipt_path = accepted/'B1_PREDECESSOR_ACCEPTANCE.json'
    receipt = read(receipt_path)
    source = read(lifecycle/'SOURCE.json')
    terminal = read(lifecycle/'TERMINAL.json')
    collected = read(lifecycle/'COLLECTED.json')
    export = read(accepted/'EXPORT_INTENT.json')
    verified = read(lifecycle/'HOST_ACCEPTANCE.json')
    expected = dict(submission, notebook_sha256=binding['notebook_sha256'])
    ledger = read_state(lifecycle)
    raw = read(lifecycle/'SAVE_RESPONSE.json')
    if (ledger['status'] != 'COLLECTED_READY_FOR_ACCEPTANCE'
            or ledger['submission_sha256'] != digest(submission)
            or ledger['terminal_sha256'] != digest(terminal)
            or ledger['collection_sha256'] != digest(collected)
            or (raw['kernelId'],raw['versionNumber'],normalize_ref(raw['ref'])) !=
               (submission['kernel_id'],submission['version'],submission['ref'])
            or source.get('source_verified') is not True
            or any(source.get(k) != v for k,v in expected.items())
            or receipt.get('provider') != expected or receipt['unit'] != binding['unit']
            or terminal != dict(kernel_id=submission['kernel_id'],version=submission['version'],status='COMPLETE')
            or collected != dict(archive_sha256=receipt['archive_sha256'],archive_bytes=receipt['archive_bytes'],
                source_verified=True,status='COLLECTED_READY_FOR_ACCEPTANCE')
            or export != dict(archive_sha256=receipt['archive_sha256'],capsule_sha256=receipt['capsule_sha256'],
                              unit=receipt['unit'])
            or (accepted/'state.pt').stat().st_size != receipt['capsule_bytes']
            or sha(accepted/'state.pt') != receipt['capsule_sha256']):
        raise ValueError('Collected provider/export evidence differs')
    if (verified != dict(receipt_sha256=digest(receipt),receipt_file_sha256=sha(receipt_path),
            archive=verified['archive'],archive_sha256=receipt['archive_sha256'],
            archive_bytes=receipt['archive_bytes'],capsule_sha256=receipt['capsule_sha256'])
            or Path(verified['archive']).stat().st_size != receipt['archive_bytes']
            or sha(verified['archive']) != receipt['archive_sha256']):
        raise ValueError('Actual archived acceptance evidence differs')
    candidate=read(release)
    if candidate.get('schema')=='doastra.kaggle.batch-closeout.v1':
        from .batch_mode import validate_receipt
        release_value=validate_receipt(candidate,submission,controller.parent/'BATCH_POLICY.json',directory/'notebook.ipynb')
    elif candidate.get('schema')=='b1.task-session-closeout.v1':
        from .task_session_closeout import validate_receipt
        release_value=validate_receipt(candidate,controller.parent,directory,lifecycle,accepted)
    else:
        release_value = release_receipt(release, submission)
    with _mutation_lock(controller):
        state = load(controller)
        matches = [row for row in state['provider_operations'] if row['unit_id'] == binding['unit']['id']]
        if len(matches) != 1:
            raise ValueError('One canonical controller operation required')
        operation = matches[0]
        if (operation['lifecycle'] != str(lifecycle.resolve())
                or operation['prepared'] != str(directory.resolve())
                or operation['intent_sha256'] != sha(lifecycle/'INTENT.json')
                or operation['binding_sha256'] != sha(directory/'BINDING.json')
                or operation['notebook_sha256'] != binding['notebook_sha256']
                or operation['runtime_revision_sha256'] != binding['runtime_revision_sha256']
                or datetime.fromisoformat(release_value['public_api_observed_utc']) <
                   datetime.fromisoformat(operation['observed_utc'])
                or datetime.fromisoformat(release_value['observed_utc']) <
                   datetime.fromisoformat(operation['observed_utc'])):
            raise ValueError('Registered operation/release binding differs')
        final = dict(operation, status='COLLECTED_AND_RELEASE_VERIFIED',
                     receipt_file_sha256=sha(receipt_path), receipt_sha256=digest(receipt),
                     release_sha256=sha(release), provider=expected)
        if operation['status'] == 'COLLECTED_AND_RELEASE_VERIFIED' and operation != final:
            raise ValueError('Existing completed operation conflicts')
        publish_exact(lifecycle/'RELEASE.json',release_value)
        publish_exact(lifecycle/'COMMIT_EVIDENCE.json',final)
        if operation != final:
            operation.update(final)
            atomic(controller,state,replace=True)
    # A STOP winning the gap is honored by accept. A crash after this final
    # state write can repeat identical commit without reissuing a provider call.
    return accept(controller,contract=contract,prefix=prefix,receipt=receipt,operation=final)
