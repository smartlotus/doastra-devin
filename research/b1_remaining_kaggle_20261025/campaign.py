"""B1 controller integration; no default live-control backend is admitted.

Preserves44units/40000updates, canonical single-send journals and existing
full-capsule collection. A caller must supply real host-approved stop and
release observations. The CLI refuses without this integration; it never
uses an alternative browser channel to bypass an automatic-review refusal.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha, digest
from .prepare_unit import prepare, TIMING
from .provider_lifecycle import create as lifecycle_create
from .segment_controller import initialize as controller_initialize
from .segment_controller import load as load_controller, next_unit, request_stop
from .segment_operation import save_next_once, commit_collected, release_receipt
from .segment_collection import observe_live, observe_released_batch, observe_task_session, collect_local
from . import predecessor_packet
from .campaign_budget import plan_next
from .provider_lifecycle import normalize_ref

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / '.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json'
PREFIX_RECEIPT = ROOT / 'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json'
VENV = ROOT / '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe'
DATASET = 'lotus30/doastra-b1-exposure-qual-20261025'
ENVIRONMENT = 'lotus30/doastra-original-cp313-environment-20261024-v2'
TERMINAL = {'COMPLETE', 'ERROR', 'CANCELLED', 'CANCEL_ACKNOWLEDGED'}
NONTERMINAL = {'QUEUED', 'RUNNING', 'NEW_SCRIPT', 'CANCEL_REQUESTED'}
UNIT_SLUG_PREFIX = 'doastra-b1-segment003'
CONTROL_TIMEOUT = 30.0


def _venv(module, *args, timeout=900):
    process = subprocess.run([str(VENV), '-B', '-m', module, *args],
                             cwd=ROOT, capture_output=True, text=True,
                             encoding='utf-8', timeout=timeout)
    if process.returncode:
        raise RuntimeError(f'{module} failed: {process.stderr.strip()[-400:]}')
    return process.stdout.strip()


def quota_snapshot():
    value = json.loads(_venv('research.kaggle_adapter_20261024.account'))
    q = value['quota']['gpuQuota']
    used = float(q['timeUsed'].rstrip('s'))
    reserved = float(q['timeReserved'].rstrip('s'))
    total = float(q['totalTimeAllowed'].rstrip('s'))
    return dict(free=total - used - reserved, used=used, reserved=reserved, total=total)


def kernel_status(ref, *, timeout=30):
    value=json.loads(_venv('research.b1_remaining_kaggle_20261025.status_probe',
        '--ref',ref,timeout=timeout))
    status=value.get('status')
    if status not in TERMINAL | NONTERMINAL:
        raise RuntimeError('Malformed/unknown status; same task requires observation')
    return status


def dispatch_unit(slug, title, notebook, datasets, output_path, config_dir):
    config = dict(slug=slug, title=title, notebook=str(notebook),
                  datasets=datasets, session_timeout_seconds=TIMING['provider_seconds'])
    config_path = Path(config_dir) / 'DISPATCH_CONFIG.json'
    atomic(config_path, config)
    _venv('research.b1_remaining_kaggle_20261025.segment_dispatch',
          '--config', str(config_path), '--output', str(output_path), timeout=120)


def download_outputs(ref, expected_names, destination):
    expected_path = Path(destination).parent / 'EXPECTED_OUTPUTS.json'
    atomic(expected_path, sorted(expected_names))
    _venv('research.b1_remaining_kaggle_20261025.output_download',
          '--ref', ref, '--expected', str(expected_path),
          '--destination', str(destination), '--transport', 'curl', timeout=1800)


def upload_predecessor(packet, operation, *, stop=lambda:False):
    from .predecessor_gate import transfer
    def bridge(action,packet,operation,*,timeout):
        return _venv('research.b1_remaining_kaggle_20261025.dataset_transport',action,
                     '--packet',str(packet),'--operation',str(operation),timeout=timeout)
    return transfer(packet,operation,bridge,stop)


def local_capacity(campaign, unit, index, previous_export):
    """Use the accepted initial/trained prefix to size later fixed-shape units."""
    from .campaign_capacity import check
    reference=campaign/('unit000' if unit['fresh_initialization'] else 'unit001')
    accepted=read(reference/'lifecycle/HOST_ACCEPTANCE.json')
    result=check(campaign,unit,reference_export=reference/'export',
        reference_archive=accepted['archive'],
        previous_export=None if unit['fresh_initialization'] else previous_export)
    atomic(campaign/'LOCAL_CAPACITY.json',dict(result,index=index,
        observed_utc=datetime.now(timezone.utc).isoformat()),replace=True)
    return result


def require_control(control):
    if control is None or any(not callable(getattr(control,name,None)) for name in
            ('verify_stop_route','stop_exact','observe_release')):
        raise RuntimeError('Host-approved live stop/release integration unavailable; no dispatch')
    return control


def known_submission(lifecycle):
    lifecycle=Path(lifecycle)
    if (lifecycle/'SUBMISSION.json').exists():return read(lifecycle/'SUBMISSION.json')
    for name in ('SAVE_RESPONSE.json','SAVE_RESPONSE_RAW.json'):
        if (lifecycle/name).exists():
            value=read(lifecycle/name)
            if type(value.get('kernelId')) is int and value['kernelId']>0 and value.get('versionNumber')==1:
                return dict(kernel_id=value['kernelId'],version=1,ref=normalize_ref(value['ref']))
    return None


def stop_known(unit_dir, submission, control, reason):
    attempt=unit_dir/'STOP_ATTEMPT.json'
    if attempt.exists():return
    try:atomic(attempt,dict(submission=submission,reason=reason,automatic_replay=False))
    except OSError:pass  # Disk failure must not prevent stopping this exact task.
    try:
        result=control.stop_exact(submission,reason=reason,timeout=CONTROL_TIMEOUT)
        atomic(unit_dir/'STOP_RESPONSE.json',result)
    except BaseException as error:
        atomic(unit_dir/'STOP_ERROR.json',dict(error_type=type(error).__name__,release_confirmed=False))
        raise


def stopping(campaign):
    return (campaign/'STOP').exists() or load_controller(campaign/'controller.json')['stop_requested']


def supervise(campaign, unit_dir, submission, control, deadline, *,
              query=kernel_status, clock=time.monotonic, sleep=time.sleep):
    """Poll one exact task; idle STOP checks every5s, queries bounded to30s.

    A failed read is UNKNOWN, never terminal and never a reason to resubmit.
    Control callbacks must honor their supplied timeout. Real callback timing
    is an external integration requirement, not proved by these local tests.
    """
    failures=0;failure_records=0;next_query=clock()
    while True:
        reason='USER_STOP' if stopping(campaign) else 'LEASE_BOUNDARY' if clock()>=deadline else None
        if reason:
            try:request_stop(campaign/'controller.json')
            finally:stop_known(unit_dir,submission,control,reason)
            raise RuntimeError(reason+'; preserve task for terminal/release reconciliation')
        if clock()<next_query:
            sleep(min(5.0,next_query-clock(),deadline-clock()));continue
        try:
            status=query(submission['ref'],timeout=min(30.0,max(0.1,deadline-clock())))
        except Exception as error:
            failures+=1;failure_records+=1
            atomic(unit_dir/f'STATUS_FAILURE_{failure_records}.json',dict(
                error_type=type(error).__name__,provider_state='UNKNOWN',submission=submission))
            if failures>=2:
                try:request_stop(campaign/'controller.json')
                finally:stop_known(unit_dir,submission,control,'STATUS_UNAVAILABLE')
                raise RuntimeError('Repeated status failure; exact task stopped if possible, release unconfirmed') from error
            next_query=clock()+5.0;continue
        failures=0
        if stopping(campaign):continue
        if status in TERMINAL:return status
        next_query=clock()+45.0


def browser_release_receipt(control, submission, api_status, since):
    # The backend supplies actual observed evidence; no HTML substring inference,
    # active-count constant, copied provider identity or quota-zero shortcut.
    path=control.observe_release(submission,api_status=api_status,timeout=CONTROL_TIMEOUT)
    value=release_receipt(path,submission)
    if value['public_api_status']!=api_status or any(datetime.fromisoformat(value[key])<since
            for key in ('observed_utc','public_api_observed_utc')):
        raise ValueError('Fresh exact terminal/release evidence required')
    return value


def run_unit(campaign, unit, index, api_transport, previous_export, *, batch=False,reuse_prepared=False):
    from . import batch_mode
    from . import task_session_closeout
    task_scoped=batch and (campaign/task_session_closeout.REVISION).exists()
    if task_scoped:task_session_closeout.validate_revision(campaign)
    if not batch:require_control(api_transport)
    unit_dir = campaign / f'unit{index:03d}'
    if not reuse_prepared:unit_dir.mkdir(parents=True, exist_ok=False)
    prepared_dir = unit_dir / 'prepared'
    lifecycle = unit_dir / 'lifecycle'
    slug = f'lotus30/{UNIT_SLUG_PREFIX}-{index:03d}'
    title = f'Doastra B1 Segment003 Unit {index:03d} {unit["id"].replace("/", "-")}'
    if batch:
        slug='lotus30/doastra-b1-'+unit['id'].replace('_','-').replace('/','-')+'-batch001'
        title=slug.split('/')[1]
    log = lambda **kv: atomic(unit_dir / 'PROGRESS.json', dict(
        updated_utc=datetime.now(timezone.utc).isoformat(), **kv), replace=True)

    extra_datasets = []
    if reuse_prepared:
        from .prepared_recovery import verify
        recovery=read(unit_dir/'PREPARED_RESUME.json')
        if digest(recovery) not in load_controller(campaign/'controller.json').get('prepared_recovery_events',[]):
            raise ValueError('Explicit prepared recovery event required')
        extra_datasets=[verify(campaign,index)['dataset_ref']]
    elif unit['fresh_initialization']:
        prepare(unit['id'], prepared_dir)
    else:
        prepare(unit['id'], prepared_dir,
                predecessor_receipt=previous_export / 'B1_PREDECESSOR_ACCEPTANCE.json',
                capsule=previous_export / 'state.pt',
                controller=campaign / 'controller.json')
        packet = unit_dir / 'predecessor_packet'
        operation = unit_dir / 'predecessor_operation'
        predecessor_packet.package(prepared_dir, campaign / 'controller.json',
                                   previous_export, packet)
        log(stage='predecessor-upload')
        upload_predecessor(packet, operation,stop=lambda:stopping(campaign))
        extra_datasets = [read(packet / 'PACKET.json')['dataset_ref'] + '/1']
    binding = read(prepared_dir / 'BINDING.json')

    quota = quota_snapshot()
    budget=plan_next(contract=read(CONTRACT),prefix=read(PREFIX_RECEIPT),next_index=index,
        quota=dict(total_seconds=quota['total'],used_seconds=quota['used'],reserved_seconds=quota['reserved']))
    budget_path=unit_dir/('BUDGET_RESUME_SNAPSHOT.json' if reuse_prepared else 'BUDGET_SNAPSHOT.json')
    atomic(budget_path,dict(quota,rolling_plan=budget,
        observed_utc=datetime.now(timezone.utc).isoformat()))
    if not budget['next_unit_quota_admissible']:
        log(stage='quota-guard',free=quota['free'])
        return dict(status='QUOTA_GUARD_STOPPED_CAMPAIGN',unit=unit['id'],**quota)
    if stopping(campaign):
        request_stop(campaign/'controller.json')
        return dict(status='STOP_REQUESTED_NO_SUBMISSION',unit=unit['id'])
    if batch:
        batch_mode.bind(campaign)
        checked=json.loads(_venv('research.b1_remaining_kaggle_20261025.batch_bridge','check','--ref',slug,timeout=120))
        atomic(unit_dir/'BATCH_PREFLIGHT.json',checked)
        log(stage='finite-batch-manual-cancel-policy-bound')
    else:
        api_transport.verify_stop_route(slug,binding['notebook_sha256'],timeout=CONTROL_TIMEOUT)
        log(stage='stop-route-verified')
    lifecycle_create(lifecycle, unit=unit, kernel_ref=slug,
                     notebook_sha256=binding['notebook_sha256'],
                     runtime_revision_sha256=binding['runtime_revision_sha256'],
                     budget_seconds=TIMING['provider_seconds'],
                     budget_snapshot_sha256=sha(budget_path))

    def send():
        dispatch_unit(slug, title, prepared_dir / 'notebook.ipynb',
                      [DATASET, ENVIRONMENT] + extra_datasets,
                      lifecycle / 'SAVE_RESPONSE_RAW.json', unit_dir)
        return read(lifecycle / 'SAVE_RESPONSE_RAW.json')
    submission=None;released=False
    since=datetime.now(timezone.utc)
    deadline=time.monotonic()+TIMING['provider_seconds']-TIMING['release_seconds']
    try:
        save_next_once(campaign/'controller.json',prepared_dir,lifecycle,send,
                       contract=read(CONTRACT),prefix=read(PREFIX_RECEIPT))
        submission=read(lifecycle/'SUBMISSION.json')
        log(stage='submitted',kernel_id=submission['kernel_id'])
        status=(batch_mode.supervise(campaign,unit_dir,submission,kernel_status,stopping,request_stop)
                if batch else supervise(campaign,unit_dir,submission,api_transport,deadline))
        release_path=unit_dir/'RELEASE.json'
        if not task_scoped:
            evidence=(batch_mode.closeout(unit_dir,submission,prepared_dir/'notebook.ipynb',
                campaign/'BATCH_POLICY.json',_venv) if batch else browser_release_receipt(api_transport,submission,status,since))
            atomic(release_path,evidence)
            released=True
        if status!='COMPLETE':
            request_stop(campaign/'controller.json')
            if task_scoped:
                batch_mode.manual_cancel(unit_dir,submission,'TERMINAL_NONCOMPLETE_TASK_SESSION_RELEASE_UNCONFIRMED')
                atomic(unit_dir/'TASK_TERMINAL_UNRELEASED.json',dict(status=status,submission=submission,
                    task_session_terminated=False,resource_release='UNKNOWN',release_verified=False,
                    url='https://www.kaggle.com/code/'+normalize_ref(submission['ref']),automatic_replay=False))
            return dict(status='UNIT_NOT_COMPLETE_CAMPAIGN_HALTED',unit=unit['id'],provider_status=status)
        log(stage='observing')
        if task_scoped:
            probe=unit_dir/'task_session_probe001'
            _venv('research.b1_remaining_kaggle_20261025.session_termination_probe',
                  '--ref',submission['ref'],'--version',str(submission['version']),
                  '--notebook',str(prepared_dir/'notebook.ipynb'),'--submission',str(lifecycle/'SUBMISSION.json'),
                  '--dest',str(probe),'--transport','sdk',timeout=80)
            observe_task_session(prepared_dir,lifecycle,probe,campaign)
        elif batch:
            observe_released_batch(prepared_dir,lifecycle,release_path,campaign/'BATCH_POLICY.json')
        else:
            observe_live(prepared_dir, lifecycle)
        expected = {'RESULTS.tar', 'ARCHIVE.json',
                    'setup/SUPERVISOR_INTENT.json', 'setup/CHILD_EXIT.json',
                    'input-verification/SUPERVISOR_INTENT.json',
                    'input-verification/CHILD_EXIT.json',
                    'archive-operation/SUPERVISOR_INTENT.json',
                    'archive-operation/CHILD_EXIT.json'}
        log(stage='downloading')
        download_outputs(submission['ref'], expected, unit_dir / 'download')
        export = unit_dir / 'export'
        log(stage='collecting')
        collect_local(prepared_dir, lifecycle, unit_dir / 'download' / 'files', export,
                      campaign / 'controller.json',
                      predecessor_directory=None if unit['fresh_initialization'] else previous_export)
        if task_scoped:
            evidence=task_session_closeout.closeout(campaign,prepared_dir,lifecycle,export,probe)
            atomic(release_path,evidence)
            released=True  # exact submitted batch session only; account remains UNKNOWN
        log(stage='committing')
        commit_collected(campaign / 'controller.json', prepared_dir, lifecycle, export,
                         release_path, contract=read(CONTRACT), prefix=read(PREFIX_RECEIPT))
        log(stage='committed')
        return dict(status='UNIT_COMMITTED', unit=unit['id'], provider_status=status,
                    capsule=read(export / 'B1_PREDECESSOR_ACCEPTANCE.json')['capsule_sha256'],
                    export=str(export.resolve()))
    except BaseException as error:
        try:request_stop(campaign/'controller.json')
        except Exception:pass  # Still try exact stop even if local journal is unwritable.
        try:submission=submission or known_submission(lifecycle)
        except Exception:submission=None
        if batch and submission is None and (lifecycle/'SAVE_ATTEMPT.json').exists():
            batch_mode.manual_cancel(unit_dir,dict(ref=slug,kernel_id=None,version=None,identity_confirmed=False),
                'SUBMISSION_UNKNOWN_VERIFY_INTENDED_TASK_AND_VERSION_NO_REPLAY')
        if submission is not None and not released:
            try:
                if batch:batch_mode.manual_cancel(unit_dir,submission,'HOST_SUPERVISION_ERROR')
                else:stop_known(unit_dir,submission,api_transport,'HOST_SUPERVISION_ERROR')
            except BaseException:pass  # Original error retained; STOP_ERROR is durable.
        atomic(unit_dir/'UNIT_ERROR.json',dict(error_type=type(error).__name__,
            submission=submission,release_verified=released,automatic_replay=False))
        raise


def run(campaign, control=None, *, batch=False):
    transport=None if batch else require_control(control)
    campaign = Path(campaign)
    if batch:
        canonical=ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
        if campaign.resolve()!=canonical.resolve():raise ValueError('Canonical formal_batch001 directory required; no alternate-folder replay')
    campaign.mkdir(parents=True, exist_ok=True)
    contract, prefix = read(CONTRACT), read(PREFIX_RECEIPT)
    controller_path = campaign / 'controller.json'
    if batch:
        from .batch_mode import bind
        bind(campaign)
    if not controller_path.exists():
        probe_dir = campaign / '_revision_probe'
        prepare('dose30_seed886102/initial0', probe_dir)
        binding = read(probe_dir / 'BINDING.json')
        controller_initialize(controller_path, contract=contract, prefix=prefix,
                              runtime_revision_sha256=binding['runtime_revision_sha256'],
                              budget=105600)
    try:
        while True:
            if (campaign / 'STOP').exists():
                request_stop(controller_path)
                return dict(status='STOP_REQUESTED_CAMPAIGN_PAUSED')
            unit = next_unit(controller_path, contract=contract, prefix=prefix)
            if unit is None:
                return dict(status='CAMPAIGN_COMPLETE_OR_STOPPED')
            state = load_controller(controller_path)
            index = state['next_index']
            unit_dir = campaign / f'unit{index:03d}'
            reuse=unit_dir.exists() and (unit_dir/'PREPARED_RESUME.json').exists()
            if unit_dir.exists() and not reuse:
                return dict(status='UNIT_DIR_EXISTS_RECONCILE_REQUIRED',
                            unit=unit['id'], directory=str(unit_dir))
            previous_export = campaign / f'unit{index-1:03d}' / 'export' if index > 0 else None
            # The measured initial0/step1000 prefix is already accepted. Check
            # every subsequent unit before preparation, upload or GPU allocation.
            if batch and index>=2:
                capacity=local_capacity(campaign,unit,index,previous_export)
                if not capacity['next_unit_admissible']:return capacity
            result = run_unit(campaign, unit, index, transport, previous_export,batch=batch,reuse_prepared=reuse)
            if unit_dir.exists():
                atomic(unit_dir / ('UNIT_RESUMED_RESULT.json' if reuse else 'UNIT_RESULT.json'), result)
            if result['status'] != 'UNIT_COMMITTED':
                return result
    finally:
        try:
            close=getattr(transport,'close',None)
            if callable(close):close()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description='B1 segment003 campaign orchestrator')
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--batch',action='store_true',help='User-approved finite CLI batch with manual cancellation fallback')
    args = parser.parse_args()
    print(json.dumps(run(args.campaign,batch=args.batch), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
