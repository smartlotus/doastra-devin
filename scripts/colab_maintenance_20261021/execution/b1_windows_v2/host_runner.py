"""Shared local lifecycle for the four explicitly authorized host adapters only."""
from pathlib import Path
import sys
import time
from binding import ROOT,read,sha,write
sys.path.insert(0,str(ROOT))
from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import OfficialProvider,allocate_once,reconcile,release_exact,process_observation
from scripts.colab_maintenance_20261021.runtime.capture import make_capture,protect


def acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validator):
    owner=b['owner_thread'];task=b['scientific_task_id']
    scope=dict(owner_thread=owner,run_id=task,alias=b['alias'],contract_sha256=sha(binding_path),
        ticket_sha256=sha(ticket_path),controller=guard,requested=b.get('sdk_request',dict(variant='GPU',accelerator=b.get('accelerator','T4'),shape=0)),
        user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
    def admit(_):
        held.assert_held();validator(binding_path,ticket_path)
        usage=adapters.client.get_consumption_user_info()
        if scope['requested']['accelerator']!='NONE' and float(usage.paid_compute_units_balance)<=0:raise ValueError('Actual provider balance not positive')
        write(run/'ACCOUNT_ADMISSION.json',dict(balance_CU=float(usage.paid_compute_units_balance),
            rate_CU_per_hour=float(usage.consumption_rate_hourly),observed_epoch=time.time(),inside_original_public_flock=True))
    transaction=adapters.hold(scope)
    try:
        with transaction as held:
            held.assert_held();original=adapters.client.session.request
            def guarded(method,url,**kwargs):
                if method.upper()=='POST':held.assert_held()
                return original(method,url,**kwargs)
            adapters.client.session.request=guarded
            try:
                try:allocate_once(run,scope,provider,capture,admit,assert_held=held.assert_held)
                except BaseException:
                    if (run/'INTENT.json').is_file():
                        try:
                            held.assert_held();resolved=reconcile(run,owner,task,provider,capture,bind=True,assert_held=held.assert_held)
                            write(run/'RECONCILE_BEFORE_TRANSACTION_EXIT.json',resolved)
                        except Exception as exc:write(run/'RECONCILE_BEFORE_TRANSACTION_EXIT_ERROR.json',dict(error_type=type(exc).__name__,POST_replay=False))
                    raise
                held.assert_held()
            finally:adapters.client.session.request=original
    finally:
        if getattr(transaction,'receipt',None):write(run/'PUBLIC_TRANSACTION_RECEIPT.json',transaction.receipt)
    return read(run/'BINDING.json')


def closeout(b,run,provider,capture,adapters):
    if not (run/'INTENT.json').exists():return dict(status='NO_ASSIGNMENT_REQUEST')
    if not (run/'BINDING.json').exists():
        scope=dict(owner_thread=b['owner_thread'],run_id=b['scientific_task_id'])
        with adapters.hold(scope) as held:
            held.assert_held()
            result=reconcile(run,b['owner_thread'],b['scientific_task_id'],provider,capture,bind=True,assert_held=held.assert_held)
        if result['status']!='EXACT_RESPONSE_BOUND':return dict(status='ALLOCATION_UNKNOWN_NO_REPLAY',reconcile=result)
    for path in run.glob('release_*/RESULT.json'):
        value=read(path)
        if value['status']=='RELEASE_CONFIRMED':return value
    return release_exact(run,b['owner_thread'],b['scientific_task_id'],provider)


def run(plan,binding_path,ticket_path,adapters=None,only_closeout=False):
    if sys.platform!='win32':raise RuntimeError('Native Windows host required')
    b,inputs,contract=plan.validate(binding_path,ticket_path,require_access=not only_closeout)
    b=dict(b,project_root=str(ROOT));run_dir=Path(b['run_dir']);private=Path(b['private_dir'])
    if not run_dir.is_dir():raise ValueError('Retained guard must create the fresh run directory')
    private.mkdir(parents=True,exist_ok=True);protect(private)
    if only_closeout:
        guard=read(run_dir/'guard/OWNER.json')
        if process_observation(guard)['status']!='MATCH':raise ValueError('Original retained guard absent; no adoption')
    else:guard=plan.guard_identity(run_dir)
    observation=plan.observation(inputs)
    adapters=adapters or plan.live_factory(b)
    if getattr(adapters,'live',False):adapters.setup(private,closeout_only=only_closeout)
    else:adapters.setup(private)
    provider=OfficialProvider(adapters.client,adapters.store);capture=make_capture(private/'SDK_RESPONSES')
    error=None;release=dict(status='NO_ASSIGNMENT_REQUEST')
    try:
        if not only_closeout:plan.execute(b,inputs,contract,guard,observation,run_dir,private,provider,capture,adapters,binding_path,ticket_path)
    except BaseException as exc:
        error=plan.private_error(private,'CONTROLLER_ERROR',exc)
        write(run_dir/('CLOSEOUT_ERROR.json' if only_closeout else 'CONTROLLER_ERROR.json'),dict(error,epoch=time.time()))
    finally:
        try:release=closeout(b,run_dir,provider,capture,adapters)
        except Exception as exc:release=dict(status='RELEASE_UNKNOWN',error_type=type(exc).__name__)
        name='GUARD_CLOSEOUT_RESULT.json' if only_closeout else 'CONTROLLER_FINAL.json'
        write(run_dir/name,dict(error=error,release=release,epoch=time.time(),policy_mode=b['policy_mode'],
            actual_optimizer_updates=plan.actual_updates(run_dir)))
    accepted=run_dir/plan.acceptance_file
    if release['status']=='RELEASE_CONFIRMED' and accepted.exists() and error is None and not (run_dir/'FINAL_ACCEPTANCE.json').exists():
        write(run_dir/'FINAL_ACCEPTANCE.json',dict(read(accepted),status=plan.success_status,release=release))
    return 0 if error is None and release['status'] in ('RELEASE_CONFIRMED','NO_ASSIGNMENT_REQUEST') else 2
