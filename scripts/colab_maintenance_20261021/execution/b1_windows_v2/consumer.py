"""One Windows B1 consumer. Scientific Linux files are read, never rewritten."""
import argparse
import json
from pathlib import Path
import sys
import time

from binding import ROOT,OWNER,POLICY,SOURCE,read,sha,write,load_module,validate
sys.path.insert(0,str(ROOT))
from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import (
    OfficialProvider,allocate_once,reconcile,release_exact,process_observation)
from scripts.colab_maintenance_20261021.runtime.capture import make_capture,protect
from scripts.colab_cli_20261020.m2_v4.owner_identity import identity
import transport


def guard_identity(run):
    """Guard, rather than transient controller, owns the paid scope through closeout."""
    run=Path(run);deadline=time.monotonic()+15
    while not (run/'guard/CONTROLLER_STARTED.json').is_file():
        if time.monotonic()>=deadline:raise RuntimeError('Guard startup receipt unavailable; no paid API')
        time.sleep(.05)
    guard=read(run/'guard/OWNER.json');started=read(run/'guard/CONTROLLER_STARTED.json')
    if (started['guard']!=guard or started['child']!=identity(__import__('os').getpid())
            or guard['pid']==started['child']['pid'] or process_observation(guard)['status']!='MATCH'):
        raise ValueError('Exact retained Windows guard/controller creation identity required')
    return guard


class Live:
    live=True
    def __init__(self,binding,root=ROOT):
        if binding.get('qualification_only') is not False:raise ValueError('Qualification fixture cannot contact live services')
        self.binding=binding;self.root=Path(root)
        transaction=binding.get('allocation_transaction')
        if not transaction or transaction.get('status')!='PUBLIC_VERIFIED_SHORT_TRANSACTION':
            raise ValueError('Public verified allocation transaction missing; no API')
        path=self.root/transaction['path']
        if sha(path)!=transaction['sha256']:raise ValueError('Public transaction source differs')
        self.transaction=load_module(path,'b1_windows_public_transaction')
        if Path(transaction['canonical_default_lock']).resolve()!=self.root/'.runtime/colab_account_allocation.lock':
            raise ValueError('Only the public canonical production lock is permitted')
        public_path=self.root/transaction['public_module_path']
        if sha(public_path)!=transaction['public_module_sha256']:raise ValueError('Original public allocation module differs')
        drive=binding['drive_adapter'];path=self.root/drive['path']
        if sha(path)!=drive['sha256']:raise ValueError('S read-only Drive adapter differs')
        self.drive_module=load_module(path,'b1_windows_S_readonly')
    def setup(self,private,*,closeout_only=False,account_http_session=None):
        from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk
        load_sdk()
        from colab_cli.state import StateStore
        self.client=transport.account(self.binding['sdk_credential_path'],http_session=account_http_session,allow_post=True)
        self.store=StateStore(str(Path(private)/'sessions.json'))
        self.drive=None if closeout_only else self.drive_module.create(ROOT/self.binding['drive_transport_path'],
            self.binding['original_drive_transport_sha256'],self.binding['access_path'],session=transport.plain_session())
    def hold(self,scope):
        spec=self.binding['allocation_transaction']
        return self.transaction.ShortTransaction(owner_thread=scope['owner_thread'],task_id=scope['run_id'],
            module_path=self.root/spec['public_module_path'],module_sha256=spec['public_module_sha256'],timeout_seconds=30)
    def contents(self,session):return transport.contents(session)
    def runtime(self,session):return transport.runtime(session)
    def wait(self,seconds):time.sleep(seconds)


def preflight(binding_path,ticket_path,root=ROOT,require_access=True):
    b,inputs,contract=validate(binding_path,ticket_path,root,require_access)
    run=Path(b['run_dir']);guard=guard_identity(run)
    for key in ('work_unit_provider_ref','environment_provider_ref'):
        if inputs[key]!=contract[key]:raise ValueError('Original input/environment differs')
    # Original production observation parser is the actual deployed reader.
    observation=load_module(Path(root)/inputs['immutable_sources']['observation.py']['path'],'b1_windows_original_observation')
    return b,inputs,contract,guard,observation


def private_error(folder,label,error):
    """Full SDK error bodies are private; public stage never exposes tokens/URLs."""
    folder=Path(folder);raw=getattr(error,'response_body',None)
    if raw is not None:write(folder/(label+'_PROVIDER_BODY_PRIVATE.json'),dict(body=raw if isinstance(raw,str) else repr(raw)))
    response=getattr(error,'response',None);request=getattr(error,'request',None)
    return dict(error_type=type(error).__name__,http_status=getattr(response,'status_code',None),
        http_method=getattr(request,'method',None),provider_body_retained_private=raw is not None)


def compute_counts(final):
    value=final.get('compute_result')
    if not isinstance(value,dict):return dict(actual_optimizer_updates='UNKNOWN_NO_COMPUTE_RESULT')
    return {key:value.get(key,'UNKNOWN_NO_RECEIPT') for key in
        ('actual_optimizer_updates','training_forwards','backwards','model_constructions','strict_checkpoint_weight_loads')}


def verify_compute(final):
    actual=compute_counts(final)
    expected=dict(actual_optimizer_updates=4,training_forwards=4,backwards=4,model_constructions=2,strict_checkpoint_weight_loads=1)
    if actual!=expected:raise ValueError('Actual nested B1 compute_result counters differ: '+repr(actual))
    return actual


def closeout(b,run,provider,capture):
    run=Path(run)
    if not (run/'INTENT.json').exists():return dict(status='NO_ASSIGNMENT_REQUEST')
    if not (run/'BINDING.json').exists():
        # Same UUID GET only. A proposal never authorizes another POST.
        result=reconcile(run,OWNER,'B1-MIN-TRAIN',provider,capture,bind=True)
        if result['status']!='EXACT_RESPONSE_BOUND':return dict(status='ALLOCATION_UNKNOWN_NO_REPLAY',reconcile=result)
    for path in run.glob('release_*/RESULT.json'):
        value=read(path)
        if value['status']=='RELEASE_CONFIRMED':return value
    return release_exact(run,OWNER,'B1-MIN-TRAIN',provider)


def execute(b,inputs,contract,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
    from host_runner import acquire
    acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    owned=read(run/'BINDING.json');session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Exact original endpoint/alias differs')
    notebook=owned['notebook_uuid'];base=b['remote_prefix']+'_'+notebook.replace('-','')
    write(run/'REMOTE_BINDING.json',dict(base=base,notebook_uuid=notebook,endpoint=owned['endpoint']))
    client=adapters.contents(session);runtime=adapters.runtime(session)
    write(run/'CREDENTIAL_STATUS.json',dict(actual_drive_access_expiry_epoch=read(b['access_path'])['expires_at_epoch'],
        access_only=True,user_time_cap='NO_USER_CAP'))
    write(run/'INIT_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=notebook,base=base,epoch=time.time()))
    init='from pathlib import Path\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)\n'
    def call(code,label):
        outputs=runtime.execute_code(code,timeout=60)
        write(private/(label+'_OUTPUTS.json'),dict(endpoint=owned['endpoint'],outputs=outputs))
        if any(o.get('output_type')=='error' for o in outputs):raise RuntimeError(label+' remote error; exact outputs retained privately')
    try:
        call(init,'REMOTE_CREATE')
        for name in inputs['remote_configuration']['upload_bootstrap']:
            source=Path(b['project_root'])/inputs['immutable_sources'][name]['path']
            client.upload(str(source),base+'/'+name)
            target=private/('READBACK_'+name);client.download(base+'/'+name,str(target))
            if sha(target)!=inputs['immutable_sources'][name]['sha256']:raise ValueError('Bootstrap roundtrip differs: '+name)
        client.upload(b['access_path'],base+'/private/access.json')
        target=private/'ACCESS_READBACK.json';client.download(base+'/private/access.json',str(target))
        if sha(target)!=sha(b['access_path']):raise ValueError('Private access roundtrip differs')
        config=dict(task_id='B1-MIN-TRAIN',endpoint=owned['endpoint'],notebook_uuid=notebook,
            work_unit=inputs['work_unit_provider_ref'],work_unit_id=inputs['work_unit_id'],
            environment=inputs['environment_provider_ref'],resource_policy_mode=POLICY)
        write(private/'JOB_CONFIG.json',config);client.upload(str(private/'JOB_CONFIG.json'),base+'/JOB_CONFIG.json')
        code=('import subprocess,sys,json\nfrom pathlib import Path\nb=Path('+repr(base)+')\n'
            'out=(b/"launcher_stdout.log").open("xb")\np=subprocess.Popen([sys.executable,"-B",str(b/"job_launcher.py"),'
            '"--base",str(b)],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)\n'
            'print(json.dumps(dict(pid=p.pid,boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())))\n')
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=notebook,
            optimizer_target=4,training_forward_target=4,epoch=time.time()))
        try:call(code,'COMPUTE_DISPATCH')
        except Exception as exc:
            # Popen may already have happened. Observe this endpoint without replay.
            write(run/'DISPATCH_OUTCOME_UNKNOWN.json',dict(endpoint=owned['endpoint'],notebook_uuid=notebook,
                error_type=type(exc).__name__,epoch=time.time(),reexec=False,new_assignment=False,
                next_action='READ_ORIGINAL_FINAL_EXIT_STATE_AND_PROVIDER_DELIVERY'))
        else:write(run/'COMPUTE_DISPATCH_RETURNED.json',dict(endpoint=owned['endpoint'],epoch=time.time()))
        last=None;round_number=0
        expected=dict(notebook_uuid=notebook,endpoint=owned['endpoint'],work_unit_id=inputs['work_unit_id'])
        while True:
            if (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists():raise RuntimeError('Original owner STOP/guard safety request')
            if time.time()+300>=read(b['access_path'])['expires_at_epoch']:raise RuntimeError('Actual credential expiry requires closeout; remote partial UNKNOWN')
            round_number+=1
            def fetch(name):
                target=private/('observe_'+str(round_number)+'_'+name)
                client.download(base+'/'+name,str(target));return read(target)
            value=observation.round_read(fetch,last,expected)
            if value['state'] is not None:last=value['state']
            if value['unavailable'] or value['action']=='CLOSED_WORKER_WITHOUT_RESULT_RECONCILE':
                try:
                    delivered=observation.provider_delivery(adapters.drive,read(Path(b['project_root'])/inputs['immutable_sources']['NAMESPACE.json']['path'])['parent_id'],
                        notebook,owned['endpoint'],inputs['work_unit_id'])
                    if delivered:
                        value.update(final=delivered['final'],job_exit=delivered['job_exit'],action='CLOSED_RESULT_AVAILABLE')
                        write(run/'PROVIDER_FINAL_DELIVERY.json',delivered['delivery_ref'])
                except Exception as error:value['unavailable'].append(dict(name='PROVIDER_FINAL',error_type=type(error).__name__))
                try:
                    present=any(v.endpoint==owned['endpoint'] for v in adapters.client.list_assignments())
                    if not present:
                        write(run/('ENDPOINT_ABSENT_'+str(round_number)+'.json'),dict(endpoint=owned['endpoint'],
                            actual_optimizer_updates='UNKNOWN_RECONCILE_DURABLE_RECEIPTS',epoch=time.time()))
                        if value['action']!='CLOSED_RESULT_AVAILABLE':raise LookupError('Exact endpoint absent; no compute replay')
                except LookupError:raise
                except Exception as error:value['unavailable'].append(dict(name='INVENTORY',error_type=type(error).__name__))
            write(run/('OBSERVATION_'+str(round_number)+'.json'),dict(observation=value,last_confirmed_state=last,
                epoch=time.time(),worker_failure_inferred=False,control_action='NONE'))
            if value['action']=='CLOSED_RESULT_AVAILABLE':break
            adapters.wait(min(60,15+round_number*5))
        final=value['final'];ended=value['job_exit'];observation.valid_closed(final,ended,expected)
        write(run/'REMOTE_FINAL.json',final);write(run/'REMOTE_JOB_EXIT.json',ended)
        if ended['exit_code']!=0 or final['status']!='MINIMAL_TRAINING_LOOP_PASS':
            raise RuntimeError('Original B1 compute/persistence failed; inspect actual receipts')
        actual=verify_compute(final)
        ref=final['artifact'];count=adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'])
        if count!=ref['bytes']:raise ValueError('Independent primary artifact full length differs')
        write(run/'MIN_TRAIN_ACCEPTANCE.json',dict(status='MINIMAL_TRAINING_LOOP_PASS_RELEASE_PENDING',
            **actual,formal_optimizer_updates=0,native_calls=0,
            independent_provider_full_SHA256_readback=True,artifact=ref,endpoint=owned['endpoint'],notebook_uuid=notebook))
    finally:runtime.stop()


class B1Plan:
    validate=staticmethod(validate)
    guard_identity=staticmethod(guard_identity)
    private_error=staticmethod(private_error)
    execute=staticmethod(execute)
    live_factory=Live
    acceptance_file='MIN_TRAIN_ACCEPTANCE.json'
    success_status='MINIMAL_TRAINING_LOOP_PASS'
    @staticmethod
    def observation(inputs):
        return load_module(ROOT/inputs['immutable_sources']['observation.py']['path'],'b1_windows_original_observation')
    @staticmethod
    def actual_updates(run):
        p=run/'REMOTE_FINAL.json'
        return compute_counts(read(p))['actual_optimizer_updates'] if p.exists() else 'UNKNOWN_NO_SCIENTIFIC_RECEIPT'


def run(binding_path,ticket_path,adapters=None,only_closeout=False):
    from host_runner import run as host_run
    schema=read(binding_path).get('schema')
    if schema=='doastra.b1.windows.host_binding.v1':plan=B1Plan()
    elif schema=='doastra.finite.windows.host_binding.v1':
        from finite_adapter import Plan
        plan=Plan()
    elif schema=='doastra.can.windows.host_binding.v1':
        from can_adapter import Plan
        plan=Plan()
    else:raise ValueError('Only the explicitly bound Windows scientific cases are supported')
    return host_run(plan,binding_path,ticket_path,adapters,only_closeout)


def validate_binding(binding_path,ticket_path=None,require_access=True):
    schema=read(binding_path).get('schema')
    if schema=='doastra.b1.windows.host_binding.v1':return validate(binding_path,ticket_path,require_access=require_access)
    if schema=='doastra.finite.windows.host_binding.v1':
        from finite_adapter import Plan
        return Plan().validate(binding_path,ticket_path,require_access=require_access)
    if schema=='doastra.can.windows.host_binding.v1':
        from can_adapter import Plan
        return Plan().validate(binding_path,ticket_path,require_access=require_access)
    raise ValueError('Unsupported explicit Windows scope')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--binding',required=True);p.add_argument('--ticket',required=True)
    p.add_argument('--closeout',action='store_true');a=p.parse_args()
    raise SystemExit(run(a.binding,a.ticket,only_closeout=a.closeout))
