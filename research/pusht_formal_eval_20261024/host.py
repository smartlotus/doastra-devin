"""Eval-specific admission and execution through the existing public VM lifecycle."""
from pathlib import Path
import time
from research.pusht_formal_act_20261024 import host as original
from research.pusht_host_repair_20261024.proxy_renew import RefreshingContents,original_proxy
from .ledger import read,durable_new
from .models import sha
from .design import matrix
from .small_bundle import prepare_source
from . import host_io

ROOT=original.ROOT
TASK='PUSHT-FORMAL-EVAL384-20261024'
OWNER=original.OWNER


def validate(path,ticket_path=None,root=ROOT,require_access=True):
    root=Path(root).resolve();b=read(path)
    expected=dict(schema='formal-eval384.host.v1',scope=TASK,scientific_task_id=TASK,owner_thread=OWNER,
        sdk_request=dict(variant='GPU',accelerator='T4',shape=0),max_new_assignments=1,replacement_attempts=0,policy_mode='NO_USER_CAP')
    if any(b.get(k)!=v for k,v in expected.items()):raise ValueError('Exact finite eval host binding required')
    for name,expected_sha in b['source_sha256'].items():
        source=(root/name).resolve();source.relative_to(root)
        if sha(source)!=expected_sha:raise ValueError('Frozen host source differs')
    for name in ('run_dir','private_dir','access_path','initial_access_generation','sdk_credential_path'):
        Path(b[name]).resolve().relative_to(root)
    if Path(b['access_path']).resolve()==Path(b['initial_access_generation']).resolve():raise ValueError('Immutable initial access required')
    for key in ('source_packet','evaluation_contract','qualification'):
        source=(root/b[key+'_path']).resolve();source.relative_to(root)
        if sha(source)!=b[key+'_sha256']:raise ValueError('Frozen input differs: '+key)
    contract=read(root/b['evaluation_contract_path'])
    if (contract.get('status')!='FROZEN_MODEL_INPUTS_BOUND' or contract.get('units')!=matrix()
            or contract.get('max_controls')!=1000
            or contract.get('success_rule')!='FIRST_POSE_REACH_DXY_LE015_YAW_LE5'
            or set(contract.get('model_bindings',{}))!={'24_7101','96_7101','24_7102','96_7102'}):
        raise ValueError('Registered eval scientific scope differs')
    prepared=read(root/b['prepared_packet_path'])
    if (prepared.get('status')!='EVAL_PACKET_FROZEN_HOST_ADMISSION_REQUIRED'
            or prepared.get('source_packet_sha256')!=b['source_packet_sha256']
            or prepared.get('evaluation_contract_sha256')!=b['evaluation_contract_sha256']):
        raise ValueError('Actual four-model cold packet required')
    if require_access:
        access=read(b['access_path'])
        if set(access)!={'access_token','expires_at_epoch','scopes'} or access['expires_at_epoch']<=time.time()+2700:
            raise ValueError('Actual initial access reserve unavailable')
    if ticket_path:
        ticket=read(ticket_path)
        required=dict(status='FORMAL_EVAL384_GPU_ADMITTED',scope=TASK,owner_thread=OWNER,
            host_binding_sha256=sha(path),source_packet_sha256=b['source_packet_sha256'],
            evaluation_contract_sha256=b['evaluation_contract_sha256'],hardware='GPU',accelerator='T4',
            resource_policy_mode='NO_USER_CAP',user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
        if any(ticket.get(k)!=v for k,v in required.items()):raise ValueError('Exact public eval ticket required')
        ledger=read(root/original.LEDGER)
        rows=[r for r in ledger['reservations'] if r.get('ticket_sha256')==sha(ticket_path)]
        if (ledger.get('coordinator_thread')!=OWNER or len(rows)!=1
                or rows[0].get('owner_thread')!=OWNER or rows[0].get('host_binding_sha256')!=sha(path)):
            raise ValueError('Original ledger eval reservation differs')
    return b,b['job_config'],contract


class Live(original.Live):
    def contents(self,session):
        owned=read(Path(self.binding['run_dir'])/'BINDING.json')
        if session.endpoint!=owned['endpoint']:raise ValueError('Owned endpoint differs')
        return original.base.original.ReadbackLiveV6.contents(self,session)


def execute(b,inputs,contract,guard,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=original.acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Original acquired session required')
    remote='/content/formal_eval_'+owned['notebook_uuid'].replace('-','')
    context=dict(task_id=TASK,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],source_packet_sha256=b['source_packet_sha256'])
    durable_new(run/'REMOTE_BINDING.json',dict(context,base=remote))
    fresh=original_proxy(adapters.client,owned,b,adapters.contents)
    renewing=RefreshingContents(fresh['client'],fresh['expiry'],owned['endpoint'],
        lambda:original_proxy(adapters.client,owned,b,adapters.contents),
        lambda event:durable_new(run/('PROXY_'+str(event['generation'])+'.json'),event))
    client=original.base.ConfirmingContents(renewing,base=remote,endpoint=owned['endpoint'],
        notebook_uuid=owned['notebook_uuid'],private=private/'bootstrap_uploads')
    runtime=adapters.runtime(session)
    exchange=original.make_exchange(b,renewing,remote,private,context)
    def call(code,label):
        result=runtime.execute_code(code,timeout=60);durable_new(private/(label+'.json'),dict(outputs=result))
        if any(v.get('output_type')=='error' for v in result):raise RuntimeError(label+' failed')
    def upload(path,name):
        client.upload(str(path),remote+'/'+name);back=private/('BACK_'+name.replace('/','_'))
        client.download(remote+'/'+name,str(back))
        if sha(path)!=sha(back):raise ValueError('Bootstrap upload readback differs')
    try:
        call('from pathlib import Path\nb=Path('+repr(remote)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)','CREATE_ROOT')
        for name,relative in b['bootstrap'].items():upload(ROOT/relative,name)
        parts=private/'PACKET_UPLOAD';packet=prepare_source(ROOT/b['source_packet_path'],parts)
        for part in packet['parts']:upload(parts/part['name'],part['name'])
        upload(parts/'SOURCE_PACKET_UPLOAD.json','SOURCE_PACKET_UPLOAD.json')
        try:
            call('import sys\nfrom pathlib import Path\nb=Path('+repr(remote)+');sys.path.insert(0,str(b));from bootstrap_packet import materialize;materialize(b);from common import unpack,copy_evidence;unpack(b/"SOURCE_PACKET.tar",b/"packet",'+str(packet['raw_bytes'])+');copy_evidence(b/"packet",b)','MATERIALIZE_ONCE')
        except Exception as error:
            durable_new(run/'MATERIALIZE_RETURN_UNKNOWN.json',dict(error_type=type(error).__name__,reexec=False))
            raise  # No retry/execution on a partially extracted packet.
        proof_path=private/'PACKET_REASSEMBLED.json';client.download(remote+'/PACKET_REASSEMBLED.json',str(proof_path))
        proof=read(proof_path)
        if proof['sha256']!=b['source_packet_sha256'] or proof['bytes']!=packet['raw_bytes']:raise ValueError('Reassembled source identity differs')
        upload(Path(b['access_path']),'private/access.json')
        config=dict(inputs,**context);durable_new(private/'JOB_CONFIG.json',config);upload(private/'JOB_CONFIG.json','JOB_CONFIG.json')
        if session.token_expires_at.timestamp()<=time.time()+120:
            raise RuntimeError('Original runtime proxy expired before dispatch; no execution attempted')
        host_io.dispatch(runtime,remote,context,run,private)
        host_io.observe(renewing,exchange,remote,context,run,private,adapters.wait)
        return host_io.collect(renewing,remote,context,run,private,contract,read(ROOT/b['qualification_path']))
    finally:runtime.stop()


def safe_release(run,b):
    from .closeout import audit,closed_exit
    run=Path(run)
    if not (run/'COMPUTE_DISPATCH_INTENT.json').exists():return True
    if not (run/'SAFE_TO_RELEASE.json').exists():return False
    proof=read(run/'SAFE_TO_RELEASE.json');remote=read(run/'REMOTE_BINDING.json');owned=read(run/'BINDING.json')
    context={k:remote[k] for k in ('task_id','endpoint','notebook_uuid','source_packet_sha256')}
    if (context['task_id']!=TASK or context['source_packet_sha256']!=b['source_packet_sha256']
            or any(context[k]!=owned[k] for k in ('endpoint','notebook_uuid'))
            or proof['context']!=context or read(run/'COMPUTE_DISPATCH_INTENT.json')['context']!=context):
        raise ValueError('Original allocation and dispatch differ')
    for name,key in [('OUTER_CHILD.json','outer_child_sha256'),('OUTER_EXIT.json','outer_exit_sha256'),
                     ('RETURN_BUNDLE_MANIFEST.json','return_manifest_sha256'),('RETURNED/FINAL.json','final_sha256')]:
        if sha(run/name)!=proof[key]:raise ValueError('Original closeout evidence changed')
    outer=read(run/'OUTER_CHILD.json');ended=read(run/'OUTER_EXIT.json')
    if outer['context']!=context or ended['context']!=context:raise ValueError('Outer context differs')
    closed_exit(ended,outer['child']);final=read(run/'RETURNED/FINAL.json')
    actual=audit(run/'RETURNED',read(ROOT/b['evaluation_contract_path']),read(ROOT/b['qualification_path']),
        context,final['worker'],final['launcher'])
    if actual!=proof['audit']:raise ValueError('Recomputed eval closeout differs')
    return True


def run(binding_path,ticket_path,*,only_closeout=False):
    import sys
    from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import OfficialProvider,process_observation
    from scripts.colab_maintenance_20261021.runtime.capture import make_capture,protect
    if sys.platform!='win32':raise RuntimeError('Existing native Windows controller required')
    b,inputs,contract=validate(binding_path,ticket_path,require_access=not only_closeout)
    b=dict(b,project_root=str(ROOT));directory=Path(b['run_dir']);private=Path(b['private_dir'])
    if not directory.is_dir():raise ValueError('Original retained guard must create the run')
    private.mkdir(parents=True,exist_ok=True);protect(private)
    guard=read(directory/'guard/OWNER.json') if only_closeout else original.guard_identity(directory)
    if process_observation(guard)['status']!='MATCH':raise ValueError('Original guard absent; exact recovery required')
    live=Live(b);live.setup(private,closeout_only=only_closeout)
    provider=OfficialProvider(live.client,live.store);capture=make_capture(private/'SDK_RESPONSES')
    error=None;release=dict(status='NO_ASSIGNMENT_REQUEST');result=None
    try:
        if not only_closeout:result=execute(b,inputs,contract,guard,directory,private,provider,capture,live,binding_path,ticket_path)
    except BaseException as exc:
        error=original.protected_error(private,'CONTROLLER_ERROR',exc)
        durable_new(directory/'CONTROLLER_ERROR.json',dict(error,epoch=time.time()))
    finally:
        try:
            if safe_release(directory,b):release=original.closeout(b,directory,provider,capture,live)
            else:release=dict(status='RELEASE_DEFERRED_EXACT_EVIDENCE_REQUIRED',no_replacement_allocation=True)
        except Exception as exc:release=dict(status='RELEASE_UNKNOWN',error_type=type(exc).__name__)
        durable_new(directory/('GUARD_CLOSEOUT_RESULT.json' if only_closeout else 'CONTROLLER_FINAL.json'),
            dict(error=error,release=release,epoch=time.time(),policy_mode='NO_USER_CAP'))
    if release['status']=='RELEASE_CONFIRMED' and result is not None and error is None:
        durable_new(directory/'FINAL_ACCEPTANCE.json',dict(result,actual_release_confirmed=True,release=release))
    return 0 if error is None and release['status'] in ('RELEASE_CONFIRMED','NO_ASSIGNMENT_REQUEST') else 2


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--binding',required=True);parser.add_argument('--ticket',required=True)
    parser.add_argument('--closeout',action='store_true');args=parser.parse_args()
    raise SystemExit(run(args.binding,args.ticket,only_closeout=args.closeout))
