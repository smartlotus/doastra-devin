"""science004 Plan for the existing retained Windows owner and lifecycle APIs."""
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
SHARED=ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'
sys.path.insert(0,str(SHARED));sys.path.insert(0,str(ROOT))
from binding import read,sha,write,POLICY
from consumer import guard_identity
from host_runner import acquire
from send_diagnostics_v3 import protected_error
from contents_readback_v4 import ReadbackLiveV4
from finite_adapter import valid_closed,provider_final
from scripts.colab_maintenance_20261021.runtime.capture import protect
from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import reconcile
from .renewal import HostEvent,Exchange
from .data_transport import validate_reference

OWNER='01a15efa-5115-7262-9b5e-9f2796bd831e'
SCOPE='PI0-SCIENCE004-A100-HOST'


def validate(path,ticket_path=None,require_access=True):
    b=read(path)
    if b.get('data') is None or b.get('status')!='PUBLIC_ADMITTED_FRESH_RUNTIME':
        raise ValueError('FORMAL_DATA_UNBOUND_NO_EXECUTION')
    validate_reference(b['data']['provider_ref'])
    if b['owner_thread']!=OWNER or b['scope']!=SCOPE or b['sdk_request']!={'variant':'GPU','accelerator':'A100','shape':0}:
        raise ValueError('Exact pi0 science004 owner/A100 required')
    case=read(ROOT/b['case_path'])
    if sha(ROOT/b['case_path'])!=b['case_sha256'] or case['data']!=b['data']:raise ValueError('Exact data/case binding differs')
    contract=read(ROOT/case['contract_path'])
    if sha(ROOT/case['contract_path'])!=case['scientific_contract_sha256']:raise ValueError('Scientific004 differs')
    for name,digest in b['source_sha256'].items():
        p=(ROOT/name).resolve();p.relative_to(ROOT)
        if sha(p)!=digest:raise ValueError('Host source differs: '+name)
    for key in ('run_dir','private_dir','access_path','sdk_credential_path'):Path(b[key]).resolve().relative_to(ROOT)
    if sha(ROOT/case['platform']['path'])!=case['platform']['sha256']:raise ValueError('Prepared platform package differs')
    if b['policy_mode']!=POLICY or b['user_time_cap']!='NO_USER_CAP' or b['user_CU_cap']!='NO_USER_CAP':raise ValueError('Resource policy differs')
    if require_access:
        v=read(b['access_path'])
        if sha(b['access_path'])!=b['initial_access_sha256'] or v['expires_at_epoch']<=time.time()+3120:
            raise ValueError('Fresh initial access not bound; never reuse expired R3')
    if ticket_path:
        ticket=read(ticket_path)
        expected=dict(status='PI0_SCIENCE004_A100_ADMITTED',owner_thread=OWNER,scope=SCOPE,
                      host_binding_sha256=sha(path),case_sha256=b['case_sha256'],
                      contract_sha256=case['scientific_contract_sha256'],accelerator='A100')
        if any(ticket.get(k)!=v for k,v in expected.items()):raise ValueError('Fresh exact public scope required')
    return b,case,contract


def execute(b,case,contract,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate)
    session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Owned endpoint/session differs')
    base=b['remote_prefix']+'_'+owned['notebook_uuid'].replace('-','');package=base+'/work/package'
    contents=adapters.contents(session);runtime=adapters.runtime(session)
    def call(code,label):
        output=runtime.execute_code(code,timeout=60);write(private/(label+'.json'),{'outputs':output})
        if any(v.get('output_type')=='error' for v in output):raise RuntimeError('Private remote failure: '+label)
    def upload(source,target,label):
        contents.upload(str(source),target);back=private/(label+'_readback');contents.download(target,str(back))
        if sha(source)!=sha(back):raise ValueError('Actual bootstrap upload/readback differs')
    try:
        write(run/'INIT_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],base=base))
        call('from pathlib import Path\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)','CREATE')
        uploads={'cloud_case.py':Path(__file__).with_name('cloud.py'),'finite_launcher.py':SHARED/'finite_launcher.py',
                 'CASE.json':ROOT/b['case_path'],'CONTRACT.json':ROOT/case['contract_path'],
                 'NAMESPACE.json':ROOT/b['namespace_path'],'drive_transport.py':ROOT/b['remote_transport_path'],
                 'platform.tar':ROOT/case['platform']['path']}
        for name,p in uploads.items():upload(p,base+'/'+name,name.replace('.','_'))
        upload(Path(b['access_path']),base+'/private/access.json','PRIVATE_ACCESS')
        cfg=dict(status='PUBLIC_ADMITTED_FRESH_RUNTIME',work=base+'/work',case_path=base+'/CASE.json',case_sha256=b['case_sha256'],
             owner_thread=OWNER,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],data=case['data'],
             scientific_contract_sha256=case['scientific_contract_sha256'],platform_archive=base+'/platform.tar',
             platform_archive_sha256=case['platform']['sha256'],members_sha256=case['platform']['members'],
             access_path=base+'/private/access.json',transport_path=base+'/drive_transport.py',namespace=base+'/NAMESPACE.json',
             capacity=case['capacity'])
        write(private/'CLOUD_CONFIG.json',cfg);upload(private/'CLOUD_CONFIG.json',base+'/CLOUD_CONFIG.json','CONFIG')
        write(run/'REMOTE_BINDING.json',dict(base=base,package=package,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid']))
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid']))
        try:call('import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(base)+');log=(b/"launcher_stdout.log").open("xb");p=subprocess.Popen([sys.executable,"-B",str(b/"finite_launcher.py"),"--base",str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)','DISPATCH')
        except Exception as e:write(run/'DISPATCH_UNKNOWN.json',dict(error_type=type(e).__name__,reexec=False))
        renewal_binding=dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],science_contract_sha256=case['scientific_contract_sha256'],
                             producer_sha256=b['producer_sha256'],remote_private=base+'/private')
        exchange=Exchange(HostEvent(ROOT,private/'renewal',b['access_path'],package,renewal_binding,contents,adapters.drive,protect))
        stop_sent=False;stop_started=None;number=0
        while True:
            number+=1
            expiry=session.token_expires_at
            if not exchange.failed and expiry is not None and expiry.timestamp()<=time.time()+180:
                try:
                    # Refresh only this UUID's proxy, never assign or create a kernel.
                    with adapters.hold(dict(owner_thread=OWNER,run_id=b['scientific_task_id'])) as held:
                        refreshed=reconcile(run,OWNER,b['scientific_task_id'],provider,capture,bind=True,
                                            assert_held=held.assert_held)
                    if refreshed['status']!='EXACT_RESPONSE_BOUND':raise RuntimeError('Owned runtime proxy could not be reconciled')
                    session=adapters.store.get(b['alias'])
                    if session.endpoint!=owned['endpoint']:raise ValueError('Proxy refresh changed owned endpoint')
                    contents=adapters.contents(session);exchange.bridge.contents=contents
                except Exception as e:
                    exchange.failed=True
                    write(run/'PROXY_REFRESH_FAILED.json',dict(error_type=type(e).__name__,new_allocation=False))
            try:exchange.tick()
            except Exception as e:
                if not (run/'RENEWAL_FAILED.json').exists():write(run/'RENEWAL_FAILED.json',dict(error_type=type(e).__name__))
            stopping=exchange.failed or (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()
            if stopping and stop_started is None:stop_started=time.time()
            if stopping and not stop_sent:
                local=private/'SCOPED_STOP';local.write_text('SCIENCE004_SAFE_BOUNDARY_STOP',encoding='utf8')
                # One marker write only; an uncertain PUT is never compute replay.
                stop_sent=True
                try:contents.upload(str(local),package+'/STOP')
                except Exception as e:write(run/'STOP_DELIVERY_UNKNOWN.json',dict(error_type=type(e).__name__))
            final=ended=None
            try:
                contents.download(base+'/HOST_FINAL.json',str(private/('FINAL_'+str(number)+'.json')))
                final=read(private/('FINAL_'+str(number)+'.json'));ended=final['child_exit']
            except Exception:pass
            if final is None:
                try:
                    final=provider_final(adapters.drive,b,case,owned)
                    if final:ended=final['child_exit']
                except Exception:pass
            if final and ended:
                valid_closed(final,ended,b,case,owned);break
            if stop_started and time.time()-stop_started>=b['stop_grace_seconds']:
                raise RuntimeError('Safe stop grace elapsed; retain UNKNOWN and original exact closeout')
            adapters.wait(10)
        write(run/'REMOTE_FINAL.json',final);write(run/'REMOTE_JOB_EXIT.json',ended)
        cloud=final['cloud_result'];ref=cloud.get('provider')
        if not cloud.get('terminal_provider_commit') or not ref:raise RuntimeError('Closed remote has no final persisted evidence')
        if adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'])!=ref['bytes']:raise ValueError('Independent final readback differs')
        result=cloud['science_result']
        if result['status']=='PAUSED_NO_CANDIDATE':write(run/'PAUSED_PROVIDER_VERIFIED.json',result);return
        if ended['exit_code']!=0 or cloud.get('child_pass') is not True or result.get('formal_optimizer_updates')!=250:
            raise RuntimeError('Scientific run incomplete; preserve original result')
        write(run/'SCIENCE004_ACCEPTANCE.json',dict(status='SCIENCE004_CLOSED_RELEASE_PENDING',formal_optimizer_updates=250,
              registered_scientific_episodes=24,artifact=ref,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],
              scientific_effect='USE_PAIRED_RESULTS_NOT_INFERRED_FROM_EXECUTION_PASS'))
    finally:runtime.stop()


class Plan:
    guard_identity=staticmethod(guard_identity);private_error=staticmethod(protected_error);live_factory=ReadbackLiveV4
    acceptance_file='SCIENCE004_ACCEPTANCE.json';success_status='SCIENCE004_CLOSED_RELEASE_CONFIRMED'
    validate=staticmethod(validate);execute=staticmethod(execute)
    @staticmethod
    def observation(inputs):return None
    @staticmethod
    def actual_updates(run):
        path=Path(run)/'REMOTE_FINAL.json'
        return read(path)['cloud_result'].get('actual_optimizer_updates','UNKNOWN') if path.exists() else 'UNKNOWN'
