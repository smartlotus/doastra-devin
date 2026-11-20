"""Formal MX Plan on the existing Windows allocation/guard lifecycle."""
from pathlib import Path
import sys
import time
import importlib.util
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,atomic
from research.act_time_mix_20261021.formal_v1.inputs import asset
from .host_support import validate_packet,wrapper_path,refreshing_contents
from .access_host import Exchange
from research.act_time_mix_20261021.formal_v1.private_acl import exact

ROOT=Path(__file__).resolve().parents[2]
SHARED=ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'
sys.path.insert(0,str(SHARED))
DIRECT=ROOT/'reports/pusht_dataset192_cloud_20261022/direct_host_v2/transport_v2.py'
if sha(DIRECT)!='c602d68e04f64cf54b1ece3b04a4e509b4b825f942bc7c7fd09b9fd72810153f':
    raise ValueError('Qualified direct/proxy task transport differs')
spec=importlib.util.spec_from_file_location('transport',DIRECT)
direct_transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(direct_transport)
if 'consumer' in sys.modules:raise RuntimeError('Formal host needs a fresh process before shared transport imports')
sys.modules['transport']=direct_transport
from host_runner import acquire,closeout
from consumer import guard_identity
from contents_readback_v6 import ReadbackLiveV6
from send_diagnostics_v3 import protected_error


class Plan:
    guard_identity=staticmethod(guard_identity)
    private_error=staticmethod(protected_error)
    live_factory=ReadbackLiveV6
    acceptance_file='FORMAL_ACCEPTANCE.json'
    success_status='MX_FORMAL_TRAINING_EVALUATION_PASS_RELEASED'

    def validate(self,path,ticket_path=None,root=ROOT,require_access=True):
        root=Path(root);b=read(path)
        if b.get('schema')!='mx01.formal.windows.host.v2' or b.get('status')!='FROZEN_READY':
            raise ValueError('Formal host binding UNBOUND/not frozen')
        expected=dict(owner_thread='01a1697a-601b-7c50-bc59-0cda4d940adf',scope='MX-FORMAL-ACTUAL-20261024',
                      ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',qualification_only=False,
                      automatic_replacement=False,user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
        if any(b.get(k)!=v for k,v in expected.items()):raise ValueError('Exact formal owner/scope required')
        if (b.get('scientific_task_id')!='MX-FORMAL-ACTUAL-20261024'
                or b.get('sdk_request')!=dict(variant='GPU',accelerator='T4',shape=0)
                or b.get('max_new_assignments')!=1 or b.get('replacement_attempts')!=0):
            raise ValueError('Exact finite MX task/T4/one allocation required')
        c=validate_packet(root,b)
        wrapper_path(root,b)
        if any(sha(root/name)!=value for name,value in b['source_sha256'].items()):raise ValueError('Frozen source changed')
        for label in ('package','environment'):
            ref=b['references'][label]
            if not isinstance(ref,dict) or not ref.get('file_id') or len(ref.get('sha256',''))!=64 or type(ref.get('bytes')) is not int or ref['bytes']<=0:
                raise ValueError('Actual provider asset UNBOUND: '+label)
        job=b['job']
        storage=job.get('storage')
        if not isinstance(storage,dict) or any(type(storage.get(k)) is not int or storage[k]<=0 for k in ('min_free_bytes','checkpoint_reserve_bytes','max_output_bytes')):
            raise ValueError('Actual storage profile UNBOUND')
        for key in ('exchange_timeout_seconds','save_reserve_seconds','worst_case_safe_boundary_seconds'):
            if type(job.get(key)) not in (int,float) or job[key]<=0:raise ValueError('Measured runtime safety profile UNBOUND: '+key)
        validity=job.get('next_unit_validity_seconds')
        if not isinstance(validity,dict) or any(type(validity.get(k)) not in (int,float) or not 120<=validity[k]<=3500 for k in ('initial','checkpoint','episode','save')):
            raise ValueError('Measured next-unit validity UNBOUND')
        if type(b.get('host_evidence_memory_limit_bytes')) is not int or b['host_evidence_memory_limit_bytes']<=0:
            raise ValueError('Host evidence memory capacity UNBOUND')
        if b.get('output_transport_schema')!='doastra.ordered-tar-shards.v1':
            raise ValueError('Explicit MX final parts transport required')
        rb=b.get('post_release_readback')
        if (not isinstance(rb,dict) or type(rb.get('object_seconds')) not in (int,float)
                or not 0<rb['object_seconds']<=480 or type(rb.get('minimum')) not in (int,float)
                or not rb['object_seconds']+job['save_reserve_seconds']+120<=rb['minimum']<=3500):
            raise ValueError('Post-release object readback profile UNBOUND')
        if b.get('prefix_mode')!='R0_SAME_RUNTIME_FIXTURE49_CURRENT1_ANCHOR1':
            raise ValueError('Same-runtime finite prefix must be explicit; no separate qualification VM')
        for key in ('run_dir','private_dir','access_path'):
            Path(b[key]).resolve().relative_to(root.resolve())
        if require_access:
            value=read(b['access_path'])
            if set(value)!={'access_token','expires_at_epoch','scopes'} or value['expires_at_epoch']<=time.time()+b['job']['save_reserve_seconds']:
                raise ValueError('Actual active-access validity insufficient')
            exact(Path(b['access_path']).parent);exact(b['access_path'])
        if ticket_path is not None:
            ticket=read(ticket_path)
            gate=dict(status='MX_FORMAL_CASE_ADMITTED',scope=b['scope'],owner_thread=b['owner_thread'],
                      host_binding_sha256=sha(path),contract_sha256=b['contract_sha256'],allocation_requests=1,automatic_replacement=False)
            if any(ticket.get(k)!=v for k,v in gate.items()):raise ValueError('Exact formal ticket required')
        return b,b,c

    @staticmethod
    def observation(inputs):return None

    @staticmethod
    def actual_updates(run):
        p=Path(run)/'REMOTE_FINAL.json'
        if not p.exists():return 'UNKNOWN_NO_SCIENTIFIC_RECEIPT'
        result=read(p).get('result')
        return result.get('actual_optimizer_updates','UNKNOWN') if isinstance(result,dict) else 'UNKNOWN_NO_SCIENTIFIC_RECEIPT'

    def execute(self,b,inputs,c,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
        owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,self.validate)
        session=adapters.store.get(b['alias'])
        if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Exact newly owned endpoint required')
        base=b['remote_prefix']+'_'+owned['notebook_uuid'].replace('-','')
        client=refreshing_contents(adapters,session,owned,b,run)
        runtime=adapters.runtime(session);runtime_stopped=False
        fast_state=client
        from research.b1_bootstrap_confirmation_20261024.upload_confirmation import ConfirmingContents
        bootstrap=ConfirmingContents(client,base=base,endpoint=owned['endpoint'],
            notebook_uuid=owned['notebook_uuid'],private=private/'bootstrap_confirmation')
        atomic(run/'REMOTE_BINDING.json',dict(base=base,**owned))
        def execute(code,label):
            outputs=runtime.execute_code(code,timeout=60)
            atomic(private/(label+'.json'),dict(outputs=outputs))
            if any(x.get('output_type')=='error' for x in outputs):raise RuntimeError('Remote '+label+' failed')
        try:
            execute('from pathlib import Path\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700);(b/"exchanges").mkdir()','CREATE')
            uploads={'cloud_entry.py':wrapper_path(ROOT,b),
                     'case_binding.py':ROOT/'scripts/colab_maintenance_20261021/execution/case_binding.py',
                     'drive_transport.py':ROOT/b['remote_transport_path'],'NAMESPACE.json':ROOT/b['namespace_path'],
                     'private/access.json':Path(b['access_path'])}
            for name,source in uploads.items():
                bootstrap.upload(str(source),base+'/'+name);check=private/('roundtrip_'+name.replace('/','_'))
                bootstrap.download(base+'/'+name,str(check))
                if sha(check)!=sha(source):raise ValueError('Bootstrap full readback differs: '+name)
            cfg=dict(owner_thread=b['owner_thread'],endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],contract_path=b['contract_path'],
                     contract_sha256=b['contract_sha256'],transport_sha256=b['original_drive_transport_sha256'],
                     references=b['references'],job=b['job'],environment_overrides=b['environment_overrides'],
                     child_stop_grace_seconds=b['guard']['stop_grace_seconds'],
                     input_materialization=b.get('input_materialization'),input_downloads=b.get('input_downloads'))
            atomic(private/'CLOUD_CONFIG.json',cfg);bootstrap.upload(str(private/'CLOUD_CONFIG.json'),base+'/CLOUD_CONFIG.json')
            bootstrap.download(base+'/CLOUD_CONFIG.json',str(private/'roundtrip_CLOUD_CONFIG.json'))
            if sha(private/'roundtrip_CLOUD_CONFIG.json')!=sha(private/'CLOUD_CONFIG.json'):raise ValueError('Cloud config readback differs')
            producer_path=ROOT/'research/mx_formal_archive_20261024/access_producer.py'
            from binding import load_module
            producer=load_module(producer_path,'mx_formal_final_producer')
            exchange=Exchange(ROOT,dict(endpoint=owned['endpoint'],contract_sha256=b['contract_sha256'],
                host_private=str(Path(b['private_dir'])/'exchanges'),guard_active_path=b['access_path'],registration_path=b['registration_path'],
                remote_exchange_base=base+'/exchanges',remote_private=base+'/private',remote_active_path=base+'/private/access.json',
                route_mode='DIRECT' if direct_transport.route() is None else 'EXISTING_LOOPBACK_PROXY',
                save_reserve_seconds=b['job']['save_reserve_seconds'],next_unit_validity_seconds=b['job']['next_unit_validity_seconds']),
                client,producer,lambda ref:adapters.drive.verify_bytes(ref['file_id'],ref['sha256'],ref['bytes']),exact)
            atomic(run/'COMPUTE_DISPATCH_INTENT.json',dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],epoch=time.time()))
            try:execute('import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(base)+')\nlog=(b/"wrapper.log").open("xb")\np=subprocess.Popen([sys.executable,"-B",str(b/"cloud_entry.py"),"--base",str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\nprint(p.pid)','DISPATCH')
            except Exception as exc:atomic(run/'DISPATCH_UNKNOWN.json',dict(error_type=type(exc).__name__,replay=False))
            number=0;stop_sent=False
            while True:
                number+=1;seen={};errors=[]
                # Poll the small worker request before potentially slow terminal
                # readbacks. This GET has the qualified10/20 transport, no retry.
                access_pending=False
                for name in ('STATE.json','work/run/STATE.json'):
                    p=private/f'obs{number}_{name.replace("/","_")}'
                    try:fast_state.download(base+'/'+name,str(p));seen[name]=read(p)
                    except Exception as exc:errors.append(dict(file=name,error_type=type(exc).__name__))
                    state=seen.get(name,{})
                    if state.get('stage')=='NEED_ACCESS':
                        access_pending=exchange.tick(state) not in ('ACTIVE_CONFIRMED','ALREADY_CONFIRMED')
                        break
                for name in (() if access_pending else ('HOST_FINAL.json',)):
                    p=private/f'obs{number}_{name.replace("/","_")}.json'
                    try:client.download(base+'/'+name,str(p));seen[name]=read(p)
                    except Exception as exc:errors.append(dict(file=name,error_type=type(exc).__name__))
                if (run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists():
                    if not stop_sent:
                        p=private/'REMOTE_STOP';p.write_text('MX scoped safe boundary stop\n')
                        client.upload(str(p),base+'/STOP')
                        if seen.get('STATE.json',{}).get('phase')=='FORMAL_CHILD':client.upload(str(p),base+'/work/run/STOP')
                        stop_sent=True
                atomic(run/f'OBSERVATION_{number}.json',dict(files=seen,unavailable=errors,epoch=time.time(),worker_failure_inferred=False))
                if 'HOST_FINAL.json' in seen:
                    final=seen['HOST_FINAL.json'];break
                if time.time()+b['job']['save_reserve_seconds']>=read(b['access_path'])['expires_at_epoch']:
                    raise TimeoutError('Actual active access expiry safety')
                adapters.wait(1 if access_pending else min(30,5+number))
            if any(final.get(k)!=v for k,v in dict(endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],contract_sha256=b['contract_sha256']).items()):
                raise ValueError('Foreign formal final')
            atomic(run/'REMOTE_FINAL.json',final)
            ended=final.get('child_exit');result=final.get('result',{})
            if not final['terminal_provider_commit'] or final.get('archive_closed_before_publication') is not True:
                raise ValueError('No complete immutable final archive publication')
            if ended is not None:
                for name in ('HOST_OWNER.json','HOST_JOB_EXIT.json'):
                    client.download(base+'/'+name,str(private/('closed_'+name)))
                actual_owner=read(private/'closed_HOST_OWNER.json');actual_exit=read(private/'closed_HOST_JOB_EXIT.json')
                if (actual_exit!=ended or actual_owner['owner']!=ended['child'] or ended.get('stdout_closed') is not True
                        or any(actual_owner[k]!=owned[k] for k in ('endpoint','notebook_uuid'))
                        or type(ended['child'].get('start_ticks')) is not int or not ended['child'].get('boot_id')):
                    raise ValueError('Independent closed-child identity receipts differ')
            elif final.get('scientific_child_started') is not False:
                raise ValueError('Scientific child exit is unknown')
            ref=final['provider']
            from research.act_time_mix_20261021.formal_v1.output_transport import validate as validate_output,read_final
            validate_output(ref)
            try:runtime.stop()
            except Exception as exc:atomic(run/'RUNTIME_SOCKET_CLOSE_WARNING.json',dict(error_type=type(exc).__name__))
            runtime_stopped=True
            released=closeout(b,run,provider,capture,adapters)
            atomic(run/'RELEASE_BEFORE_FINAL_READBACK.json',released)
            if released['status']!='RELEASE_CONFIRMED':raise ValueError('Exact original runtime release unconfirmed')
            def api_for_path(path):
                if Path(path).resolve()==Path(b['access_path']).resolve():return adapters.drive
                return adapters.drive_module.create(ROOT/b['drive_transport_path'],b['original_drive_transport_sha256'],
                                                     path,session=direct_transport.plain_session())
            from .final_readback import verify
            code=verify(ROOT,b,c,owned,final,released,run,private,producer,api_for_path,exact,
                        'DIRECT' if direct_transport.route() is None else 'EXISTING_LOOPBACK_PROXY')
            if code:raise ValueError('Post-release evidence incomplete; see readback attempt result')
        finally:
            if not runtime_stopped:runtime.stop()
