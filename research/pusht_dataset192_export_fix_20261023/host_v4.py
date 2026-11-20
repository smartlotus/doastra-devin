"""Successor DATA192 host: unchanged PUT60/DIRECT lifecycle plus boundary exchange."""
from pathlib import Path
import json,sys,time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_cloud_20261022.common import read,write,sha
from research.pusht_dataset192_export_fix_20261023.boundary import HostBoundary
from research.pusht_dataset192_export_fix_20261023.metadata import collect as collect_metadata
from importlib.util import spec_from_file_location,module_from_spec

def load_module(path,name):
    spec=spec_from_file_location(name,path);mod=module_from_spec(spec);spec.loader.exec_module(mod);return mod

base_host=load_module(HERE/'adapter_v4.py','data192_original_put60')
original=base_host.original
acquire=original.acquire;closeout=original.closeout;valid_closed=original.valid_closed
provider_delivery=original.provider_delivery;TASK=original.TASK

def accept(final,inputs):
    from research.pusht_dataset192_export_fix_20261023.sharded import validate as validate_parts,SCHEMA
    if final.get('status')!='DATA192_SHARDS_SAVED_PENDING_INDEPENDENT_READBACK':raise ValueError('Saved shards outcome required')
    ref=final['artifact'];validate_parts(ref)
    if ref.get('transport_schema')!=SCHEMA or any(k in ref for k in ('file_id','bytes','sha256')):
        raise ValueError('Unambiguous ordered shards interface required')
    # Reuse unchanged scientific receipt checks; descriptor qualification is not
    # independent archive verification and never receives final admission here.
    scientific=dict(final,status='DATA192_PORTABLE_PROVIDER_COMMITTED',artifact=ref['descriptor'])
    return original.accept(scientific,inputs)

def validate(path,ticket_path=None,root=ROOT,require_access=True):
    b,inputs,contract=base_host.validate(path,ticket_path,root,require_access)
    if b.get('export_fix_revision')!='GET_BOUNDARY_V4_GZIP32K':raise ValueError('Exact export fix revision required')
    for name in ('host_v4.py','entry_v4.py','cloud_job.py','download.py','boundary.py','prepare.py','launch_v4.py','failure.py','metadata.py','sharded.py','verify_saved_v4.py','readback_boundary.py','bootstrap_packet.py'):
        source=Path(__file__).parent/name
        if b['source_sha256'].get(source.relative_to(ROOT).as_posix())!=sha(source):raise ValueError('Unbound export-fix source:'+name)
    if not b.get('access_projection') or Path(b['access_path']).resolve()!=Path(b['access_projection']).resolve():
        raise ValueError('Separate active projection required')
    if Path(b['access_path']).resolve()==Path(b['initial_access_generation']).resolve():raise ValueError('Immutable generation cannot be active projection')
    return b,inputs,contract

def execute(b,inputs,contract,guard,observation,run,private,provider,capture,adapters,binding_path,ticket_path):
    owned=acquire(b,guard,run,provider,capture,adapters,binding_path,ticket_path,validate);session=adapters.store.get(b['alias'])
    if session is None or session.endpoint!=owned['endpoint']:raise ValueError('Owned DATA192 session differs')
    base='/content/data192_'+owned['notebook_uuid'].replace('-','');client=adapters.contents(session);runtime=adapters.runtime(session)
    context=dict(task_id=TASK,endpoint=owned['endpoint'],notebook_uuid=owned['notebook_uuid'],source_packet_sha256=b['source_packet_sha256'],pool_contract_id=inputs['pool_contract_id'],collection_contract_id=inputs['collection_contract_id'])
    write(run/'REMOTE_BINDING.json',dict(context,base=base))
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline
    boundary_context={k:context[k] for k in ('task_id','endpoint','notebook_uuid','source_packet_sha256')}
    def verify_probe(proof,candidate):
        import io
        value=read(candidate)
        from scripts.colab_maintenance_20261021.storage.readonly_drive import create
        api=create(ROOT/b['drive_transport_path'],b['original_drive_transport_sha256'],candidate,
                   session=base_host.transport.plain_session())
        if proof.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not 0<proof['bytes']<=4096:raise ValueError('Full provider probe required')
        data=io.BytesIO();count=api.verify_bytes(proof['file_id'],proof['sha256'],proof['bytes'],data)
        if count!=proof['bytes'] or proof['bytes']>4096:raise ValueError('Activation provider proof differs')
        probe=json.loads(data.getvalue())
        if probe.get('request_id')!=candidate.parent.name:raise ValueError('Probe request differs')
        if any(probe.get(k)!=v for k,v in boundary_context.items()):raise ValueError('Foreign activation proof')
    exchange=HostBoundary(client,base,private/'access_exchange',b['access_path'],boundary_context,export_mainline,verify_probe)
    def call(code,label):
        values=runtime.execute_code(code,timeout=60);write(private/(label+'_OUTPUTS.json'),dict(outputs=values))
        if any(v.get('output_type')=='error' for v in values):raise RuntimeError(label+' failed; private outputs retained')
    def upload(path,name):
        client.upload(str(path),base+'/'+name);target=private/('READBACK_'+name.replace('/','_'));client.download(base+'/'+name,str(target))
        if sha(path)!=sha(target):raise ValueError('Full bootstrap byte readback differs')
    try:
        call('from pathlib import Path\nb=Path('+repr(base)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)','REMOTE_CREATE')
        for name,relative in b['bootstrap'].items():upload(ROOT/relative,name)
        from research.pusht_dataset192_export_fix_20261023.bootstrap_packet import prepare as prepare_packet
        packet_dir=private/'PACKET_UPLOAD';packet=prepare_packet(ROOT/b['source_packet_path'],packet_dir)
        if packet['raw_sha256']!=b['source_packet_sha256']:raise ValueError('Scientific source packet changed')
        for part in packet['parts']:upload(packet_dir/part['name'],part['name'])
        upload(packet_dir/'SOURCE_PACKET_UPLOAD.json','SOURCE_PACKET_UPLOAD.json')
        try:
            call('import sys\nfrom pathlib import Path\nb=Path('+repr(base)+');sys.path.insert(0,str(b));from bootstrap_packet import materialize;print(materialize(b))','PACKET_MATERIALIZE_ONCE')
        except Exception as exc:
            write(run/'PACKET_MATERIALIZE_RETURN_UNKNOWN.json',dict(error_type=type(exc).__name__,reexec=False))
        # One read-only reconciliation, whether execute returned or was ambiguous.
        assembled=private/'PACKET_REASSEMBLED.json';client.download(base+'/PACKET_REASSEMBLED.json',str(assembled))
        proof=read(assembled)
        target=private/'RESTORED_SOURCE_PACKET.tar';client.download(base+'/SOURCE_PACKET.tar',str(target))
        if (proof.get('status')!='ORIGINAL_SOURCE_TAR_REASSEMBLED' or proof.get('sha256')!=b['source_packet_sha256']
                or proof.get('bytes')!=packet['raw_bytes'] or target.stat().st_size!=packet['raw_bytes'] or sha(target)!=b['source_packet_sha256']):
            raise ValueError('Actual reconstructed source packet readback differs')
        write(run/'PACKET_REASSEMBLY_READBACK.json',dict(proof,execute_replayed=False))
        upload(Path(b['access_path']),'private/access.json')
        config=dict(inputs);config.update(context);write(private/'JOB_CONFIG.json',config);upload(private/'JOB_CONFIG.json','JOB_CONFIG.json')
        write(run/'COMPUTE_DISPATCH_INTENT.json',dict(context,raw_archive_limit=96,native=0,model=0,training=0))
        code='import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(base)+');log=(b/"launcher_stdout.log").open("xb");p=subprocess.Popen([sys.executable,"-B",str(b/"job_launcher.py"),"--base",str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)'
        try:call(code,'CPU_EXPORT_DISPATCH')
        except Exception as exc:write(run/'DISPATCH_RETURN_UNKNOWN.json',dict(error_type=type(exc).__name__,reexec=False))
        n=0
        while True:
            n+=1;seen={};errors=[]
            try:exchange.tick()
            except Exception as exc:
                # Absent request/ACTIVE is ordinary observation; any failed claimed
                # event stays claimed and the VM cannot proceed without CONFIRM.
                errors.append(dict(name='ACCESS_EXCHANGE',error_type=type(exc).__name__))
            for name in ('FINAL.json','JOB_EXIT.json','STATE.json'):
                try:
                    target=private/('OBS_'+str(n)+'_'+name);client.download(base+'/'+name,str(target));seen[name]=read(target)
                except Exception as exc:errors.append(dict(name=name,error_type=type(exc).__name__))
            final=seen.get('FINAL.json');ended=seen.get('JOB_EXIT.json')
            if not(final and ended):
                try:
                    delivered=provider_delivery(adapters.drive,b,context)
                    if delivered:final=delivered['final'];ended=delivered['job_exit']
                except Exception as exc:errors.append(dict(name='PROVIDER_FINAL',error_type=type(exc).__name__))
            write(run/('OBSERVATION_'+str(n)+'.json'),dict(files=seen,unavailable=errors,worker_failure_inferred=False))
            if final and ended:valid_closed(final,ended,context);break
            if ((run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()) and not (run/'STOP_UPLOADED.json').exists():
                (private/'STOP').touch();client.upload(str(private/'STOP'),base+'/STOP');write(run/'STOP_UPLOADED.json',dict(epoch=time.time()))
            if time.time()+120>=read(b['access_path'])['expires_at_epoch']:raise TimeoutError('Actual access ending; preserve original partial state')
            adapters.wait(15)
        write(run/'REMOTE_FINAL.json',final);write(run/'REMOTE_JOB_EXIT.json',ended)
        if ended['exit_code']!=0:raise RuntimeError('CPU child failed; original result preserved')
        receipt=accept(final,inputs)
        metadata=collect_metadata(client,base,run,final)
        write(run/'SCIENTIFIC_METADATA_READBACK.json',metadata)
        released=closeout(b,run,provider,capture,adapters);write(run/'RELEASE_BEFORE_FULL_READBACK.json',released)
        if released['status']!='RELEASE_CONFIRMED':raise RuntimeError('Exact CPU release unconfirmed')
        write(run/'DATA192_SAVED_RELEASED_PENDING_READBACK.json',dict(
            status='SAVED_RELEASED_PENDING_INDEPENDENT_READBACK',admission=receipt,
            artifact=final['artifact'],scientific_metadata=metadata,release=released,
            independent_full_provider_readback=False,actual_optimizer_updates=0,actual_native_calls=0,actual_model_calls=0,**context))
    finally:runtime.stop()

class Plan(base_host.Plan):
    validate=staticmethod(validate)
    execute=staticmethod(execute)
