"""One new, exact-owned CPU acceptance job, using existing lifecycle primitives."""
from pathlib import Path
import importlib.util
import io
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.pusht_dataset192_cloud_20261022.common import read, write, sha
from research.pusht_dataset192_export_fix_20261023.boundary import HostBoundary
from research.pusht_dataset192_mainline_recovery_v7_20261023.route import FrozenRoute
from .small_bundle import prepare_source, materialize, LIMIT

spec = importlib.util.spec_from_file_location('independent_readback_qualified_adapter',
    ROOT/'research/pusht_dataset192_export_fix_20261023/adapter_v4.py')
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
from host_runner import acquire, closeout
from b1_student_observation_v1 import valid_closed
from consumer import guard_identity
from send_diagnostics_v3 import protected_error

TASK = 'DATA192-INDEPENDENT-READBACK-CPU-01'
OWNER = '01a1425a-d16e-7612-a366-4d9ce6d6d060'


def validate(path, ticket_path=None, root=ROOT, require_access=True):
    root = Path(root).resolve(); b = read(path)
    if (b['schema'] != 'data192.independent-readback.host.v1' or b['scope'] != TASK
            or b['scientific_task_id'] != TASK or b['owner_thread'] != OWNER
            or b['sdk_request'] != dict(variant='DEFAULT', accelerator='NONE', shape=0)
            or b['max_new_assignments'] != 1 or b['replacement_attempts'] != 0):
        raise ValueError('Exact independent readback scope required')
    for name, expected in b['source_sha256'].items():
        p = (root/name).resolve(); p.relative_to(root)
        if sha(p) != expected: raise ValueError('Frozen readback source differs: '+name)
    for name in ('run_dir', 'private_dir', 'access_path', 'initial_access_generation', 'sdk_credential_path'):
        Path(b[name]).resolve().relative_to(root)
    if Path(b['access_path']).resolve() == Path(b['initial_access_generation']).resolve():
        raise ValueError('Separate immutable initial generation required')
    if sha(root/b['source_packet_path']) != b['source_packet_sha256']:
        raise ValueError('Reader packet changed')
    source = read(root/b['source_final_path']); release = read(root/b['source_controller_final_path'])['release']
    if (sha(root/b['source_final_path']) != b['job_config']['producer_final_sha256']
            or release['status'] != 'RELEASE_CONFIRMED'
            or source['status'] != 'DATA192_SHARDS_SAVED_PENDING_INDEPENDENT_READBACK'
            or source['artifact']['artifact'] != b['job_config']['artifact']):
        raise ValueError('Original saved-and-released source required')
    if len(source['artifact']['parts']) != 41: raise ValueError('Original 41 parts required')
    if require_access:
        access = read(b['access_path'])
        if set(access) != {'access_token', 'expires_at_epoch', 'scopes'} or access['expires_at_epoch'] <= time.time()+2700:
            raise ValueError('Actual initial access reserve unavailable')
    if ticket_path:
        expected = dict(status='DATA192_INDEPENDENT_READBACK_CPU_ADMITTED', scope=TASK, owner_thread=OWNER,
            host_binding_sha256=sha(path), source_packet_sha256=b['source_packet_sha256'], hardware='CPU',
            accelerator='NONE', artifact_sha256=b['job_config']['artifact']['sha256'],
            resource_policy_mode=b['policy_mode'], user_time_cap='NO_USER_CAP', user_CU_cap='NO_USER_CAP')
        if any(read(ticket_path).get(k) != v for k, v in expected.items()):
            raise ValueError('Fresh exact public readback ticket required')
    return b, b['job_config'], b['job_config']


class Live(base.Live):
    pass


def execute(b, inputs, contract, guard, observation, run, private, provider, capture, adapters, binding_path, ticket_path):
    owned = acquire(b, guard, run, provider, capture, adapters, binding_path, ticket_path, validate)
    session = adapters.store.get(b['alias'])
    if session is None or session.endpoint != owned['endpoint']: raise ValueError('Exact verifier session required')
    remote = '/content/data192_' + owned['notebook_uuid'].replace('-', '')
    client, runtime = adapters.contents(session), adapters.runtime(session)
    context = dict(task_id=TASK, endpoint=owned['endpoint'], notebook_uuid=owned['notebook_uuid'],
        source_packet_sha256=b['source_packet_sha256'], pool_contract_id=inputs['pool_contract_id'],
        collection_contract_id=inputs['collection_contract_id'])
    write(run/'REMOTE_BINDING.json', dict(context, base=remote))
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline
    from scripts.colab_maintenance_20261021.storage.readonly_drive import create
    route = FrozenRoute(base.transport, export_mainline)
    write(run/'PROCESS_ROUTE.json', route.receipt())
    exchange_context = {k: context[k] for k in ('task_id', 'endpoint', 'notebook_uuid', 'source_packet_sha256')}
    def verify_probe(proof, candidate):
        if proof.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not 0 < proof['bytes'] <= 4096:
            raise ValueError('Small activation proof required')
        api = create(ROOT/b['drive_transport_path'], b['original_drive_transport_sha256'], candidate, session=route.session())
        buffer = io.BytesIO(); n = api.verify_bytes(proof['file_id'], proof['sha256'], proof['bytes'], buffer)
        value = json.loads(buffer.getvalue())
        if n != proof['bytes'] or value.get('request_id') != candidate.parent.name or any(value.get(k) != v for k, v in exchange_context.items()):
            raise ValueError('Activation proof context differs')
    exchange = HostBoundary(client, remote, private/'access_exchange', b['access_path'], exchange_context, route.export, verify_probe)
    def call(code, label):
        result = runtime.execute_code(code, timeout=60)
        write(private/(label+'_OUTPUTS.json'), dict(outputs=result))
        if any(v.get('output_type') == 'error' for v in result): raise RuntimeError(label+' failed')
    def upload(path, name):
        client.upload(str(path), remote+'/'+name)
        back = private/('READBACK_'+name.replace('/', '_')); client.download(remote+'/'+name, str(back))
        if sha(path) != sha(back): raise ValueError('Bootstrap exact readback differs')
    try:
        call('from pathlib import Path\nb=Path('+repr(remote)+');assert not b.exists();b.mkdir();(b/"private").mkdir(mode=0o700)', 'CREATE_READER_ROOT')
        for name, relative in b['bootstrap'].items(): upload(ROOT/relative, name)
        packet_root = private/'PACKET_UPLOAD'; packet = prepare_source(ROOT/b['source_packet_path'], packet_root)
        for part in packet['parts']: upload(packet_root/part['name'], part['name'])
        upload(packet_root/'SOURCE_PACKET_UPLOAD.json', 'SOURCE_PACKET_UPLOAD.json')
        try:
            call('import sys\nfrom pathlib import Path\nb=Path('+repr(remote)+');sys.path.insert(0,str(b));from bootstrap_packet import materialize;print(materialize(b))', 'MATERIALIZE_ONCE')
        except Exception as exc: write(run/'MATERIALIZE_RETURN_UNKNOWN.json', dict(error_type=type(exc).__name__, reexec=False))
        restored = private/'PACKET_REASSEMBLED.json'; client.download(remote+'/PACKET_REASSEMBLED.json', str(restored)); proof = read(restored)
        if proof.get('sha256') != b['source_packet_sha256'] or proof.get('bytes') != packet['raw_bytes']:
            raise ValueError('Actual reassembly proof differs')
        write(run/'PACKET_REASSEMBLY_READBACK.json', dict(proof, compressed_parts_full_roundtrip=True,
              raw_tar_downloaded_to_host=False, raw_tar_rechecked_by_cloud_before_IO=True, execute_replayed=False))
        upload(Path(b['access_path']), 'private/access.json')
        config = dict(inputs, **context); write(private/'JOB_CONFIG.json', config); upload(private/'JOB_CONFIG.json', 'JOB_CONFIG.json')
        write(run/'COMPUTE_DISPATCH_INTENT.json', dict(context, original_parts=41, native=0, model=0, training=0))
        code = 'import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(remote)+');log=(b/"launcher_stdout.log").open("xb");p=subprocess.Popen([sys.executable,"-B",str(b/"job_launcher.py"),"--base",str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)'
        try: call(code, 'READBACK_DISPATCH_ONCE')
        except Exception as exc: write(run/'DISPATCH_RETURN_UNKNOWN.json', dict(error_type=type(exc).__name__, reexec=False))
        sequence = 0
        while True:
            sequence += 1; seen = {}; errors = []
            try: exchange.tick()
            except Exception as exc: errors.append(dict(operation='ACCESS_EXCHANGE', error_type=type(exc).__name__))
            for name in ('RETURN_READY.json', 'RETURN_ERROR.json', 'STATE.json'):
                try:
                    path = private/('OBS_'+str(sequence)+'_'+name); client.download(remote+'/'+name, str(path)); seen[name] = read(path)
                except Exception as exc: errors.append(dict(operation=name, error_type=type(exc).__name__))
            write(run/('OBSERVATION_'+str(sequence)+'.json'), dict(files=seen, unavailable=errors, worker_failure_inferred=False))
            if 'RETURN_ERROR.json' in seen: raise RuntimeError('Cloud metadata bundle failed')
            if 'RETURN_READY.json' in seen:
                if any(seen['RETURN_READY.json'].get(k) != v for k, v in context.items()): raise ValueError('Return identity differs')
                break
            if ((run/'STOP').exists() or (run/'guard/GUARD_STOP_REQUEST.json').exists()) and not (run/'STOP_UPLOADED.json').exists():
                (private/'STOP').touch(); client.upload(str(private/'STOP'), remote+'/STOP'); write(run/'STOP_UPLOADED.json', dict(epoch=time.time()))
            if time.time()+120 >= read(b['access_path'])['expires_at_epoch']: raise TimeoutError('Actual access closeout reserve')
            adapters.wait(15)
        parts_dir = private/'RETURN_PARTS'; parts_dir.mkdir()
        client.download(remote+'/return_packet/RETURN_MANIFEST.json', str(parts_dir/'RETURN_MANIFEST.json'))
        manifest = read(parts_dir/'RETURN_MANIFEST.json')
        if manifest.get('context') != context or not 0 < len(manifest['parts']) <= 512: raise ValueError('Return bundle scope differs')
        for index, part in enumerate(manifest['parts']):
            name = 'return_'+str(index).zfill(4)+'.bin'
            if part['name'] != name or not 0 < part['bytes'] <= LIMIT: raise ValueError('Return chunk identity differs')
            client.download(remote+'/return_packet/'+name, str(parts_dir/name))
        result_root = run/'RETURNED'; receipt = materialize(parts_dir, result_root, context)
        write(run/'RETURN_BUNDLE_READBACK.json', receipt)
        final, ended = read(result_root/'FINAL.json'), read(result_root/'JOB_EXIT.json')
        valid_closed(final, ended, context)
        if ended['exit_code'] != 0 or final['status'] != 'DATA192_FRESH_CPU_FULL_READBACK_AND_METADATA_PASS':
            raise ValueError('Independent cloud verifier did not pass')
        if (not final.get('independent_CPU') or final['remote_boot_id'] == inputs['producer_boot_id']
                or final['artifact']['artifact'] != inputs['artifact'] or final['full_readback']['verified_parts'] != 41):
            raise ValueError('Independent complete source proof differs')
        release = closeout(b, run, provider, capture, adapters)
        write(run/'VERIFIER_RELEASE.json', release)
        if release['status'] != 'RELEASE_CONFIRMED': raise ValueError('Verifier release not confirmed')
        write(run/'READBACK_ACCEPTANCE.json', dict(status='DATA192_FRESH_CPU_INDEPENDENT_READBACK_VERIFIED_RELEASED',
            final=final, verifier_release=release, source_release=read(ROOT/b['source_controller_final_path'])['release'],
            returned_files=receipt, VM_calls=1, original_objects_written=0, source_export_repeated=False))
    finally:
        runtime.stop()


class Plan:
    validate = staticmethod(validate); guard_identity = staticmethod(guard_identity)
    private_error = staticmethod(protected_error); live_factory = Live; execute = staticmethod(execute)
    acceptance_file = 'READBACK_ACCEPTANCE.json'
    success_status = 'DATA192_FRESH_CPU_INDEPENDENT_READBACK_VERIFIED_RELEASED'
    @staticmethod
    def observation(inputs): return None
    @staticmethod
    def actual_updates(run): return 0
