"""Prospective formal host: original lifecycle and transport, task-specific evidence."""
from pathlib import Path
import io
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.pusht_dataset192_cloud_readback_20261023 import host as proven
from research.pusht_dataset192_cloud_20261022.common import read, write, sha
from research.pusht_formal_act_20261024.host_exchange import ResumableHostBoundary
from research.pusht_dataset192_mainline_recovery_v7_20261023.route import FrozenRoute
from .recovery_bundle import prepare_source, materialize, LIMIT
from host_runner import acquire, closeout
from b1_student_observation_v1 import valid_closed
from consumer import guard_identity
from send_diagnostics_v3 import protected_error

base = proven.base
TASK = 'PUSHT-FORMAL-ACT-VMLOSS-RECOVERY-20261024'
OWNER = '01a1697a-601b-7c50-bc59-0cda4d940adf'
LEDGER = 'webhelp/old/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/observations/CLOUD_PUSH_20261021_RESOURCE_INDEX.json'


def validate(path, ticket_path=None, root=ROOT, require_access=True):
    root=Path(root).resolve(); b=read(path)
    if (b.get('schema')!='formal-act.vm-loss-host.v1' or b.get('scope')!=TASK or b.get('scientific_task_id')!=TASK
            or b.get('owner_thread')!=OWNER or b.get('sdk_request')!=dict(variant='GPU',accelerator='T4',shape=0)
            or b.get('max_new_assignments')!=1 or b.get('replacement_attempts')!=0
            or b.get('policy_mode')!='NO_USER_CAP'):
        raise ValueError('Exact finite formal ACT task binding required')
    for name, expected in b['source_sha256'].items():
        source=(root/name).resolve(); source.relative_to(root)
        if sha(source)!=expected: raise ValueError('Host dependency/source drift: '+name)
    for name in ('run_dir','private_dir','access_path','initial_access_generation','sdk_credential_path'):
        Path(b[name]).resolve().relative_to(root)
    if Path(b['access_path']).resolve()==Path(b['initial_access_generation']).resolve():
        raise ValueError('Initial access generation must remain immutable')
    if sha(root/b['source_packet_path'])!=b['source_packet_sha256']: raise ValueError('Source packet drift')
    c=read(root/b['training_contract_path'])
    if sha(root/b['training_contract_path'])!=b['training_contract_sha256'] or c['contract_id']!=b['job_config']['training_contract_id']:
        raise ValueError('Exact training contract binding differs')
    if ([v['id'] for v in c['experiment']['model_order']]!=['24_7101','96_7101','24_7102','96_7102']
            or c['experiment']['updates_per_model']!=5000 or c['qualification']['physical_optimizer_updates']!=3):
        raise ValueError('Registered scientific work differs')
    prepared=read(root/b['prepared_packet_path'])
    if prepared['status']!='PACKET_FROZEN_HOST_ADMISSION_REQUIRED' or prepared['source_packet_sha256']!=b['source_packet_sha256']:
        raise ValueError('Cold packet is not frozen for launch')
    scope=read(root/b['recovery_scope_path'])
    if sha(root/b['recovery_scope_path'])!=b['job_config']['recovery_scope_sha256']:
        raise ValueError('Prospective VM-loss scope differs')
    if (scope['original_training_contract_id']!=c['contract_id'] or scope['max_new_formal_updates']!=14750
            or scope['fresh_qualification_updates']!=3 or scope['logical_final_updates']!=20000):
        raise ValueError('Exact remaining work differs')
    if b.get('resume_bundle_path') or b['job_config'].get('resume_bundle_sha256'):
        raise ValueError('Clean-pause import is not a VM-loss path')
    if b['job_config'].get('original_base')!='/content/formal_act_dd8b6a598ccc4a25a009d0c1572a1b91':
        raise ValueError('Original absolute checkpoint lineage required')
    if require_access:
        access=read(b['access_path'])
        if set(access)!={'access_token','expires_at_epoch','scopes'} or access['expires_at_epoch']<=time.time()+2700:
            raise ValueError('Actual initial access reserve unavailable')
    if ticket_path:
        expected=dict(status='FORMAL_ACT_VMLOSS_GPU_ADMITTED',scope=TASK,owner_thread=OWNER,
            host_binding_sha256=sha(path),source_packet_sha256=b['source_packet_sha256'],
            training_contract_id=c['contract_id'],hardware='GPU',accelerator='T4',
            resource_policy_mode='NO_USER_CAP',user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP')
        ticket=read(ticket_path)
        if any(ticket.get(k)!=v for k,v in expected.items()): raise ValueError('Fresh exact GPU ticket required')
        ledger=read(root/LEDGER)
        if ledger.get('coordinator_thread')!=OWNER: raise ValueError('Public resource ownership changed')
        rows=[v for v in ledger['reservations'] if v.get('ticket_sha256')==sha(ticket_path)]
        if len(rows)!=1 or rows[0].get('owner_thread')!=OWNER or rows[0].get('host_binding_sha256')!=sha(path):
            raise ValueError('Ticket absent from original public ledger')
    return b,b['job_config'],c


class Live(base.Live):
    def contents(self,session):
        owned=read(Path(self.binding['run_dir'])/'BINDING.json')
        if session.endpoint!=owned['endpoint']:raise ValueError('Owned endpoint differs')
        return base.original.ReadbackLiveV6.contents(self,session)


def make_exchange(b, client, remote, private, context, *, restore=False):
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline
    from scripts.colab_maintenance_20261021.storage.readonly_drive import create
    route = FrozenRoute(base.transport, export_mainline)
    write(private/'PROCESS_ROUTE.json', route.receipt())
    exchange_context = dict(context)
    def verify_probe(proof, candidate):
        if proof.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not 0 < proof['bytes'] <= 4096:
            raise ValueError('Small activation proof required')
        api = create(ROOT/b['drive_transport_path'], b['original_drive_transport_sha256'], candidate, session=route.session())
        buffer = io.BytesIO(); n = api.verify_bytes(proof['file_id'], proof['sha256'], proof['bytes'], buffer)
        value = json.loads(buffer.getvalue())
        if n != proof['bytes'] or value.get('request_id') != candidate.parent.name or any(value.get(k) != v for k, v in exchange_context.items()):
            raise ValueError('Activation proof context differs')
    exchange = ResumableHostBoundary(client, remote, private/'access_exchange', b['access_path'], exchange_context, route.export, verify_probe)
    if restore: exchange.restore()
    return exchange


def execute(b, inputs, contract, guard, observation, run, private, provider, capture, adapters, binding_path, ticket_path):
    owned = acquire(b, guard, run, provider, capture, adapters, binding_path, ticket_path, validate)
    session = adapters.store.get(b['alias'])
    if session is None or session.endpoint != owned['endpoint']: raise ValueError('Exact verifier session required')
    remote = b['job_config'].get('original_base') or '/content/formal_act_' + owned['notebook_uuid'].replace('-', '')
    from research.pusht_host_repair_20261024.proxy_renew import original_proxy,RefreshingContents
    fresh=original_proxy(adapters.client,owned,b,adapters.contents)
    renewing=RefreshingContents(fresh['client'],fresh['expiry'],owned['endpoint'],
        lambda:original_proxy(adapters.client,owned,b,adapters.contents),
        lambda event:write(run/('PROXY_'+str(event['generation'])+'.json'),event))
    client=base.ConfirmingContents(renewing,base=remote,endpoint=owned['endpoint'],
        notebook_uuid=owned['notebook_uuid'],private=private/'bootstrap_uploads')
    runtime=adapters.runtime(session)
    context = dict(task_id=TASK, endpoint=owned['endpoint'], notebook_uuid=owned['notebook_uuid'],
        source_packet_sha256=b['source_packet_sha256'])
    write(run/'REMOTE_BINDING.json', dict(context, base=remote))
    exchange = make_exchange(b, client, remote, private, context)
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
        if b.get('resume_bundle_path'):
            from .resume_bundle import chunks
            directory=private/'RESUME_UPLOAD';parts=chunks(ROOT/b['resume_bundle_path'],directory)
            for part in parts['parts']: upload(directory/part['name'],part['name'])
            upload(directory/'RESUME_PARTS.json','RESUME_PARTS.json')
        upload(Path(b['access_path']), 'private/access.json')
        config = dict(inputs, **context); write(private/'JOB_CONFIG.json', config); upload(private/'JOB_CONFIG.json', 'JOB_CONFIG.json')
        write(run/'COMPUTE_DISPATCH_INTENT.json', dict(context, qualification_physical_updates=3, formal_models=3, formal_updates=14750, logical_campaign_updates=20000, historical_lost_compute="UNKNOWN", evaluation_episodes=0))
        code = 'import subprocess,sys\nfrom pathlib import Path\nb=Path('+repr(remote)+');log=(b/"launcher_stdout.log").open("xb");p=subprocess.Popen([sys.executable,"-B",str(b/"job_launcher.py"),"--base",str(b)],cwd=b,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print(p.pid)'
        if session.token_expires_at.timestamp()<=time.time()+120:raise RuntimeError('Original runtime proxy expired before dispatch')
        try: call(code, 'FORMAL_DISPATCH_ONCE')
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
        collect_closed(client, remote, context, run, private)
    finally:
        runtime.stop()


def collect_closed(client, remote, context, run, private):
    """Read existing bounded output only; never dispatch or replay cloud work."""
    parts_dir = private/'RETURN_PARTS'; parts_dir.mkdir()
    client.download(remote+'/return_packet/RETURN_MANIFEST.json', str(parts_dir/'RETURN_MANIFEST.json'))
    manifest = read(parts_dir/'RETURN_MANIFEST.json')
    if manifest.get('context') != context or not 0 < len(manifest['parts']) <= 512: raise ValueError('Return bundle scope differs')
    for index, part in enumerate(manifest['parts']):
        name = 'return_'+str(index).zfill(4)+'.bin'
        if part['name'] != name or not 0 < part['bytes'] <= LIMIT: raise ValueError('Return chunk identity differs')
        client.download(remote+'/return_packet/'+name, str(parts_dir/name))
    result_root = run/'RETURNED'; receipt = materialize(parts_dir, result_root, context)
    (run/'RETURN_BUNDLE_MANIFEST.json').write_bytes((parts_dir/'RETURN_MANIFEST.json').read_bytes())
    write(run/'RETURN_BUNDLE_READBACK.json', receipt)
    final, ended = read(result_root/'FINAL.json'), read(result_root/'JOB_EXIT.json')
    valid_closed(final, ended, context)
    from .child_evidence import audit
    children=audit(result_root,final)
    if ended['exit_code'] != 0 or not final.get('all_training_children_closed'):
        raise ValueError('Actual training child closeout not confirmed')
    write(run/'ORIGINAL_CLOUD_FINAL.json', final)
    if not final.get('release_eligible'):
        raise ValueError('Original evidence requires reconciliation before release')
    if final.get('persistence_unknown_status_paths'):
        raise ValueError('Provider outcome remains uncertain; retain original VM')
    write(run/'SAFE_TO_RELEASE.json', dict(context, returned_bundle_sha256=sha(parts_dir/'RETURN_MANIFEST.json'),
        final_sha256=sha(result_root/'FINAL.json'), original_job_exit_sha256=sha(result_root/'JOB_EXIT.json'),
        status='ACTUAL_CHILDREN_CLOSED_DURABLE_BOUNDARY', children=children,epoch=time.time()))
    if final['status'] == 'FOUR_FORMAL_MODELS_PROVIDER_VERIFIED':
        if final['proven_formal_updates'] != 20000 or final['proven_engineering_updates'] != 3:
            raise ValueError('Actual formal call accounting differs')
        write(run/'TRAINING_ACCEPTANCE.json', dict(status='FOUR_FORMAL_MODELS_PROVIDER_VERIFIED',
            final=final, returned_files=receipt, evaluation_episodes=0))


def safe_release(run, b, *, evidence=None):
    """Do not equate a stopped outer controller with stopped, durable training."""
    if not (run/'COMPUTE_DISPATCH_INTENT.json').exists(): return True
    evidence = run if evidence is None else Path(evidence)
    if not (evidence/'SAFE_TO_RELEASE.json').is_file(): return False
    proof=read(evidence/'SAFE_TO_RELEASE.json'); context=read(run/'REMOTE_BINDING.json')
    final_path=evidence/'RETURNED/FINAL.json'; exit_path=evidence/'RETURNED/JOB_EXIT.json'
    if sha(final_path)!=proof['final_sha256'] or sha(exit_path)!=proof['original_job_exit_sha256']:
        raise ValueError('Release evidence changed')
    expected={k:context[k] for k in ('task_id','endpoint','notebook_uuid','source_packet_sha256')}
    owned=read(run/'BINDING.json')
    if (expected['task_id'] != TASK or expected['source_packet_sha256'] != b['source_packet_sha256']
            or any(proof.get(k) != v for k,v in expected.items())
            or expected['endpoint']!=owned['endpoint'] or expected['notebook_uuid']!=owned['notebook_uuid']):
        raise ValueError('Release evidence belongs to another allocation')
    dispatch=read(run/'COMPUTE_DISPATCH_INTENT.json')
    if any(dispatch.get(k)!=v for k,v in expected.items()): raise ValueError('Dispatch identity differs')
    if proof.get('status')!='ACTUAL_CHILDREN_CLOSED_DURABLE_BOUNDARY': return False
    if sha(evidence/'RETURN_BUNDLE_MANIFEST.json')!=proof['returned_bundle_sha256']: raise ValueError('Return manifest changed')
    final=read(final_path); ended=read(exit_path); valid_closed(final,ended,expected)
    from .child_evidence import audit
    if audit(evidence/'RETURNED',final)!=proof['children']:raise ValueError('Actual child evidence changed')
    return (ended['exit_code']==0 and final.get('status') in ('FOUR_FORMAL_MODELS_PROVIDER_VERIFIED','PAUSED_SAFE_BOUNDARY')
            and final.get('all_training_children_closed') is True and final.get('release_eligible') is True
            and final.get('persistence_unknown_status_paths')==[]
            and final.get('uncommitted_compute_unknown') is False)


def run(binding_path, ticket_path, *, only_closeout=False):
    """Use original allocation/release primitives with a formal persistence barrier."""
    from scripts.colab_maintenance_20261021.runtime.lifecycle_v2 import OfficialProvider, process_observation
    from scripts.colab_maintenance_20261021.runtime.capture import make_capture, protect
    if sys.platform!='win32': raise RuntimeError('Existing native Windows controller required')
    b,inputs,c=validate(binding_path,ticket_path,require_access=not only_closeout)
    b=dict(b,project_root=str(ROOT)); directory=Path(b['run_dir']); private=Path(b['private_dir'])
    if not directory.is_dir(): raise ValueError('Original retained guard must create the run')
    private.mkdir(parents=True,exist_ok=True); protect(private)
    if only_closeout:
        guard=read(directory/'guard/OWNER.json')
        if process_observation(guard)['status']!='MATCH': raise ValueError('Original retained guard absent; explicit recovery required')
    else:
        guard=guard_identity(directory)
    live=Live(b); live.setup(private,closeout_only=only_closeout)
    provider=OfficialProvider(live.client,live.store); capture=make_capture(private/'SDK_RESPONSES')
    error=None; release=dict(status='NO_ASSIGNMENT_REQUEST')
    try:
        if not only_closeout:
            execute(b,inputs,c,guard,None,directory,private,provider,capture,live,binding_path,ticket_path)
    except BaseException as exc:
        error=protected_error(private,'CONTROLLER_ERROR',exc)
        write(directory/'CONTROLLER_ERROR.json',dict(error,epoch=time.time()))
    finally:
        try:
            if safe_release(directory,b): release=closeout(b,directory,provider,capture,live)
            else:
                release=dict(status='RELEASE_DEFERRED_EXACT_EVIDENCE_REQUIRED',
                    reason='Unknown live child or uncertain provider outcome; preserve original VM and journals',
                    binding=str(directory/'BINDING.json'),no_replacement_allocation=True)
        except Exception as exc: release=dict(status='RELEASE_UNKNOWN',error_type=type(exc).__name__)
        write(directory/('GUARD_CLOSEOUT_RESULT.json' if only_closeout else 'CONTROLLER_FINAL.json'),
            dict(error=error,release=release,epoch=time.time(),policy_mode='NO_USER_CAP'))
    if release['status']=='RELEASE_CONFIRMED' and (directory/'TRAINING_ACCEPTANCE.json').exists() and error is None:
        write(directory/'FINAL_ACCEPTANCE.json',dict(read(directory/'TRAINING_ACCEPTANCE.json'),release=release))
    return 0 if error is None and release['status'] in ('RELEASE_CONFIRMED','NO_ASSIGNMENT_REQUEST') else 2
