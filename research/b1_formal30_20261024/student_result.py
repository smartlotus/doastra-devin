"""Collect closed first-student evidence; publish via the original B1 Store."""
from pathlib import Path
from .native_audit import require_model_identity
from .runtime import restore_exchange
from .offline_prefix import CONTRACT_SHA
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,atomic
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files
from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit


def closed_child(folder):
    folder=Path(folder);intent=read(folder/'INTENT.json');owner=read(folder/'OWNER.json');end=read(folder/'EXIT.json')
    if end.get('child')!=owner or end.get('stdout_closed') is not True or type(end.get('exit_code')) is not int:
        raise ValueError('Exact closed child evidence required')
    if (folder/'UNRESOLVED_CHILD.json').exists():raise ValueError('Unresolved child must be reconciled before collection')
    return intent,end


def native_child(base):
    base=Path(base).resolve();intent,end=closed_child(base/'cold_children/STUDENT_NATIVE')
    expected=[str(base/'venv/bin/python'),'-B','-m','research.b1_formal30_20261024.native_worker','--base',str(base)]
    if intent['argv']!=expected:raise ValueError('Exact native child invocation required')
    return end


def collect(base):
    base=Path(base).resolve();scope=read(base/'NATIVE_CONTRACT.json');binding=read(base/'STUDENT_BINDING.json')
    if binding['contract_sha256']!=sha(base/'NATIVE_CONTRACT.json'):raise ValueError('Original student binding differs')
    model=binding['model']
    if model['model_sha256']!=scope['model_sha256'] or model['shared_stats_sha256']!=scope['stats_sha256']:
        raise ValueError('Student model binding differs')
    end=native_child(base)
    native=base/'native';worker=read(native/'WORKER_RESULT.json')
    if worker.get('root')!=941001 or worker.get('optimizer_updates')!=0:raise ValueError('Native root/update scope differs')
    opened=(native/'OPENED.json').exists()
    if worker.get('opened') is not opened:raise ValueError('Native opening record differs')
    if opened:
        record=read(native/'OPENED.json')
        if record.get('root')!=941001 or record.get('contract_sha256')!=binding['contract_sha256']:
            raise ValueError('Native opening identity differs')
    status=worker.get('status');row=None
    if status=='STUDENT_TRACE_COMMITTED':
        if end['exit_code']!=0 or worker.get('error') is not None or not opened or worker.get('calls',{}).get('unknown') is not False:raise ValueError('Clean native completion required')
        row=read(native/'episode.json');require_model_identity(row,scope)
        committed=read(native/'COMMITTED.json');audit=read(native/'AUDIT.json')
        if (committed.get('episode_sha256')!=sha(native/'episode.json')
                or committed.get('trace_sha256')!=sha(native/'trace.npz')
                or row.get('trace_sha256')!=committed['trace_sha256']
                or row.get('contract_sha256')!=binding['contract_sha256']):raise ValueError('Native committed bytes differ')
        if (audit.get('status')!='INDEPENDENT_STUDENT_ARRAY_AND_CALL_AUDIT_PASS'
                or audit.get('root')!=941001 or audit.get('optimizer_updates')!=0
                or audit.get('full_success')!=row['full_success'] or worker.get('success')!=row['full_success']
                or audit.get('accepted_controls')!=row['accepted_controls']
                or audit.get('termination')!=row['termination']):raise ValueError('Native audit disagrees')
        outcome='SUCCESS' if row['full_success'] else 'POLICY_FAILURE'
    elif status in ('TECHNICAL_UNKNOWN_NO_REPLAY','QUALIFICATION_FAILED_ROOT_NOT_RUN'):
        if end['exit_code']!=2 or not worker.get('error') or opened!=(status=='TECHNICAL_UNKNOWN_NO_REPLAY'):
            raise ValueError('Technical failure closure differs')
        # A late failure may retain COMMITTED bytes; it remains UNKNOWN and is
        # never silently promoted or retried from that partial evidence.
        outcome='UNKNOWN_NO_REPLAY' if opened else 'NOT_RUN_QUALIFICATION_FAILED'
    else:raise ValueError('Unrecognized native terminal state')
    offline=read(base/'offline_prefix/RESULT.json') if (base/'offline_prefix/RESULT.json').exists() else None
    if offline is not None:
        if (offline.get('status')!='OFFLINE_TEACHER_PREFIX16_COMPLETE_NOT_CLOSED_LOOP_EVIDENCE'
                or offline.get('model_sha256')!=scope['model_sha256'] or offline.get('stats_sha256')!=scope['stats_sha256']
                or offline.get('root')!=944001 or offline.get('frames')!=list(range(16))
                or offline.get('contract_sha256')!=CONTRACT_SHA or offline.get('generated_H16_chunks')!=16
                or offline.get('model_queries')!=16 or offline.get('native_calls')!=0 or offline.get('optimizer_updates')!=0):
            raise ValueError('Offline16 provenance or counts differ')
        opened_offline=read(base/'offline_prefix/OPENED.json')
        if any(opened_offline.get(k)!=offline[k] for k in ('root','frames','model_sha256','stats_sha256','contract_sha256')):
            raise ValueError('Offline opening differs')
        if set(offline['row_sha256'])!={str(i) for i in range(16)}:raise ValueError('Exact offline row coverage required')
        for i in range(16):
            if offline['row_sha256'].get(str(i))!=sha(base/'offline_prefix'/('FRAME_'+str(i).zfill(2)+'_RESULT.json')):
                raise ValueError('Offline diagnostic row changed')
    elif status=='STUDENT_TRACE_COMMITTED':raise ValueError('Committed native case must follow completed offline16')
    return dict(status='CLOSED_STUDENT_EVIDENCE_NOT_YET_PROVIDER_VERIFIED',root=941001,outcome=outcome,
        opened=opened,model_sha256=scope['model_sha256'],stats_sha256=scope['stats_sha256'],
        checkpoint_sha256=scope['checkpoint_sha256'],contract_sha256=binding['contract_sha256'],
        offline_complete=offline is not None,episode=row,worker=worker,release_eligible=False)


def collect_preserving_unknown(base):
    """Missing/corrupt terminal files cannot erase a verified closed attempt."""
    base=Path(base).resolve();end=native_child(base)
    scope=read(base/'NATIVE_CONTRACT.json');binding=read(base/'STUDENT_BINDING.json')
    if binding['contract_sha256']!=sha(base/'NATIVE_CONTRACT.json'):raise ValueError('Original student binding differs')
    if scope.get('root')!=941001:raise ValueError('Wrong development root')
    try:return collect(base)
    except (ValueError,KeyError,FileNotFoundError,TypeError) as error:
        # Retain raw files for later audit; do not synthesize COMMITTED or infer
        # NOT_RUN merely because a final writer crashed before its last JSON.
        return dict(status='CLOSED_STUDENT_EVIDENCE_INVALID_NOT_YET_PROVIDER_VERIFIED',root=941001,
            outcome='UNKNOWN_NO_REPLAY',opened=(base/'native/OPENED.json').exists(),
            model_sha256=scope['model_sha256'],stats_sha256=scope['stats_sha256'],
            checkpoint_sha256=scope['checkpoint_sha256'],contract_sha256=binding['contract_sha256'],
            evidence_error_type=type(error).__name__,exit_code=end['exit_code'],
            offline_complete=False,episode=None,worker=None,release_eligible=False)


def publish(base,boundary):
    base=Path(base).resolve();result=collect_preserving_unknown(base)
    folder=base/'student_delivery';folder.mkdir(exist_ok=False)
    atomic(folder/'RESULT.json',result)
    files={name:base/name for name in ('NATIVE_CONTRACT.json','STUDENT_BINDING.json','TRAINING_RESULT.json','first_inference.EXPORT.json',
        'STUDENT_DISPATCH.json','STUDENT_DISPATCH_PROVIDER.json','OFFLINE_INPUT_BYTE_RESTORE.json')}
    files['student_delivery/RESULT.json']=folder/'RESULT.json'
    # Only explicit result trees; never input arrays, credentials or checkpoints.
    for tree in ('native','offline_prefix','cold_children/STUDENT_NATIVE','cold_children/FIRST_EXPORT'):
        for path in (base/tree).rglob('*'):
            if path.is_file():
                if path.is_symlink():raise ValueError('No linked result files')
                files[path.relative_to(base).as_posix()]=path
    if sum(p.stat().st_size for p in files.values())>160*1024**2:raise ValueError('Registered student result capacity exceeded')
    hashes={k:sha(p) for k,p in files.items()}
    archive=archive_files(folder/'STUDENT_RESULT.tar',files)
    atomic(folder/'INTENT.json',dict(sha256=sha(archive),bytes=archive.stat().st_size,files=hashes))
    restore_exchange(boundary.controlled)
    with complete_unit(boundary,closeout=True):
        proof=boundary.controlled.objects.put(archive,'b1student_'+result['model_sha256']+'_941001_result',
                                             161*1024**2,closeout=True)
    if any(sha(files[k])!=value for k,value in hashes.items()):raise ValueError('Student evidence changed during publication')
    if proof.get('sha256')!=sha(archive) or proof.get('bytes')!=archive.stat().st_size or not proof.get('file_id'):
        raise ValueError('Student provider archive differs')
    atomic(folder/'PROVIDER.json',proof)
    receipt=dict(result,status='STUDENT_EVIDENCE_PROVIDER_VERIFIED',provider=proof,
                 release_eligible=False,release_requires='Outer exact child-tree closure and same-VM release')
    atomic(base/'STUDENT_DELIVERY.json',receipt)
    return receipt
