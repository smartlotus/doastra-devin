"""Explicit host revision: exact batch session termination, not account release."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,digest
from .provider_lifecycle import publish_exact
from .batch_mode import POLICY
from .batch_parallel_closeout import audit_persisted_log
from .session_termination_probe import exact

ROOT=Path(__file__).resolve().parents[2]
SCHEMA='b1.task-session-closeout.v1'
REVISION='TASK_SESSION_REVISION.json'
SOURCES=('task_session_closeout.py','session_termination_probe.py','session_termination_after.py','batch_parallel_closeout.py',
         'campaign.py','segment_collection.py','segment_operation.py')
SDK_HASHES={'kaggle_api_extended.py':'87fac121033a45f689803b62ae5bdfe879b094ae540a55902a46bb6cd5359b4d',
            'kernels_api_service.py':'3c4fa4f570648333d71d170c6b357d6a7baae3df86d38583d86fa6fa20c79b02'}


def scoped(path, parent):
    path=Path(path).absolute();parent=Path(parent).resolve()
    path.relative_to(parent);path.resolve().relative_to(parent)
    for entry in [path,*path.parents]:
        if entry.exists() and (entry.is_symlink() or getattr(entry.lstat(),'st_file_attributes',0)&1024):
            raise ValueError('Reparse evidence path refused')
        if entry==parent:break
    return path


def revision_value(campaign):
    campaign=Path(campaign)
    if read(campaign/'BATCH_POLICY.json')!=POLICY:raise ValueError('Original batch policy differs')
    return dict(schema='b1.task-session-runtime-revision.v1',
        authorization=['USER_B1_CLI_BATCH_AND_MANUAL_CANCEL_20261026','USER_PARALLEL_INDEPENDENT_VM_AUTHORIZATION_20261026'],
        base_policy_sha256=digest(POLICY),provider_seconds=2400,automatic_replay=False,
        base_runtime_revision_sha256=read(campaign/'controller.json')['runtime_revision_sha256'],
        host_sources={name:sha(Path(__file__).parent/name) for name in SOURCES},sdk_sources=SDK_HASHES,
        meaning='Exact submitted SAVE_AND_RUN_ALL session terminated; account and unrelated interactive sessions UNKNOWN',
        replaces='Account nonincreasing-quota heuristic only in explicitly activated task-session branch; old evidence remains failed')


def bind_revision(campaign):
    value=revision_value(campaign);publish_exact(Path(campaign)/REVISION,value);return value


def validate_revision(campaign):
    path=Path(campaign)/REVISION
    if read(path)!=revision_value(campaign):raise ValueError('Explicit source-bound host revision differs')
    return sha(path)


def probe_evidence(probe,submission,notebook,campaign):
    validate_revision(campaign)
    probe=scoped(probe,Path(notebook).parent.parent)
    input_directory=probe;supplement=None
    if read(probe/'INTENT.json').get('schema')=='b1.independent-after-intent.v1':
        supplement=probe;probe=scoped(read(supplement/'INTENT.json')['original_probe'],Path(notebook).parent.parent)
    names=('INTENT.json','REQUEST.json','HTTP.json','LOG_TRANSPORT.json','BEFORE.private.json','RESPONSE.private.json')
    names+=('ERROR.json',) if supplement else ('RESULT.json','AFTER.private.json')
    paths={name:scoped(probe/name,probe) for name in names}
    if not supplement and (probe/'ERROR.json').exists():raise ValueError('Failed probe cannot prove termination')
    request=read(paths['REQUEST.json']);log=read(paths['LOG_TRANSPORT.json'])
    intent=read(paths['INTENT.json']);http=read(paths['HTTP.json'])
    tool=sha(Path(__file__).with_name('session_termination_probe.py'))
    if (intent['ref']!=submission['ref'] or intent['version']!=submission['version']
        or intent['notebook_sha256']!=sha(notebook) or intent['wall_seconds']!=60
        or intent['automatic_retry'] is not False or intent.get('transport') not in ('sdk','native')
        or request['ref']!=submission['ref'] or request['version']!=submission['version']
        or request['tool_sha256']!=tool or request['sdk_source_sha256']!=SDK_HASHES
        or request['notebook_sha256']!=sha(notebook) or request['timeout']!=[15,30]
        or request['max_body_bytes']!=4*1024*1024
        or any(log.get(k)!=v for k,v in request.items() if k!='observed_utc')
        or http!={'http_status':log['http_status'],'content_type':log['content_type']}):
        raise ValueError('Bound probe originals differ')
    exact(read(paths['BEFORE.private.json']),submission,notebook)
    facts=audit_persisted_log(log,paths['RESPONSE.private.json'].read_bytes(),submission)
    if datetime.fromisoformat(log['observed_utc'])<datetime.fromisoformat(request['observed_utc']):
        raise ValueError('Log observation predates request')
    supplement_hashes={}
    if supplement:
        from .session_termination_after import originals
        pinned=originals(probe);extra=read(supplement/'INTENT.json');result=read(supplement/'RESULT.json')
        after=scoped(supplement/'AFTER.private.json',supplement)
        if ((supplement/'ERROR.json').exists() or extra['originals']!=pinned
            or extra['ref']!=submission['ref'] or extra['version']!=submission['version']
            or extra['notebook_sha256']!=sha(notebook) or extra['submission_sha256']!=intent['submission_sha256']
            or extra['wall_seconds']!=60 or extra['automatic_retry'] is not False
            or extra['transport'] not in ('sdk','native')
            or extra['tool_sha256']!=sha(Path(__file__).with_name('session_termination_after.py'))
            or result['tool_sha256']!=extra['tool_sha256'] or result['intent_sha256']!=sha(supplement/'INTENT.json')
            or result['snapshot_sha256']!=sha(after) or result['source_verified'] is not True
            or result['original_probe_failed'] is not True or result['original_probe_reclassified'] is not False
            or not 0<=result['elapsed_seconds']<60):raise ValueError('Independent after binding differs')
        start=datetime.fromisoformat(extra['observed_utc']);end=datetime.fromisoformat(result['observed_utc'])
        if (start.utcoffset() is None or end.utcoffset() is None or start<datetime.fromisoformat(log['observed_utc'])
            or not 0<=(end-start).total_seconds()<60):raise ValueError('Independent after time boundary differs')
        supplement_hashes={name:sha(scoped(supplement/name,supplement)) for name in ('INTENT.json','RESULT.json','AFTER.private.json')}
        observed=result['observed_utc']
    else:
        result=read(paths['RESULT.json']);after=paths['AFTER.private.json']
        if (result['tool_sha256']!=tool or result['sdk_source_sha256']!=SDK_HASHES
            or result['request_sha256']!=sha(paths['REQUEST.json'])
            or result['before_sha256']!=sha(paths['BEFORE.private.json'])
            or result['after_sha256']!=sha(after)
            or result['notebook_sha256']!=sha(notebook) or result['source_bracket_verified'] is not True
            or not 0<=result['elapsed_seconds']<60
            or any(result.get(k)!=v for k,v in facts.items())):raise ValueError('Persisted log facts differ')
        observed=facts['observed_utc']
    exact(read(after),submission,notebook)
    return dict(directory=str(probe.resolve()),files={name:sha(path) for name,path in paths.items()},
                input_directory=str(input_directory),after_snapshot=str(after),supplement=supplement_hashes,
                completion_mode='INDEPENDENT_AFTER_ORIGINAL_FAILURE_RETAINED' if supplement else 'SINGLE_BOUNDED_PROBE',
                observed_utc=observed,task_session_terminated=True)


def closeout(campaign,prepared,lifecycle,accepted,probe):
    from .segment_collection import prepared as check_prepared
    from research.b1_exposure_screen_20261025.readback import read_archive
    campaign,prepared,lifecycle,accepted=map(Path,(campaign,prepared,lifecycle,accepted))
    binding,submission=check_prepared(prepared,lifecycle)
    if binding['runtime_revision_sha256']!=read(campaign/'controller.json')['runtime_revision_sha256']:
        raise ValueError('Original scientific revision differs')
    evidence=probe_evidence(probe,submission,prepared/'notebook.ipynb',campaign)
    if read(Path(evidence['directory'])/'INTENT.json')['submission_sha256']!=sha(lifecycle/'SUBMISSION.json'):
        raise ValueError('Probe submission original differs')
    receipt_path=accepted/'B1_PREDECESSOR_ACCEPTANCE.json';receipt=read(receipt_path)
    host=read(lifecycle/'HOST_ACCEPTANCE.json');archive=scoped(host['archive'],prepared.parent)
    if (host['receipt_sha256']!=digest(receipt) or host['receipt_file_sha256']!=sha(receipt_path)
        or host['archive_sha256']!=receipt['archive_sha256'] or sha(archive)!=receipt['archive_sha256']
        or archive.stat().st_size!=receipt['archive_bytes']
        or host['capsule_sha256']!=receipt['capsule_sha256']
        or receipt['provider']!=dict(submission,notebook_sha256=sha(prepared/'notebook.ipynb'))
        or receipt['unit']!=binding['unit']):raise ValueError('Full accepted archive binding differs')
    _,docs=read_archive(archive,read(archive.with_name('ARCHIVE.json')))
    worker=docs['CHILD_EXIT.json'];supervisor=docs['SUPERVISOR_INTENT.json']
    from .prepare_unit import TIMING
    if (worker['returncode']!=0 or worker['timed_out'] or worker['forced_kill']
        or (supervisor['seconds'],supervisor['shutdown_grace'],supervisor['automatic_replay'])!=
           (TIMING['child_seconds'],TIMING['child_grace_seconds'],False)):
        raise ValueError('Worker did not exit normally')
    outer={}
    for phase,cap in (('setup',420),('input-verification',420),('archive-operation',120)):
        end=read(archive.parent/phase/'CHILD_EXIT.json')
        intent=read(archive.parent/phase/'SUPERVISOR_INTENT.json')
        if (end['returncode']!=0 or end['timed_out'] or end['forced_kill']
            or type(intent['seconds']) not in (int,float) or not 0<intent['seconds']<=cap-30
            or intent['shutdown_grace']!=30 or intent['automatic_replay'] is not False
            or not 0<=end['elapsed_seconds']<=intent['seconds']+30):
            raise ValueError('Outer phase did not exit normally')
        for name in ('CHILD_EXIT.json','SUPERVISOR_INTENT.json'):
            outer[phase+'/'+name]=sha(archive.parent/phase/name)
    when=evidence['observed_utc']
    return dict(schema=SCHEMA,kernel_id=submission['kernel_id'],version=submission['version'],kernel_ref=submission['ref'],
        public_api_status='COMPLETE',observed_utc=when,public_api_observed_utc=when,
        task_session_terminated=True,release_scope='EXACT_SUBMITTED_BATCH_SESSION',
        account_resource_release='UNKNOWN',interactive_sessions_enumerated=False,
        legacy_account_quota_gate_passed=False,kernel_deleted=False,resubmitted=False,
        runtime_revision_sha256=validate_revision(campaign),base_policy_sha256=digest(POLICY),
        notebook_sha256=sha(prepared/'notebook.ipynb'),probe=evidence,
        acceptance_sha256=sha(receipt_path),host_acceptance_sha256=sha(lifecycle/'HOST_ACCEPTANCE.json'),
        archive_sha256=receipt['archive_sha256'],archive_bytes=receipt['archive_bytes'],worker_exit_sha256=digest(worker),
        outer_phase_files=outer,archive_manifest_sha256=sha(archive.with_name('ARCHIVE.json')))


def validate_receipt(value,campaign,prepared,lifecycle,accepted):
    current=closeout(campaign,prepared,lifecycle,accepted,value['probe']['input_directory'])
    if value!=current:raise ValueError('Task session receipt changed')
    return value


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('bind','closeout'))
    p.add_argument('--campaign',required=True)
    for name in ('prepared','lifecycle','accepted','probe','output'):p.add_argument('--'+name)
    a=p.parse_args()
    if a.action=='bind':value=bind_revision(a.campaign)
    else:
        if not all((a.prepared,a.lifecycle,a.accepted,a.probe,a.output)):p.error('Exact collected unit paths required')
        value=closeout(a.campaign,a.prepared,a.lifecycle,a.accepted,a.probe)
        publish_exact(Path(a.output),value)
    print(json.dumps(value))


if __name__=='__main__':main()
