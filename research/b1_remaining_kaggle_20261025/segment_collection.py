"""Connect segment003 source/terminal evidence to full-byte host acceptance.

No submission, retry, controller advancement or model execution occurs here.
Provider snapshots must come directly from the exact submitted notebook; the
live observation entry point obtains them before and after the status query.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import uuid

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest
from research.b1_exposure_screen_20261025.provider_readback import code_identity
from research.b1_exposure_screen_20261025.readback import read_archive
from .prepare_unit import ROOT, TIMING
from .prepare_segment import BASE_SHA
from .provider_lifecycle import normalize_ref, terminal, collect, read_state, publish_exact
from .segment_controller import load
from .segment_schedule import build
from .segment_acceptance import audit
from .predecessor_input import bind


def prepared(directory, lifecycle):
    directory,lifecycle=Path(directory),Path(lifecycle)
    binding=read(directory/'BINDING.json');intent=read(lifecycle/'INTENT.json')
    if (binding['status']!='SEGMENT003_PREPARED_NOT_ADMITTED'
            or binding['timing']!=TIMING
            or sha(directory/'notebook.ipynb')!=binding['notebook_sha256']
            or binding['bootstrap_sha256']!=BASE_SHA
            or binding['runtime_revision_sha256']!=digest(dict(bootstrap_sha256=binding['bootstrap_sha256'],
                renderer_sha256=binding['renderer_sha256'],overlay=binding['overlay'],timing=binding['timing']))
            or any(intent[k]!=binding[k] for k in ('unit','notebook_sha256','runtime_revision_sha256'))
            or intent['budget_seconds']!=TIMING['provider_seconds']):
        raise ValueError('Exact current segment003 preparation and submitted intent required')
    submission=read(lifecycle/'SUBMISSION.json')
    submission['ref']=normalize_ref(submission['ref'])
    return binding,submission


def record_observation(directory,lifecycle,before,status,after):
    binding,submission=prepared(directory,lifecycle)
    expected=code_identity(read(Path(directory)/'notebook.ipynb'))
    for snapshot in (before,after):
        meta=snapshot['metadata']
        if ((meta['id'],meta['currentVersionNumber'])!=(submission['kernel_id'],submission['version'])
                or code_identity(json.loads(snapshot['blob']['source']))!=expected):
            raise ValueError('Provider version/source changed during observation')
    if status.get('status') not in ('COMPLETE','ERROR','CANCELLED','CANCEL_ACKNOWLEDGED'):
        raise ValueError('Provider not terminal; preserve same live job, no replay')
    source=dict(submission,notebook_sha256=binding['notebook_sha256'],source_verified=True,
                code_identity_sha256=digest(expected))
    publish_exact(Path(lifecycle)/'SOURCE.json',source)
    return terminal(lifecycle,kernel_id=submission['kernel_id'],version=submission['version'],
                    status='CANCELLED' if status['status']=='CANCEL_ACKNOWLEDGED' else status['status'])


def observe_live(directory,lifecycle):
    _,submission=prepared(directory,lifecycle)
    # Keep SDK and CPU audit environments separate; do not alter global Python.
    sdk_python=ROOT/'.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe'
    process=subprocess.run([str(sdk_python),'-B','-m',
        'research.b1_remaining_kaggle_20261025.provider_snapshot','--ref',submission['ref']],
        cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=120)
    if process.returncode:raise RuntimeError('Read-only SDK snapshot failed; no provider mutation/replay')
    value=json.loads(process.stdout)
    return record_observation(directory,lifecycle,value['before'],value['status'],value['after'])


def observe_released_batch(directory,lifecycle,release_path,policy_path):
    """Reuse fully verified batch terminal originals without another provider read."""
    from .batch_mode import validate_receipt
    directory,release_path=Path(directory),Path(release_path)
    _,submission=prepared(directory,lifecycle)
    receipt=validate_receipt(read(release_path),submission,policy_path,directory/'notebook.ipynb')
    evidence=Path(receipt['evidence'])
    if evidence.resolve()!=(release_path.parent/'BATCH_CLOSEOUT_EVIDENCE.json').resolve():
        raise ValueError('Release must bind its original batch closeout evidence')
    raw=evidence.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=receipt['evidence_sha256']:
        raise ValueError('Validated batch evidence changed before observation')
    samples=json.loads(raw)
    if samples!=[read(release_path.parent/f'BATCH_TERMINAL_{n}.json') for n in range(2)]:
        raise ValueError('Batch terminal originals differ from released evidence')
    last=samples[-1]
    return record_observation(directory,lifecycle,last['before'],last['status'],last['after'])


def observe_task_session(directory,lifecycle,probe,campaign):
    """Terminal observation from a source-bound task-session probe, before collection."""
    from .task_session_closeout import probe_evidence
    _,submission=prepared(directory,lifecycle)
    evidence=probe_evidence(probe,submission,Path(directory)/'notebook.ipynb',campaign)
    last=read(evidence['after_snapshot'])
    return record_observation(directory,lifecycle,last['before'],last['status'],last['after'])


def reference_capsule():
    """Load only the already accepted original GPU reference, never arbitrary pickle."""
    from .cross_kernel import ARCHIVE_SHA
    from research.pusht_formal_act_20261024.portable_unit.state import fingerprint
    from .gpu_qualification import FIELDS
    import torch
    archive=ROOT/'reports/b1_remaining_kaggle_20261025/qualification_output001/b1_remaining_qual001/continuous.tar'
    if sha(archive)!=ARCHIVE_SHA:raise ValueError('Original qualified reference archive differs')
    with tarfile.open(archive) as stream:
        value=torch.load(io.BytesIO(stream.extractfile('result/step2.pt').read()),map_location='cpu',weights_only=False)
    accepted=read(ROOT/'reports/b1_remaining_kaggle_20261025/QUALIFICATION_ACCEPTANCE_001.json')
    if {k:fingerprint(value[k]) for k in FIELDS}!=accepted['raw_capsule_fingerprints']:
        raise ValueError('Raw original qualified reference differs')
    return value


def collect_local(directory,lifecycle,download,destination,controller,*,predecessor_directory=None,reference=None):
    binding,submission=prepared(directory,lifecycle)
    lifecycle,download,destination=Path(lifecycle),Path(download),Path(destination)
    if read_state(lifecycle)['status'] not in ('TERMINAL_COMPLETE','COLLECTED_READY_FOR_ACCEPTANCE'):
        raise ValueError('Exact COMPLETE lifecycle required')
    contract=read(ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
    prefix=read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
    state=load(controller);unit=binding['unit']
    schedule=build(contract,prefix)
    if (state['runtime_revision_sha256']!=binding['runtime_revision_sha256']
            or state['schedule_sha256']!=digest(schedule)
            or state['next_index']>=len(schedule['units']) or schedule['units'][state['next_index']]!=unit):
        raise ValueError('Exact next controller unit required')
    archive=download/'RESULTS.tar';archive_receipt=read(download/'ARCHIVE.json')
    _,docs=read_archive(archive,archive_receipt)
    # These logs sit beside RESULTS.tar, not inside the training-child archive.
    for phase,cap in [('setup',420),('input-verification',420),('archive-operation',120)]:
        intent=read(download/phase/'SUPERVISOR_INTENT.json');end=read(download/phase/'CHILD_EXIT.json')
        seconds,grace=intent['seconds'],intent['shutdown_grace']
        if (type(seconds) not in (float,int) or not 0<seconds<=cap-30 or grace!=30
                or intent['automatic_replay'] is not False
                or end['returncode']!=0 or end['timed_out'] or end['forced_kill']
                or not 0<=end['elapsed_seconds']<=seconds+grace):
            raise ValueError('Bounded outer phase failed: '+phase)
    predecessor=previous=None
    if unit['fresh_initialization']:
        if predecessor_directory is not None or binding['predecessor'] is not None:
            raise ValueError('Fresh initialization cannot inherit a capsule')
    else:
        if predecessor_directory is None:raise ValueError('Actual accepted predecessor directory required')
        previous=Path(predecessor_directory)/'state.pt'
        receipt_path=Path(predecessor_directory)/'B1_PREDECESSOR_ACCEPTANCE.json'
        host=bind(receipt_path,previous,unit,binding['runtime_revision_sha256'])
        pin=binding['predecessor'];accepted=read(receipt_path)
        if (host['source_acceptance_sha256']!=pin['receipt_sha256']
                or host['capsule_sha256']!=pin['capsule_sha256']
                or digest(accepted)!=state['committed_units'][-1]['receipt_sha256']):
            raise ValueError('Predecessor differs from prepared pin/controller')
        predecessor=docs['result/PREDECESSOR.json']
        if set(predecessor)!=set(host) or any(predecessor[k]!=host[k] for k in host if k!='capsule'):
            raise ValueError('Cloud predecessor evidence differs from verified host bytes')
        # The cloud mount path is evidence, not a host path to dereference.
    source=read(lifecycle/'SOURCE.json');end=read(lifecycle/'TERMINAL.json')
    expected=dict(submission,notebook_sha256=binding['notebook_sha256'])
    receipt=audit(archive,archive_receipt,contract=contract,prefix=prefix,unit=unit,
        revision=binding['runtime_revision_sha256'],source=source,expected_provider=expected,
        terminal=dict(kernel_id=end['kernel_id'],version=end['version'],provider=dict(status=end['status'])),
        seconds=TIMING['child_seconds'],grace=TIMING['child_grace_seconds'],reserve=TIMING['save_reserve_seconds'],
        reference=reference_capsule() if reference is None else reference,predecessor=predecessor,previous=previous)
    destination.mkdir(parents=True,exist_ok=True)
    allowed={'EXPORT_INTENT.json','state.pt','B1_PREDECESSOR_ACCEPTANCE.json'}
    if any(p.name not in allowed and not re.fullmatch(r'\.state\.[0-9a-f]{32}\.tmp',p.name) for p in destination.iterdir()):
        raise ValueError('Unexpected files in existing export; reconcile manually')
    publish_exact(destination/'EXPORT_INTENT.json',dict(archive_sha256=receipt['archive_sha256'],
        capsule_sha256=receipt['capsule_sha256'],unit=unit))
    if not (destination/'state.pt').exists():
        temporary=destination/('.state.'+uuid.uuid4().hex+'.tmp')
        try:
            with tarfile.open(archive) as stream, temporary.open('xb') as output:
                shutil.copyfileobj(stream.extractfile('result/state.pt'),output)
                output.flush();os.fsync(output.fileno())
            if sha(temporary)!=receipt['capsule_sha256']:raise ValueError('Temporary capsule differs')
            os.link(temporary,destination/'state.pt')
        finally:temporary.unlink(missing_ok=True)
    if sha(destination/'state.pt')!=receipt['capsule_sha256']:raise ValueError('Exported capsule differs')
    publish_exact(destination/'B1_PREDECESSOR_ACCEPTANCE.json',receipt)
    collect(lifecycle,archive_sha256=receipt['archive_sha256'],archive_bytes=receipt['archive_bytes'],source_verified=True)
    publish_exact(lifecycle/'HOST_ACCEPTANCE.json',dict(receipt_sha256=digest(receipt),
        receipt_file_sha256=sha(destination/'B1_PREDECESSOR_ACCEPTANCE.json'),
        archive=str(archive.resolve()), archive_sha256=receipt['archive_sha256'],
        archive_bytes=receipt['archive_bytes'], capsule_sha256=receipt['capsule_sha256']))
    return receipt


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['observe','collect','commit','resume-collected'])
    parser.add_argument('--prepared',required=True);parser.add_argument('--lifecycle',required=True)
    parser.add_argument('--download');parser.add_argument('--destination');parser.add_argument('--controller')
    parser.add_argument('--predecessor-directory');parser.add_argument('--release')
    parser.add_argument('--expected-controller-sha');parser.add_argument('--host-error')
    parser.add_argument('--old-owner-pid',type=int,action='append');args=parser.parse_args()
    if args.action=='observe':result=observe_live(args.prepared,args.lifecycle)
    elif args.action=='collect':
        if not all((args.download,args.destination,args.controller)):parser.error('collect requires download, destination and controller')
        result=collect_local(args.prepared,args.lifecycle,args.download,args.destination,args.controller,
                             predecessor_directory=args.predecessor_directory)
    else:
        if not all((args.destination,args.controller,args.release)):
            parser.error('commit requires destination, controller and independently observed release receipt')
        from .segment_operation import commit_collected
        contract=read(ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
        prefix=read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
        if args.action=='resume-collected':
            if not all((args.expected_controller_sha,args.host_error,args.old_owner_pid)):
                parser.error('Recovery requires exact stopped hash, host error and exited owner PIDs')
            from .segment_operation import resume_collected
            result=resume_collected(args.controller,args.prepared,args.lifecycle,args.destination,args.release,
                contract=contract,prefix=prefix,expected_controller_sha256=args.expected_controller_sha,
                host_error=args.host_error,old_owner_pids=args.old_owner_pid)
        else:
            result=commit_collected(args.controller,args.prepared,args.lifecycle,args.destination,args.release,
                                    contract=contract,prefix=prefix)
    print(json.dumps({'status':result['status'],'controller_commit_requested':args.action in ('commit','resume-collected')}))


if __name__=='__main__':main()
