"""Finite CLI batches with explicit user-operated cancellation fallback.

Terminal source identity plus stable account quota replace browser observation
only under this dated user decision. They do not enumerate interactive sessions.
"""
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import time
import uuid
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest
from research.b1_exposure_screen_20261025.provider_readback import code_identity
from .reference_outputs import normalize_ref

POLICY=dict(schema='b1.cli-batch-policy.v1',authorization='USER_B1_CLI_BATCH_AND_MANUAL_CANCEL_20261026',
    provider_seconds=2400,remaining_optimizer_updates=40000,automatic_replay=False,
    immediate_cancel_available=False,user_manual_cancel=True,
    decision='Adopt pure CLI batch; current segment may finish or reach provider timeout. User cancels through exact task URL when requested.')
TERMINAL={'COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','CANCELLED'}


def bind(campaign):
    path=Path(campaign)/'BATCH_POLICY.json'
    if path.exists():
        if read(path)!=POLICY:raise ValueError('Existing batch policy differs')
    else:atomic(path,POLICY)
    return path


def manual_cancel(unit_dir,submission,reason):
    value=dict(status='USER_CANCEL_NEEDED_RELEASE_UNCONFIRMED',reason=reason,submission=submission,
        url='https://www.kaggle.com/code/'+normalize_ref(submission['ref']),
        steps=['Open exact notebook and verify its task title/version.','View Active Events -> matching event More options -> Stop Session.',
               'Wait for Cancelled and zero Active Events; report the result.'],
        automatically_cancelled=False,automatic_replay=False)
    path=Path(unit_dir)/'MANUAL_CANCEL_REQUIRED.json'
    if not path.exists():atomic(path,value)
    print(json.dumps(value),flush=True)
    return value


def supervise(campaign,unit_dir,submission,query,stopping,request_stop,*,clock=time.monotonic,sleep=time.sleep):
    # Runtime timeout excludes queueing; bounded host observation is a separate
    # 3600s window. Expiry raises an actionable alert, never claims cancellation.
    end=clock()+3600;failures=0;number=0
    while clock()<end:
        if stopping(campaign):
            request_stop(campaign/'controller.json')
            manual_cancel(unit_dir,submission,'USER_STOP_CURRENT_BATCH_MAY_CONTINUE')
            raise RuntimeError('MANUAL_CANCEL_REQUIRED: user requested pause')
        try:
            status=query(submission['ref'],timeout=30)
            failures=0
        except Exception as error:
            failures+=1;number+=1
            atomic(unit_dir/f'BATCH_QUERY_ERROR_{number}.json',dict(error_type=type(error).__name__,state='UNKNOWN'))
            if failures>=3:
                request_stop(campaign/'controller.json');manual_cancel(unit_dir,submission,'STATUS_UNAVAILABLE')
                raise RuntimeError('MANUAL_CANCEL_REQUIRED: provider state unknown') from error
            status='UNKNOWN'
        atomic(unit_dir/'BATCH_OBSERVATION.json',dict(status=status,submission=submission,
            observed_utc=datetime.now(timezone.utc).isoformat()),replace=True)
        if status in TERMINAL:return status
        for _ in range(6):
            if stopping(campaign) or clock()>=end:break
            sleep(min(10,end-clock()))
    request_stop(campaign/'controller.json');manual_cancel(unit_dir,submission,'OBSERVATION_WINDOW_EXCEEDED')
    raise TimeoutError('MANUAL_CANCEL_REQUIRED: terminal state not confirmed')


def _audit_samples(value,submission,notebook):
    expected=code_identity(read(notebook));times=[];used=[]
    status=None
    for sample in value:
        when=datetime.fromisoformat(sample['observed_utc'])
        if when.utcoffset() is None:raise ValueError('Aware observation time required')
        times.append(when)
        for side in ('before','after'):
            record=sample[side];meta=record['metadata']
            if ((meta['id'],meta['currentVersionNumber'])!=(submission['kernel_id'],submission['version'])
                    or normalize_ref(meta['ref'])!=submission['ref']
                    or code_identity(json.loads(record['blob']['source']))!=expected):
                raise ValueError('Exact source/version/ref required')
        current=sample['status']['status']
        if current not in TERMINAL or (status is not None and status!=current):
            raise ValueError('Consistent terminal observations required')
        status=current;q=sample['quota']
        if any(type(q[k]) not in (int,float) or not math.isfinite(q[k]) or q[k]<0
                for k in ('time_used','time_reserved','total_time_allowed')) or q['time_reserved']!=0:
            raise ValueError('No reserved GPU quota required for batch closeout')
        used.append(q['time_used'])
    return status,times,used


def audit_evidence(value,submission,notebook):
    status,times,used=_audit_samples(value,submission,notebook)
    if len(times)!=2 or (times[1]-times[0]).total_seconds()<30 or used[1]>used[0]+0.001:
        raise ValueError('Two spaced terminal samples with nonincreasing quota required')
    return status,times[-1].isoformat()


def closeout(unit_dir,submission,notebook,policy_path,bridge,*,sleep=time.sleep):
    if read(policy_path)!=POLICY:raise ValueError('User-approved batch policy required')
    unit_dir=Path(unit_dir);samples=[]
    for n in range(2):
        path=unit_dir/f'BATCH_TERMINAL_{n}.json'
        if path.exists():
            sample=read(path)
        else:
            if n:sleep(35)
            # Retry only the read bridge, never semantic/source validation.
            # Unique receipts preserve every failed invocation and its bound.
            for attempt in range(3):
                stem=unit_dir/f'BATCH_CLOSEOUT_READ_{n}_{uuid.uuid4().hex}'
                atomic(Path(str(stem)+'_INTENT.json'),dict(sample_index=n,
                    submission=submission,timeout_seconds=120,read_only=True,
                    observed_utc=datetime.now(timezone.utc).isoformat()))
                try:
                    raw=bridge('research.b1_remaining_kaggle_20261025.batch_bridge','observe',
                        '--ref',submission['ref'],timeout=120)
                except Exception as error:
                    # Exception strings may contain credentials or signed URLs.
                    atomic(Path(str(stem)+'_ERROR.json'),dict(error_type=type(error).__name__,
                        state='UNKNOWN',read_only=True,automatic_replay=False,
                        observed_utc=datetime.now(timezone.utc).isoformat()))
                    if attempt==2:raise
                    sleep(2*(attempt+1))
                    continue
                atomic(Path(str(stem)+'_RETURNED.json'),dict(read_only=True,
                    observed_utc=datetime.now(timezone.utc).isoformat()))
                sample=json.loads(raw)
                # Persist even rejected source/status evidence; a later call
                # must refuse it, not silently select a more convenient sample.
                atomic(path,sample)
                break
        samples.append(sample)
        _audit_samples(samples,submission,notebook)
        if n:audit_evidence(samples,submission,notebook)
    status,when=audit_evidence(samples,submission,notebook)
    evidence=unit_dir/'BATCH_CLOSEOUT_EVIDENCE.json'
    if evidence.exists():
        if read(evidence)!=samples:raise ValueError('Existing closeout evidence differs')
    else:atomic(evidence,samples)
    return dict(schema='doastra.kaggle.batch-closeout.v1',kernel_id=submission['kernel_id'],version=submission['version'],
        kernel_ref=submission['ref'],public_api_status=status,observed_utc=when,public_api_observed_utc=when,
        control_policy_sha256=digest(POLICY),evidence=str(evidence.resolve()),evidence_sha256=sha(evidence),
        notebook_sha256=sha(notebook),browser_observed=False,interactive_sessions_enumerated=False,
        closeout_basis='EXACT_TERMINAL_SOURCE_AND_NONINCREASING_ACCOUNT_QUOTA',kernel_deleted=False,resubmitted=False)


def validate_receipt(value,submission,policy_path,notebook):
    if (read(policy_path)!=POLICY or value['control_policy_sha256']!=digest(POLICY)
            or value['schema']!='doastra.kaggle.batch-closeout.v1'
            or (value['kernel_id'],value['version'],value['kernel_ref'])!=(submission['kernel_id'],submission['version'],submission['ref'])
            or value['notebook_sha256']!=sha(notebook) or sha(value['evidence'])!=value['evidence_sha256']
            or value['browser_observed'] is not False or value['interactive_sessions_enumerated'] is not False
            or value['kernel_deleted'] is not False or value['resubmitted'] is not False):
        raise ValueError('Bound batch closeout evidence required')
    status,when=audit_evidence(read(value['evidence']),submission,notebook)
    if value['public_api_status']!=status or value['observed_utc']!=when or value['public_api_observed_utc']!=when:
        raise ValueError('Batch closeout observation differs')
    return value
