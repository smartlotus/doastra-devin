"""Audit returned metadata before allowing an eval VM release.

Host must separately observe the exact launcher process exit; timeout is not exit.
"""
from pathlib import Path
from research.pusht_formal_eval_20261024.ledger import read, digest, file_sha
from research.pusht_formal_eval_20261024.design import matrix


def closed_exit(value, expected):
    if (value.get('child')!=expected or value.get('exit_code')!=0
            or value.get('stdout_closed') is not True):
        raise ValueError('Exact successful closed process required')


def audit(base,contract,decision,context,worker,launcher,*,manifest,evidence_root,deployment_identity,resume_plan=None):
    from .continuation import validate,FIRST
    identity=validate(evidence_root,contract,manifest)
    base=Path(base);final=read(base/'FINAL.json')
    expected=dict(manifest_sha256=identity,continuation_id=manifest['continuation_id'],historical_unknown=[FIRST],denominator=384)
    if read(base/'work/evaluation/CONTINUATION.json')!=expected:raise ValueError('Returned continuation differs')
    if (final.get('continuation_sha256')!=identity or final.get('deployment_identity')!=deployment_identity
            or context.get('notebook_uuid')!=deployment_identity['notebook_uuid']
            or worker.get('boot_id')!=deployment_identity['boot_id']
            or launcher.get('boot_id')!=deployment_identity['boot_id']):
        raise ValueError('Exact continuation assignment/boot required')
    if final.get('context')!=context:raise ValueError('Original eval cloud context differs')
    closed_exit(read(base/'WORKER_EXIT.json'),worker)
    closed_exit(read(base/'JOB_EXIT.json'),launcher)
    if final.get('worker')!=worker or final.get('launcher')!=launcher:
        raise ValueError('Final process identities differ')
    if read(base/'work/evaluation/CONTRACT.json')!=contract:
        raise ValueError('Returned original contract differs')
    units={u['id']:u for u in matrix()};known={digest(k):v for k,v in units.items()}
    counts=dict(SUCCESS=0,FAILURE=0,INVALID_INITIAL=0,UNKNOWN_OPEN_NO_REPLAY=1,NOT_RUN=0)
    paths=base/'work/evaluation/episodes'
    if paths.exists() and any(p.name not in known or not p.is_dir() for p in paths.iterdir()):
        raise ValueError('Foreign episode evidence')
    for key,unit in known.items():
        d=paths/key
        if unit['id']==FIRST:
            if d.exists():raise ValueError('Historical episode evidence cannot be fabricated')
            continue
        if not d.exists():counts['NOT_RUN']+=1;continue
        if not (d/'OPEN.json').exists() or not (d/'COMMIT.json').exists():
            raise ValueError('Unknown episode must be reconciled before release')
        if read(d/'OPEN.json')!=dict(unit=unit['id'],contract_sha256=digest(contract),status='OPEN'):
            raise ValueError('Original episode OPEN differs')
        commit=read(d/'COMMIT.json');row=read(d/'RESULT.json');status=commit['outcome']
        if (status not in ('SUCCESS','FAILURE','INVALID_INITIAL')
                or commit.get('unit')!=unit['id'] or commit.get('contract_sha256')!=digest(contract)
                or any(row.get(k)!=v for k,v in unit.items())
                or row.get('outcome')!=status or row.get('success')!=(status=='SUCCESS')
                or commit.get('row')!=dict(row,status=status)):
            raise ValueError('Original committed result differs')
        for name in ('RESULT.json','OPEN_PROVIDER.json','PROVIDER.json'):
            if commit['files'].get(name)!=file_sha(d/name):raise ValueError('Committed metadata changed')
        for name,kind in (('OPEN_PROVIDER.json','OPEN'),('PROVIDER.json','RESULT')):
            receipt=read(d/name);intent=read(d/(kind+'_UPLOAD_INTENT.json'))
            if (receipt.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or not receipt.get('file_id')
                    or any(receipt.get(k)!=intent.get(k) for k in ('generation','sha256','bytes'))
                    or intent.get('unit')!=unit or intent.get('contract_sha256')!=digest(contract)):
                raise ValueError('Original provider persistence differs')
            if receipt.get('generation')!='eval384_'+digest([digest(contract),unit['id'],kind]):
                raise ValueError('Original episode generation differs')
            if kind=='OPEN' and (receipt['sha256']!=file_sha(d/'OPEN.json')
                    or receipt['bytes']!=(d/'OPEN.json').stat().st_size):
                raise ValueError('Provider OPEN bytes differ')
        counts[status]+=1
    if final.get('counts')!=counts:raise ValueError('Claimed counts differ from original commits')
    completed=383-counts['NOT_RUN']
    expected='SUFFIX383_COMPLETE_WITH_HISTORICAL_UNKNOWN' if completed==383 else 'PAUSED_AT_EPISODE_BOUNDARY'
    if final.get('status')!=expected:raise ValueError('Closed final status differs')
    inherited=0
    if resume_plan is not None:
        from research.act_eval_resume_20261024.restore import validate_plan
        validate_plan(evidence_root,resume_plan)
        if (resume_plan['contract']!=contract or resume_plan['decision']!=decision
                or resume_plan['successor_manifest']!=manifest):raise ValueError('Inherited scope differs')
        expected_restore=dict(plan_sha256=digest(resume_plan),counts=resume_plan['expected_counts'],
            next_unit=resume_plan['next_unit'],scientific_calls=0,launch_admitted=False)
        if read(base/'work/evaluation/RESTORE_VERIFIED.json')!=expected_restore:
            raise ValueError('Original verified restore receipt required')
        old=Path(evidence_root)/resume_plan['predecessor_run']/'RETURNED/work/evaluation/episodes'
        for unit in resume_plan['completed_units']:
            key=digest(unit['id'])
            if file_sha(paths/key/'COMMIT.json')!=file_sha(old/key/'COMMIT.json'):
                raise ValueError('Inherited commit differs')
        inherited=len(resume_plan['completed_units'])
        if completed<inherited:raise ValueError('Inherited results missing')
    if completed>inherited or (base/'work/qualification').exists() or (base/'work/QUALIFICATION_UPLOAD_INTENT.json').exists():
        q=read(base/'work/QUALIFICATION_PROVIDER.json');result=read(base/'work/qualification/RESULT.json')
        intent=read(base/'work/QUALIFICATION_UPLOAD_INTENT.json')
        if (q.get('deployment_identity')!=deployment_identity
                or q.get('contract_sha256')!=digest(contract)
                or q.get('decision_sha256')!=digest(decision)
                or q['files'].get('RESULT.json')!=file_sha(base/'work/qualification/RESULT.json')
                or result.get('status')!='FOUR_MODEL_NATIVE_PREFIX_PASS'
                or result.get('contract_sha256')!=digest(contract)
                or result.get('decision_sha256')!=q.get('decision_sha256')
                or q['provider'].get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
                or not q['provider'].get('file_id')
                or q['provider'].get('generation')!='eval384-qualification-'+digest([contract,decision,manifest['continuation_id'],deployment_identity])
                or any(q['provider'].get(k)!=intent.get(k) for k in ('generation','sha256','bytes'))):
            raise ValueError('Original qualification persistence absent')
    return dict(status='CLOSED_SUFFIX_METADATA_RELEASE_ELIGIBLE',counts=counts,
                denominator=384,completed=completed,student_successes=counts['SUCCESS'],
                historical_unknown=1,scientific_inference_ready=False,
                actual_release_confirmed=False)
