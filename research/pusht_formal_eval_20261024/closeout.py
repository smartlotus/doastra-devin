"""Audit returned metadata before allowing an eval VM release.

Host must separately observe the exact launcher process exit; timeout is not exit.
"""
from pathlib import Path
from .ledger import read, digest, file_sha
from .design import matrix


def closed_exit(value, expected):
    if (value.get('child')!=expected or value.get('exit_code')!=0
            or value.get('stdout_closed') is not True):
        raise ValueError('Exact successful closed process required')


def audit(base,contract,decision,context,worker,launcher):
    base=Path(base);final=read(base/'FINAL.json')
    if final.get('context')!=context:raise ValueError('Original eval cloud context differs')
    closed_exit(read(base/'WORKER_EXIT.json'),worker)
    closed_exit(read(base/'JOB_EXIT.json'),launcher)
    if final.get('worker')!=worker or final.get('launcher')!=launcher:
        raise ValueError('Final process identities differ')
    if read(base/'work/evaluation/CONTRACT.json')!=contract:
        raise ValueError('Returned original contract differs')
    units={u['id']:u for u in matrix()};known={digest(k):v for k,v in units.items()}
    counts=dict(SUCCESS=0,FAILURE=0,INVALID_INITIAL=0,NOT_RUN=0)
    paths=base/'work/evaluation/episodes'
    if paths.exists() and any(p.name not in known or not p.is_dir() for p in paths.iterdir()):
        raise ValueError('Foreign episode evidence')
    for key,unit in known.items():
        d=paths/key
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
    completed=384-counts['NOT_RUN']
    expected='COMPLETE_FIXED384' if completed==384 else 'PAUSED_AT_EPISODE_BOUNDARY'
    if final.get('status')!=expected:raise ValueError('Closed final status differs')
    if completed or (base/'work/qualification').exists() or (base/'work/QUALIFICATION_UPLOAD_INTENT.json').exists():
        q=read(base/'work/QUALIFICATION_PROVIDER.json');result=read(base/'work/qualification/RESULT.json')
        intent=read(base/'work/QUALIFICATION_UPLOAD_INTENT.json')
        if (q.get('contract_sha256')!=digest(contract)
                or q.get('decision_sha256')!=digest(decision)
                or q['files'].get('RESULT.json')!=file_sha(base/'work/qualification/RESULT.json')
                or result.get('status')!='FOUR_MODEL_NATIVE_PREFIX_PASS'
                or result.get('contract_sha256')!=digest(contract)
                or result.get('decision_sha256')!=q.get('decision_sha256')
                or q['provider'].get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
                or not q['provider'].get('file_id')
                or q['provider'].get('generation')!='eval384-qualification-'+digest([contract,decision])
                or any(q['provider'].get(k)!=intent.get(k) for k in ('generation','sha256','bytes'))):
            raise ValueError('Original qualification persistence absent')
    return dict(status='CLOSED_EVAL_METADATA_RELEASE_ELIGIBLE',counts=counts,
                denominator=384,completed=completed,student_successes=counts['SUCCESS'],
                scientific_inference_ready=completed==384 and not counts['INVALID_INITIAL'],
                actual_release_confirmed=False)
