"""Restore committed evidence before model loading; never replay an episode."""
from pathlib import Path
import copy
import hashlib
import io
import tarfile
from research.pusht_formal_eval_20261024.ledger import read,digest,file_sha,durable_new
from research.pusht_formal_eval_20261024.persistence import FILES
from research.act_eval_suffix_20261024.continuation import validate,SuffixLedger,FIRST
from research.act_eval_suffix_20261024.closeout import audit


def reference(root,path):
    path=Path(path).resolve();return dict(path=path.relative_to(root).as_posix(),bytes=path.stat().st_size,sha256=file_sha(path))


def asset(root,row):
    path=(root/row['path']).resolve();path.relative_to(root)
    if path.stat().st_size!=row['bytes'] or file_sha(path)!=row['sha256']:
        raise ValueError('Frozen predecessor evidence differs')
    return path


def prepare(root,run,contract,decision,manifest,continuation_id):
    root=Path(root).resolve();run=Path(run).resolve();run.relative_to(root)
    returned=run/'RETURNED';final=read(returned/'FINAL.json');closed=read(run/'FINAL_ACCEPTANCE.json')
    result=audit(returned,contract,decision,final['context'],final['worker'],final['launcher'],
        manifest=manifest,evidence_root=root,deployment_identity=final['deployment_identity'])
    release=closed.get('release',{})
    if (release.get('status')!='RELEASE_CONFIRMED' or closed.get('actual_release_confirmed') is not True
            or any(release.get(k)!=final['context'][k] for k in ('endpoint','notebook_uuid'))
            or closed.get('counts')!=result['counts'] or final['status']!='PAUSED_AT_EPISODE_BOUNDARY'):
        raise ValueError('Exact released predecessor required')
    count=result['completed'];units=manifest['suffix'][:count]
    expected={digest(u['id']) for u in units}
    if {p.name for p in (returned/'work/evaluation/episodes').iterdir()}!=expected:
        raise ValueError('Only a complete contiguous prefix can migrate')
    successor=copy.deepcopy(manifest);successor['continuation_id']=continuation_id
    if continuation_id==manifest['continuation_id']:raise ValueError('New continuation identity required')
    validate(root,contract,successor)
    metadata=[reference(root,p) for p in sorted(returned.rglob('*')) if p.is_file()]
    metadata.append(reference(root,run/'FINAL_ACCEPTANCE.json'))
    return dict(status='FROZEN_COMMITTED_PREFIX_RESTORE_NOT_LAUNCH_ADMISSION',
        predecessor_run=run.relative_to(root).as_posix(),metadata=metadata,
        contract=contract,decision=decision,predecessor_manifest=manifest,successor_manifest=successor,
        completed_units=units,expected_counts=result['counts'],next_unit=manifest['suffix'][count],
        requires_fresh_writer_reconciliation=True)


def validate_plan(root,plan):
    root=Path(root).resolve()
    for row in plan['metadata']:asset(root,row)
    actual=prepare(root,root/plan['predecessor_run'],plan['contract'],plan['decision'],
        plan['predecessor_manifest'],plan['successor_manifest']['continuation_id'])
    if actual!=plan:raise ValueError('Restore plan or completed prefix changed')


def restore(root,plan,target,reader):
    """reader.verify_bytes performs GET-only full hash verification into a buffer."""
    root=Path(root).resolve();target=Path(target).resolve();target.relative_to(root)
    validate_plan(root,plan)
    if target.exists():raise FileExistsError('Never overlay an existing evaluation')
    pending=target.with_name(target.name+'.restore-pending')
    pending.mkdir(parents=True,exist_ok=False)
    durable_new(pending/'RESTORE_INTENT.json',dict(plan_sha256=digest(plan),scientific_calls=0))
    source=root/plan['predecessor_run']/'RETURNED/work/evaluation/episodes'
    for unit in plan['completed_units']:
        old=source/digest(unit['id']);commit=read(old/'COMMIT.json');provider=read(old/'PROVIDER.json')
        buffer=io.BytesIO()
        n=reader.verify_bytes(provider['file_id'],provider['sha256'],provider['bytes'],buffer)
        raw=buffer.getvalue()
        if n!=provider['bytes'] or len(raw)!=n or hashlib.sha256(raw).hexdigest()!=provider['sha256']:
            raise ValueError('Actual provider archive bytes differ')
        directory=pending/'episodes'/digest(unit['id']);directory.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            members=archive.getmembers()
            if len(members)!=len(FILES) or {m.name for m in members}!=set(FILES) or not all(m.isfile() for m in members):
                raise ValueError('Exact original regular archive members required')
            for member in members:
                value=archive.extractfile(member).read()
                expected=(file_sha(old/'OPEN.json') if member.name=='OPEN.json' else commit['files'][member.name])
                if hashlib.sha256(value).hexdigest()!=expected:raise ValueError('Committed member bytes differ')
                (directory/member.name).write_bytes(value)
        # Copy original receipt and commit bytes, never reconstruct historical journals.
        for name in ('PROVIDER.json','COMMIT.json','OPEN_UPLOAD_INTENT.json','RESULT_UPLOAD_INTENT.json'):
            (directory/name).write_bytes((old/name).read_bytes())
    ledger=SuffixLedger(pending,plan['contract'],plan['successor_manifest'],root=root)
    if ledger.summary()['counts']!=plan['expected_counts'] or ledger.next_unit()!=plan['next_unit']:
        raise ValueError('Restored ledger does not preserve the completed prefix')
    if ledger.directory(FIRST).exists():raise ValueError('Historical UNKNOWN must not gain a directory')
    durable_new(pending/'RESTORE_VERIFIED.json',dict(plan_sha256=digest(plan),counts=plan['expected_counts'],
        next_unit=plan['next_unit'],scientific_calls=0,launch_admitted=False))
    if target.exists():raise FileExistsError('Restore destination appeared')
    pending.rename(target)
    return read(target/'RESTORE_VERIFIED.json')
