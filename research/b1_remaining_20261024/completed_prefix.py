"""Verify external completed work without manufacturing a new run's progress."""
import hashlib
import json
import math
from pathlib import Path
import tarfile

ORDER=[dict(id=f'dose{dose}_seed{seed}',dose=dose,seed=seed)
       for seed in (886101,886102,886103) for dose in (30,120)]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def verify(acceptance_path,archive_path,expected_acceptance_sha256,registration):
    if registration['experiment']['model_order']!=ORDER:
        raise ValueError('Original paired six-model order differs')
    if sha(acceptance_path)!=expected_acceptance_sha256:
        raise ValueError('Frozen external acceptance identity differs')
    a=json.loads(Path(acceptance_path).read_bytes());f=a['final'];release=a['release']
    if (a.get('status')!='FIRST_STUDENT_PROVIDER_AND_GROUP_VERIFIED'
            or a.get('actual_group_check') is not True or release.get('status')!='RELEASE_CONFIRMED'
            or any(release.get(k)!=a.get(k) or f.get(k)!=a.get(k) for k in ('endpoint','notebook_uuid'))
            or f.get('status')!='B1_STUDENT_PROVIDER_SAVED_GROUP_CLOSED'
            or f.get('actual_formal_updates')!=10000 or f.get('qualification_updates')!=3):
        raise ValueError('Actual completed and released first-model evidence required')
    provider=a['provider']
    if (provider!=f['student_delivery']['provider'] or provider.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or Path(archive_path).stat().st_size!=provider['bytes'] or sha(archive_path)!=provider['sha256']
            or a['independent_archive_sha256']!=provider['sha256']):
        raise ValueError('Independent original archive identity differs')
    with tarfile.open(archive_path) as tf:
        members=tf.getmembers();names=[m.name for m in members]
        if len(names)!=len(set(names)) or not all(m.isfile() for m in members):
            raise ValueError('Ambiguous original archive members')
        training=json.load(tf.extractfile('TRAINING_RESULT.json'))
        exported=json.load(tf.extractfile('first_inference.EXPORT.json'))
    p=training['provider'];student=f['student_delivery']
    if (training.get('status')!='FIRST_FORMAL10000_COMPLETE_STUDENT_DELIVERY_PENDING'
            or training.get('formal_optimizer_updates')!=10000 or training.get('qualification_optimizer_updates')!=3
            or exported.get('model')!=ORDER[0] or exported.get('provider_checkpoint')!=p
            or p.get('status')!='B1_FULL_STATE_PROVIDER_VERIFIED' or p.get('step')!=10000
            or p.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or p.get('line')!='b1'
            or not p.get('file_id') or p.get('checkpoint_sha256')!=student.get('checkpoint_sha256')
            or exported.get('model_sha256')!=student.get('model_sha256')):
        raise ValueError('Actual first-model full-state and inference identities differ')
    return dict(status='EXTERNAL_FIRST_MODEL_VERIFIED_NOT_LOCAL_CAMPAIGN_PROGRESS',
        acceptance_sha256=expected_acceptance_sha256,archive_sha256=provider['sha256'],
        original_order=ORDER,completed_model=ORDER[0],historical_formal_updates=10000,
        next_model=ORDER[1],remaining_model_ids=[x['id'] for x in ORDER[1:]],
        checkpoint_provider=p,student_outcome=student['outcome'],consumed_development_root=941001,
        new_run_completed=[],new_run_optimizer_updates=0)


def execution_order(proof,allowed):
    if (proof.get('status')!='EXTERNAL_FIRST_MODEL_VERIFIED_NOT_LOCAL_CAMPAIGN_PROGRESS'
            or proof.get('original_order')!=ORDER or proof.get('completed_model')!=ORDER[0]
            or proof.get('remaining_model_ids')!=[x['id'] for x in ORDER[1:]]
            or proof.get('new_run_completed')!=[] or proof.get('new_run_optimizer_updates')!=0):
        raise ValueError('Verified external prefix required; never import local progress')
    # This prospective stage admits only the next registered model. Later stages
    # must bind their own newly completed predecessor evidence.
    if allowed!=[ORDER[1]['id']]:raise ValueError('Only the next paired120 model is in scope')
    return [ORDER[1]]


def scoped_order(root,outer,data):
    root=Path(root).resolve();scope=outer['execution_scope']
    if (scope.get('status')!='EXACT_MODEL_SCOPE_FROZEN'
            or data.get('contract_id')!='8074604ef944a0a8df586a41b199818d272830782254b213aeab84f61162d795'
            or data['experiment']['model_order']!=ORDER):
        raise ValueError('Original admitted data and registered full order required')
    evidence=scope['external_completed_prefix']
    paths={}
    for key in ('acceptance','archive','registration'):
        ref=evidence[key];p=(root/ref['path']).resolve();p.relative_to(root)
        if p.stat().st_size!=ref['bytes'] or sha(p)!=ref['sha256']:
            raise ValueError('Bound predecessor source differs: '+key)
        paths[key]=p
    registration=json.loads(paths['registration'].read_bytes())['export_policy']
    proof=verify(paths['acceptance'],paths['archive'],evidence['acceptance']['sha256'],registration)
    return execution_order(proof,scope['allowed_model_ids'])


def validate_campaign(campaign,order,mode):
    n=campaign.get('next_index')
    if type(n) is not int or not 0<=n<len(order):
        raise ValueError('Current-scope nonnegative unfinished cursor required')
    completed=campaign.get('completed');spent=campaign.get('spent')
    if (not isinstance(completed,list) or not isinstance(spent,dict)
            or [r.get('model') for r in completed]!=order[:n]):
        raise ValueError('Completed models must belong only to this run prefix')
    prior={r['id'] for r in order[:n]}
    permitted=prior|({order[n]['id']} if mode=='resume' else set())
    if not prior<=set(spent)<=permitted or any(
            type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in spent.values()):
        raise ValueError('Only actual current-run elapsed work may be imported')
