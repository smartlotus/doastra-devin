"""Publish closed next-model outputs while preserving full checkpoint references."""
from pathlib import Path
from .failure_archive import select,CAP
from research.b1_formal30_20261024.runtime import create,restore_exchange
from research.b1_formal30_20261024.student_result import closed_child
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,atomic
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files
from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit


def inspect(base):
    base=Path(base).resolve();closed=read(base/'CHILD_TREE_CLOSED.json');ended=read(base/'JOB_EXIT.json')
    if (closed.get('status')!='EXACT_CHILD_PROCESS_GROUP_EMPTY' or closed.get('members')!=[]
            or ended.get('exit_code')!=0 or ended.get('stdout_closed') is not True
            or ended.get('child')!=closed.get('original_child')):
        raise ValueError('Successful original outer child and empty group required')
    training=read(base/'TRAINING_RESULT.json');exported=read(base/'first_inference.EXPORT.json')
    if (training.get('status')!='NEXT_FORMAL10000_COMPLETE_EXPORT_PENDING'
            or training.get('formal_optimizer_updates')!=10000 or training.get('qualification_optimizer_updates')!=3
            or training.get('model_id')!='dose120_seed886101'
            or exported.get('status')!='NEXT_FIXED10000_INFERENCE_EXPORTED_EVALUATION_PENDING'
            or exported.get('model')!=dict(id='dose120_seed886101',dose=120,seed=886101)
            or exported.get('provider_checkpoint')!=training.get('provider')):
        raise ValueError('Exact next-model training and export required')
    provider=training['provider']
    if (provider.get('status')!='B1_FULL_STATE_PROVIDER_VERIFIED' or provider.get('step')!=10000
            or provider.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or provider.get('line')!='b1' or not provider.get('file_id')):
        raise ValueError('Original full-state provider receipt required')
    intent,export_exit=closed_child(base/'cold_children/NEXT_EXPORT')
    expected=[str(base/'venv/bin/python'),'-B','-m','research.b1_remaining_20261024.model_export',
              '--base',str(base),'--root',str(base/'deployment'),'--destination',str(base/'first_inference')]
    if intent.get('argv')!=expected or export_exit['exit_code']!=0:
        raise ValueError('Exact successful next-model export child required')
    archive=Path(exported['archive']).resolve()
    if (archive!=base/'first_inference.tar.gz' or archive.stat().st_size!=exported['bytes']
            or sha(archive)!=exported['sha256']):raise ValueError('Actual inference archive differs')
    return training,exported,archive


def save(base,config,context):
    base=Path(base).resolve();training,exported,inference=inspect(base)
    files,omitted=select(base)
    files['first_inference.tar.gz']=inference
    if sum(p.stat().st_size for p in files.values())>CAP:raise ValueError('Closed output archive exceeds explicit bound')
    folder=base/'training_delivery';folder.mkdir(exist_ok=False)
    summary=dict(context,status='NEXT_MODEL_CLOSED_OUTPUTS_NOT_YET_PROVIDER_VERIFIED',model_id=training['model_id'],
        formal_optimizer_updates=10000,qualification_optimizer_updates=3,development_episodes=0,
        historical_formal_updates_not_charged_here=10000,training=training,inference=exported,
        included={n:dict(sha256=sha(p),bytes=p.stat().st_size) for n,p in files.items()},
        omitted_only_exact_provider_verified_bytes=omitted,release_eligible=False)
    atomic(folder/'SUMMARY.json',summary);files['SUMMARY.json']=folder/'SUMMARY.json'
    archive=archive_files(folder/'TRAINING_OUTPUTS.tar',files)
    _,boundary=create(base/'deployment',read(base/'deployment/manifest.json'),closeout=True)
    restore_exchange(boundary.controlled);objects=boundary.controlled.objects
    for p in Path(objects.store.private).joinpath('uploads').glob('*.json'):
        if read(p).get('status')!='COMMITTED':raise ValueError('Existing uncertain upload; retain original VM')
    with complete_unit(boundary,closeout=True):
        proof=objects.put(archive,'b1next_'+config['notebook_uuid'].replace('-','')+'_outputs',CAP+1024**2,closeout=True)
    if proof.get('sha256')!=sha(archive) or proof.get('bytes')!=archive.stat().st_size or not proof.get('file_id'):
        raise ValueError('Full output provider proof differs')
    if any(sha(files[n])!=v['sha256'] for n,v in summary['included'].items()):raise ValueError('Closed evidence changed')
    result=dict(summary,status='NEXT_MODEL_OUTPUTS_PROVIDER_VERIFIED',provider=proof)
    atomic(base/'TRAINING_DELIVERY.json',result)
    return result
