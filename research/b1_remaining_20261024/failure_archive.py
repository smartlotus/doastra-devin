"""Save closed failure outputs; omit large bytes only with exact provider proof."""
from pathlib import Path
from research.b1_formal30_20261024.runtime import create,bootstrap,restore_exchange
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,atomic
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files
from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit

CAP=512*1024**2


def select(base):
    base=Path(base).resolve();refs={};files={};omitted={}
    for path in (base/'runs').glob('**/provider/*/PROVIDER.json'):
        proof=read(path)
        if (proof.get('status')!='B1_FULL_STATE_PROVIDER_VERIFIED' or not proof.get('file_id')
                or proof.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'):
            raise ValueError('Incomplete provider checkpoint proof')
        for digest,size in [(proof['sha256'],proof['bytes']),(proof['checkpoint_sha256'],proof['checkpoint_bytes'])]:
            refs[(digest,size)]=proof
    for tree in ('runs','children','cold_children','native','offline_prefix','first_inference'):
        for path in (base/tree).rglob('*'):
            if not path.is_file():continue
            if path.is_symlink():raise ValueError('Linked output is not a closed failure artifact')
            name=path.relative_to(base).as_posix()
            proof=refs.get((sha(path),path.stat().st_size)) if path.suffix in ('.pt','.tar') else None
            if proof:omitted[name]=proof
            else:files[name]=path
    for name in ('JOB_INTENT.json','JOB_STARTED.json','JOB_EXIT.json','CHILD_TREE_CLOSED.json','job_stdout.log',
                 'TRAINING_RESULT.json','NATIVE_CONTRACT.json','STUDENT_BINDING.json','STUDENT_DISPATCH.json',
                 'STUDENT_DISPATCH_PROVIDER.json','first_inference.EXPORT.json','first_inference.tar.gz'):
        if (base/name).is_file():files[name]=base/name
    if sum(p.stat().st_size for p in files.values())>CAP:raise ValueError('Unsaved failure outputs exceed explicit archive cap; retain VM')
    return files,omitted


def save(base,config,context):
    base=Path(base).resolve();closed=read(base/'CHILD_TREE_CLOSED.json')
    if closed.get('status')!='EXACT_CHILD_PROCESS_GROUP_EMPTY' or closed.get('members')!=[]:
        raise ValueError('Closed exact child group required')
    source=base/'source';deployment=base/'deployment'
    if (deployment/'manifest.json').exists():
        _,boundary=create(deployment,read(deployment/'manifest.json'),closeout=True)
    else:_,boundary=bootstrap(source,base/'SOURCE_INDEX.json',config['source_index_sha256'],closeout=True)
    restore_exchange(boundary.controlled)
    objects=boundary.controlled.objects
    # Never overwrite or repeat an uncertain original upload.
    for path in (Path(objects.store.private)/'uploads').glob('*.json'):
        if read(path).get('status')!='COMMITTED':raise ValueError('Original provider upload unresolved; retain VM and journal')
    files,omitted=select(base)
    folder=base/'failure_delivery';folder.mkdir(exist_ok=False)
    summary=dict(context,status='CLOSED_FAILURE_OUTPUTS_NOT_SCIENTIFIC_COMPLETION',
                 child_exit=read(base/'JOB_EXIT.json'),child_tree=closed,
                 included={n:dict(sha256=sha(p),bytes=p.stat().st_size) for n,p in files.items()},
                 omitted_only_exact_provider_verified_bytes=omitted,release_eligible=False)
    atomic(folder/'FAILURE_SUMMARY.json',summary);files['FAILURE_SUMMARY.json']=folder/'FAILURE_SUMMARY.json'
    archive=archive_files(folder/'FAILURE.tar',files)
    with complete_unit(boundary,closeout=True):
        proof=objects.put(archive,'b1failure_'+config['notebook_uuid'].replace('-',''),CAP+1024**2,closeout=True)
    result=dict(summary,provider=proof,status='CLOSED_FAILURE_OUTPUTS_PROVIDER_SAVED')
    atomic(base/'FAILURE_DELIVERY.json',result)
    return result
