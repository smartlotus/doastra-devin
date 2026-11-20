"""Host publication metadata, followed by full input materialization on the VM."""
from collections import Counter
import os
from pathlib import Path
import shutil
import tarfile
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,digest,inside,atomic,stage as extract_stage
from .inputs import specification,asset,validate_metadata
from .data_transport import reference,restore


def metadata_ready(root,c,downloads):
    specification(c)
    required=('data','data_admission','data_provider','data_publication_proof','initial_model','prefix','root_registration','evaluator','world','scene','native_assets')
    missing=[k for k in required if c.get(k) is None]
    if missing:raise ValueError('UNBOUND published inputs: '+', '.join(missing))
    if c.get('data_materialization')!='CLOUD_VERIFIED_INPUTS':raise ValueError('Explicit cloud materialization required')
    for key in ('world','scene','evaluator'):asset(root,c[key])
    for ref in c['native_assets']:asset(root,ref)
    for key in ('observation_gate','fixture_reader','rules','fixture','native_environment'):asset(root,c['prefix'][key])
    mp=asset(root,c['data']);m=read(mp);admission=read(asset(root,c['data_admission']));provider=read(asset(root,c['data_provider']))
    if m['schema']!='doastra.round2.portable.v1' or m['contract_id']!=digest({k:v for k,v in m.items() if k!='contract_id'}):
        raise ValueError('Actual published portable manifest differs')
    reference(provider);validate_metadata(admission,provider,m,sha(mp))
    publication_path=asset(root,c['data_publication_proof'])
    from .data_acceptance import validate as validate_acceptance
    validate_acceptance(read(publication_path),sha(publication_path),provider,admission,sha(mp))
    rows=m['episodes'];large=m['data']['large_episode_ids'];small=m['data']['small_episode_ids'];by_id={r['id']:r for r in rows}
    if (len(rows)!=96 or len(by_id)!=96 or len(set(r['root'] for r in rows))!=96
            or len(large)!=96 or len(set(large))!=96 or set(large)!=set(by_id)
            or len(small)!=24 or len(set(small))!=24 or not set(small)<=set(large)
            or m['data']['normalization_fit_ids']!=small):raise ValueError('Published nested24/96 identity differs')
    for ids,n in ((small,12),(large,48)):
        if Counter(by_id[x]['condition'] for x in ids)!={k:n for k in c['conditions']}:raise ValueError('Published condition balance differs')
    if any(r['split']!='train' or r['source']!='simulation_expert' or r['label_qualified'] is not True or r['steps']<2 for r in rows):
        raise ValueError('Published training/pair eligibility differs')
    roots=c['development_roots'];registration=read(asset(root,c['root_registration']))['reservation']
    if (len(roots)!=6 or len(set(roots))!=6 or any(type(x) is not int for x in roots)
            or registration['owner_thread']!='01a15f00-70bc-78e2-a595-8e064a81be57' or registration.get('unresolved')
            or registration['status']!='RESERVED_WITH_DISCLOSED_COVERAGE' or registration['roles']['development']!=roots):
        raise ValueError('Development root reservation differs')
    if set(roots)&(set(r['root'] for r in rows)|set(m['experiment']['evaluation_root_ids'])):raise ValueError('Training/dev overlap')
    source=c['initial_model'];model=read(asset(root,source['manifest']));model_ref=read(asset(root,source['provider']));receipt=read(asset(root,source['receipt']))
    if source['data_contract_id']!=m['contract_id'] or source['stats_sha256']!=digest(m['stats']):raise ValueError('Initial source data/statistics identity differs')
    if (model['model_id'],model['dose'],model['seed'],model['step'])!=('96_7101',96,7101,5000):raise ValueError('Formal initial model absent')
    expected=dict(data_manifest_sha256=sha(mp),normalization_sha256=digest(m['stats']),selection_sha256=admission['selection_sha256'],
                  config_sha256=source['config']['sha256'],checkpoint_sha256=source['checkpoint']['sha256'],checkpoint_bytes=source['checkpoint']['bytes'],
                  provider_ref_sha256=source['provider']['sha256'],final_receipt_sha256=source['receipt']['sha256'])
    if any(model.get(k)!=v for k,v in expected.items()):raise ValueError('Published model/data/selection identity differs')
    if receipt['status']!='COMMITTED' or receipt['step']!=5000 or receipt['identity']!=source['checkpoint_identity']:
        raise ValueError('Actual final5000 receipt differs')
    from .final_archive import validate_provider
    _,model_ref,_=validate_provider(root,source)
    if not isinstance(downloads,dict) or set(downloads)!={'checkpoint_archive','backbone'}:
        raise ValueError('Separate checkpoint archive and backbone downloads required')
    if downloads['checkpoint_archive']!=model_ref:
        raise ValueError('Actual original archive provider receipt required')
    ref=downloads['backbone']
    if any(ref.get(k)!=source['backbone'][k] for k in ('bytes','sha256')) or not ref.get('file_id'):
        raise ValueError('Published backbone download differs')
    asset(root,source['config'])
    return dict(status='PUBLISHED_METADATA_BOUND_FULL_READER_REQUIRED_ON_VM',provider=provider,manifest=m,model=model)


def install_tree(stage,target):
    """Preserve the source tree and share same-filesystem immutable array bytes."""
    stage,target=Path(stage),Path(target)
    for source in stage.rglob('*'):
        if not source.is_file():continue
        if source.is_symlink():raise ValueError('Restored input symlink refused')
        dest=inside(target,source.relative_to(stage).as_posix());dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if sha(dest)!=sha(source):raise ValueError('Restored dataset collides with source package metadata')
        else:os.link(source,dest)


def materialize(package,cfg,api_factory,boundary,work):
    package=Path(package);work=Path(work);c=read(package/cfg['contract_path'])
    meta=metadata_ready(package,c,cfg['input_downloads']);provider=meta['provider']
    reserve=cfg['storage']['min_free_bytes'];archive=work/'dataset.tar'
    if shutil.disk_usage(work).free<2*provider['artifact']['bytes']+reserve:
        raise ValueError('Cloud filesystem cannot retain dataset tar and extracted arrays')
    receipt=restore(provider,api_factory,boundary,archive,work/'dataset_transport',min_free_bytes=reserve)
    target=inside(package,c['data']['path']).parent;stage=work/'dataset_stage'
    extract_stage(archive,provider['artifact']['sha256'],stage,max_bytes=provider['artifact']['bytes'])
    if sha(stage/'manifest.json')!=c['data']['sha256']:raise ValueError('Restored published manifest differs')
    install_tree(stage,target);atomic(package/'MX_DATA_RESTORE_RECEIPT.json',receipt)
    from .final_archive import restore_checkpoint
    archive_ref=cfg['input_downloads']['checkpoint_archive']
    if shutil.disk_usage(work).free<2*archive_ref['bytes']+reserve:
        raise ValueError('No archive and capsule storage reserve')
    def get_archive(ref,path):
        boundary.ensure();boundary.inflight=True
        try:
            with path.open('xb') as out:
                n=api_factory().verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],out)
        finally:boundary.inflight=False
        if n!=ref['bytes']:raise ValueError('Full archive download length differs')
    model_proof=restore_checkpoint(package,c['initial_model'],archive_ref,get_archive,work/'initial_model_archive')
    atomic(package/'MX_MODEL_RESTORE_RECEIPT.json',model_proof)
    for key in ('backbone',):
        ref=cfg['input_downloads'][key]
        dest=inside(package,c['initial_model'][key]['path']);dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if sha(dest)!=ref['sha256'] or dest.stat().st_size!=ref['bytes']:raise ValueError('Bundled model asset differs')
            continue
        if shutil.disk_usage(work).free<ref['bytes']+reserve:raise ValueError('No model asset storage reserve')
        boundary.ensure();boundary.inflight=True
        try:
            with dest.with_name(dest.name+'.pending').open('xb') as out:n=api_factory().verify_bytes(ref['file_id'],ref['sha256'],ref['bytes'],out)
        finally:boundary.inflight=False
        pending=dest.with_name(dest.name+'.pending')
        if n!=ref['bytes'] or sha(pending)!=ref['sha256']:raise ValueError('Actual model asset download differs')
        os.replace(pending,dest)
    return receipt
