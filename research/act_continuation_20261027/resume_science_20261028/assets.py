"""Read-only exact asset mapping for ACT019; no credentials/network/copies.

build: bind existing provider metadata to frozen019 arrays/checkpoints.
resolve: verify explicit mounted roots, emit relocatable models.load bindings.
No recursive scanning or automatic download/extraction is performed.
"""
import argparse
import json
from pathlib import Path
try:
    from . import audit
except ImportError:
    import audit

ROOT=audit.ROOT
STAGE=ROOT/'.runtime/act_eval_suffix_20261024/packet002/cold'
PROVIDER=ROOT/'deliverables/pusht_dataset192_20261022/DATASET_PROVIDER_REF.json'
PLAN_SHA='3c915fd5bf7eb6c29ad037ddd9a93ef2975b482c25d932895f4c0a03c13deb9c'

def ref(path):
    return dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=audit.sha(path))

def build():
    audit.require(audit.sha(audit.OUT/'PLAN.json')==PLAN_SHA,'Original019 plan unchanged')
    plan=audit.read(audit.OUT/'PLAN.json'); provider=audit.read(PROVIDER)
    manifest=ROOT/'deliverables/pusht_dataset192_20261022/manifest.json'
    audit.require(audit.sha(manifest)==plan['data_manifest']['sha256']==provider['manifest_sha256'],'Exact original DATA192 manifest')
    from research.act_time_20261021.formal_data_transport import implementation
    implementation().validate(provider)
    data=audit.read(manifest); by={r['relative_path']:r for r in data['assets']}
    arrays=[]
    for a in plan['input_array_assets']:
        audit.require(by[a['relative_path']]==a,'Exact original array member')
        arrays.append(dict(**a,archive_member=a['relative_path'],source='DATA192_41_ORDERED_PARTS'))
    training_path=STAGE/plan['training']['path']
    audit.require(ref(training_path)['sha256']==plan['training']['sha256'],'Original staged training')
    models={}; metadata=[]
    from research.pusht_formal_eval_20261024.bind_final import expected_bindings
    for model_id,b in plan['model_bindings'].items():
        directory=STAGE/'inputs/models'/model_id
        expected=expected_bindings(directory,'models/'+model_id,
            {k:b[k] for k in ('data_manifest','config','backbone')},audit.read(training_path),model_id)
        audit.require(expected==b,'Original full model provenance and bindings')
        p=audit.read(directory/'CHECKPOINT_PROVIDER_REF.json')
        models[model_id]=dict(provider=p,checkpoint_member=p['checkpoint_member'],
            checkpoint=b['checkpoint'],original_bindings=b,
            metadata={key:ref(directory/name) for key,name in {
                'model_manifest':'MODEL_MANIFEST.json','model_provider_ref':'CHECKPOINT_PROVIDER_REF.json',
                'final_receipt':'FINAL_COMMITTED.json','training_run':'RUN.json','training_terminal':'TERMINAL.json'}.items()})
        metadata.extend(models[model_id]['metadata'].values())
    boot=audit.read(STAGE/'BOOTSTRAP_PLAN.json')
    backbone=next(r for r in boot['downloads'] if r['asset']['path']=='shared/resnet18-f37072fd.pth')
    shared={k:ref(STAGE/plan['model_bindings']['24_7101'][k]['path']) for k in ('config','data_manifest')}
    value=dict(schema='ACT019_EXISTING_ASSET_MAP_V1',plan_sha256=PLAN_SHA,
        status='METADATA_MAPPING_VERIFIED_REMOTE_AVAILABILITY_UNOBSERVED',
        dataset=dict(provider_metadata=ref(PROVIDER),manifest=ref(manifest),provider=provider,arrays=arrays,
                     required_array_bytes=sum(a['size_bytes'] for a in arrays),
                     transport='research.act_time_20261021.formal_data_transport.restore',
                     note='41 ordered parts form one TAR; member byte offsets are not in these manifests. Do not guess ranges or treat descriptor bytes as TAR.'),
        models=models,shared=shared,backbone=backbone,training=ref(training_path),
        existing_model_restore='research.pusht_formal_eval_20261024.restore_model.restore',
        calls=dict(provider=0,model=0,native=0),copied_payload_bytes=0,
        limitations='Original provider receipts establish identity, not current availability. No runtime/allocation/launch admission is granted.')
    return value

def safe(base,relative):
    p=(base/relative).resolve();p.relative_to(base.resolve());return p

def verify(path,expected):
    return path.is_file() and path.stat().st_size==expected.get('bytes',expected.get('size_bytes')) and audit.sha(path)==expected['sha256']

def resolve(mapping,common_root,data_root,model_root,metadata_root):
    """Existing mount files only. All model assets must be inside common_root.

    model_root has original models/<id>/... and shared/... layout;
    metadata_root is the original cold packet (small metadata may be mounted
    separately). No symlink/hardlink/copy, no write outside caller's JSON output.
    """
    common_root=Path(common_root).resolve();data_root=Path(data_root).resolve()
    model_root=Path(model_root).resolve();metadata_root=Path(metadata_root).resolve()
    missing=[]; arrays=[]; bound={}; inspected=0
    def locate(candidates,expected,label):
        nonlocal inspected
        for path in dict.fromkeys(p.resolve() for p in candidates):
            path.relative_to(common_root)
            if path.is_file():
                inspected+=1
                audit.require(verify(path,expected),'Existing candidate has wrong bytes: '+str(path))
                return dict(path=path.relative_to(common_root).as_posix(),bytes=path.stat().st_size,sha256=expected['sha256'])
        missing.append(dict(asset=label,candidates=[str(p) for p in candidates],expected=expected))
        return None
    for row in mapping['dataset']['arrays']:
        path=safe(data_root,row['relative_path'])
        r=locate([path],row,'data:'+row['relative_path'])
        if r:arrays.append(r)
    for name,item in mapping['models'].items():
        b={}
        for key,expected in item['original_bindings'].items():
            candidates=[safe(model_root,expected['path'])]
            if key in item['metadata']:
                candidates.append(safe(metadata_root,'inputs/models/'+name+'/'+Path(expected['path']).name))
            if key in ('config','data_manifest','backbone'):
                candidates.append(safe(metadata_root,expected['path']))
            r=locate(candidates,expected,name+':'+key)
            if r:b[key]=r
        bound[name]=b
    training=mapping['training']; tr=locate([safe(metadata_root,'inputs/TRAINING.json')],training,'training')
    ready=not missing
    if ready:
        from research.pusht_formal_eval_20261024.models import validate
        for name,b in bound.items():validate(common_root,b,audit.read(common_root/tr['path']),name)
    return dict(schema='ACT019_MOUNT_RESOLUTION_V1',status='VERIFIED_ORIGINAL_INPUTS_NOT_MODEL_RUN' if ready else 'MISSING_EXACT_MOUNT_ASSETS',
        common_root=str(common_root),data_root=str(data_root),model_bindings=bound,training=tr,
        verified_array_count=len(arrays),missing=missing,files_hashed=inspected,
        copied_payload_bytes=0,provider_calls=0,model_calls=0,plan_sha256=mapping['plan_sha256'])

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build'); b.add_argument('--output',required=True)
    r=sub.add_parser('resolve');r.add_argument('--map',required=True);r.add_argument('--common-root',required=True)
    r.add_argument('--data-root',required=True);r.add_argument('--model-root',required=True);r.add_argument('--metadata-root',required=True);r.add_argument('--output',required=True)
    a=p.parse_args()
    value=build() if a.command=='build' else resolve(audit.read(a.map),a.common_root,a.data_root,a.model_root,a.metadata_root)
    with Path(a.output).open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=value['status'],provider_calls=0,copied_payload_bytes=0)))

def measure_resolved(resolution,owner_event,owner_stop):
    """Root-owned qualified-runtime adapter, no resource or provider operations.

    Yield original019 rows; caller persists them. Model construction uses the
    existing strict loader (and its qualified CUDA/cache requirements).
    """
    audit.require(resolution['status']=='VERIFIED_ORIGINAL_INPUTS_NOT_MODEL_RUN','Complete mount resolution required')
    audit.require(audit.sha(audit.OUT/'PLAN.json')==resolution['plan_sha256']==PLAN_SHA,'Unchanged019 plan')
    from research.pusht_formal_eval_20261024.models import load
    from research.pusht_formal_act_20261024.portable_unit.dataset_adapter import Dataset
    base=Path(resolution['common_root']); training=audit.read(base/resolution['training']['path'])
    data_path=base/resolution['model_bindings']['24_7101']['data_manifest']['path']
    data=audit.read(data_path)
    dataset=Dataset(resolution['data_root'],data,data['data']['small_episode_ids'])
    models={}
    try:
        for name in audit.MODELS:
            if owner_stop():raise RuntimeError('STOP_BEFORE_MODEL_LOAD')
            models[name]=load(base,resolution['model_bindings'][name],training,name,owner_event)
        yield from audit.run_loaded(audit.read(audit.OUT/'PLAN.json'),dataset,models,stop=owner_stop,deadline_seconds=900)
    finally:
        models.clear()

if __name__=='__main__':main()
