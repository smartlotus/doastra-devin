"""B2 explicit transport-name successor of launch011. Originals remain immutable."""
import argparse
import importlib.util
import json
import os
import re
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
OUT=ROOT/'reports/b2_kaggle_20261026/continuation012'
OLD=HERE.parent/'hold008_launch';BIND=HERE.parent/'hold009_binding'
sys.path.insert(0,str(HERE.parent/'hold010_consumption'))
import consume

def read(p):return consume.read(p)
def sha(p):return consume.sha(p)
def save(p,v):consume.save(p,v)
def row(p):return dict(path=str(Path(p).resolve()),bytes=Path(p).stat().st_size,sha256=sha(p))

def prepare(destination,bootstrap=None,stage=False):
    destination=Path(destination).resolve();destination.relative_to(OUT.resolve());destination.mkdir(parents=True,exist_ok=False)
    identity=read(ROOT/'.runtime/b2_kaggle_20261026/launch011/ROOT_INTENT.json')
    builder=consume.load_frozen_builder()
    original=consume.inspect_psutil(ROOT/'.runtime/b2_kaggle_20261026/psutil_recovery003/psutil.tar')
    assets=read(OLD/'ASSETS.json')
    can_path=ROOT/'reports/can_kaggle_20261026/b2_mapping015/MAPPING.json'
    if sha(can_path)!='4f7f9241e2106ca611a4ca6022a6845e81c3d5072a82cbf01a9f7a7dbc73749f':raise ValueError('CAN_MAPPING_CHANGED')
    can={r['original_path']:r for r in read(can_path)['files']}
    ref=identity['ref']+'-input';mount='/kaggle/input/datasets/'+ref
    mapping={}
    for name,expected in read(OLD/'SOURCE_SHA256.json')['files'].items():
        mapping[name]=consume.verify(OLD/name,expected)
    mapping['SOURCE_SHA256.json']=row(OLD/'SOURCE_SHA256.json')
    for name in ('binding.py','entry.py'):mapping[name]=row(BIND/name)
    originals={'native.bin':(consume.NATIVE_PATH,assets['native_environment']),
        'psutil.bin':(original['path'],assets['psutil_supplement']),
        'source.bin':(ROOT/assets['source_packet']['local_path'],assets['source_packet'])}
    for name,(path,expected) in originals.items():mapping[name]=consume.verify(path,expected)
    libraries={}
    alias_evidence=ROOT/'.runtime/can_kaggle_20261026/runtime012_stage/upload/readback_alias014/READBACK_ALIAS014.json'
    evidence014=read(alias_evidence)
    original_name='libstdc++.so.6.0.33'; provider_name='libstdc.so.6.0.33'
    if (evidence014['status']!='PRIVATE_VERSION1_EXACT_ALIAS_FULL_BYTES_VERIFIED'
        or evidence014['aliases']!={original_name:provider_name}):raise ValueError('OBSERVED_EXACT_ALIAS_REQUIRED')
    for logical,expected in assets['libraries'].items():
        name=Path(logical).name
        if name==original_name:
            observed=evidence014['files'][original_name]
            if {k:observed[k] for k in ('bytes','sha256')}!=expected or observed['provider_name']!=provider_name:raise ValueError('ALIAS_BYTES_IDENTITY')
            name=provider_name
        if name in mapping:raise ValueError('FLAT_ALIAS_COLLISION')
        evidence=can[logical]
        if {k:evidence[k] for k in ('bytes','sha256')}!=expected or evidence['status']!='FULL_SHA256_SIZE_PASS':raise ValueError('CAN_LIBRARY_EVIDENCE_CHANGED')
        path=Path(evidence['local_path'])
        # Existing Can mapping owns repeated full-library verification; stage()
        # below still hashes exact bytes before root publication, never copies.
        if path.stat().st_size!=expected['bytes']:raise ValueError('STAGED_LIBRARY_SIZE')
        consume.verify(path,expected)  # full SHA even for a non-staged draft
        mapping[name]=dict(path=str(path),**expected);libraries[logical]=mount+'/'+name
    if original_name in mapping or provider_name not in mapping:raise ValueError('EXACT_ALIAS_MEMBER_REQUIRED')
    save(destination/'TRANSPORT_ALIAS.json',dict(aliases={original_name:provider_name},observed_can_receipt_sha256=sha(alias_evidence),logical_library_names_preserved=True))
    transport=ROOT/'reports/act_time_kaggle_20261026/revision007_launch/source_closure001/drive_transport.py'
    if sha(transport)!=builder.binding.TRANSPORT_SHA:raise ValueError('ORIGINAL_TRANSPORT_CHANGED')
    mapping['drive_transport.py']=row(transport)
    intent=read(BIND/'INTENT.template.json');intent.update({k:identity[k] for k in ('nonce','ref','namespace_parent_id')})
    intent['launch_config'].update(output='/kaggle/working/b2_hold011_once',
        python_root='/kaggle/input/datasets/lotus30/act-exact-runtime-cpu001-input',
        native_environment=mount+'/native.bin',psutil_supplement=mount+'/psutil.bin',source_packet=mount+'/source.bin',libraries=libraries)
    mounts=dict(bundle=mount,intent=mount+'/INTENT.json',old_bundle=mount,transport=mount+'/drive_transport.py',bootstrap=None,bootstrap_sha256=None)
    if bootstrap:
        binding=read(bootstrap)
        if set(binding)!={'dataset_ref','mount','sha256','readback_receipt'}:raise ValueError('PUBLIC_BOOTSTRAP_BINDING_ONLY')
        if (not re.fullmatch(r'lotus30/[a-z0-9-]+/1',binding['dataset_ref'])
            or binding['mount']!='/kaggle/input/datasets/'+binding['dataset_ref'].rsplit('/',1)[0]+'/access.json'
            or not re.fullmatch('[0-9a-f]{64}',binding['sha256'])):raise ValueError('BOOTSTRAP_EXACT_DATASET_MOUNT_HASH')
        mounts.update(bootstrap=binding['mount'],bootstrap_sha256=binding['sha256'])
        refs=[ref+'/1','lotus30/act-exact-runtime-cpu001-input/1',binding['dataset_ref']]
        save(destination/'BOOTSTRAP_BINDING.json',binding)
    else:refs=[ref+'/1','lotus30/act-exact-runtime-cpu001-input/1']
    save(destination/'INTENT.json',intent);save(destination/'MOUNTS.json',mounts)
    mapping['INTENT.json']=row(destination/'INTENT.json')
    save(destination/'PUBLIC_ASSET_MAPPING.json',dict(files=mapping,indexed_reused=['lotus30/act-exact-runtime-cpu001-input/1'],
        proposed_new=ref+'/1',can_dataset_dependency=False,can_mapping_sha256=sha(can_path),original_psutil=original,root_intent_sha256=sha(ROOT/'.runtime/b2_kaggle_20261026/launch011/ROOT_INTENT.json')))
    if bootstrap:
        if consume.configuration(intent,mounts,assets):raise ValueError('PUBLIC_MOUNT_CONFIGURATION_INCOMPLETE')
        builder.notebook(destination/'INTENT.json',mounts,destination/'notebook.ipynb')
    if stage:
        if not bootstrap:raise ValueError('BOOTSTRAP_UNBOUND_NO_FINAL_STAGE')
        target=destination/'input';target.mkdir()
        for name,expected in mapping.items():
            source=Path(expected['path']);consume.verify(source,expected)
            # Root-only stage, same-volume links; never copy fallback or mutate originals.
            os.link(source,target/name)
        save(target/'dataset-metadata.json',dict(id=ref,title=ref.split('/')[1],isPrivate=True,licenses=[dict(name='other')]))
    files={name:{k:v[k] for k in ('bytes','sha256')} for name,v in mapping.items()}
    value=dict(status='PROPOSED_NOT_PROVIDER_VERIFIED',dataset_ref=ref+'/1',notebook_ref=identity['ref'],files=files,
        input_directory=str(destination/'input'),dataset_refs=refs,expected_mounts=[mount,intent['launch_config']['python_root']],
        bootstrap_bound=bool(bootstrap),staged=stage,logical_bytes=sum(v['bytes'] for v in files.values()),
        independent_payload_copy_bytes=0,missing=[] if bootstrap else ['bootstrap mount','bootstrap SHA256','bootstrap dataset ref','actual private readback receipt'],
        notebook_sha256=sha(destination/'notebook.ipynb') if bootstrap else None,
        metadata_sha256=sha(destination/'input/dataset-metadata.json') if stage else None,
        root_intent_sha256=sha(ROOT/'.runtime/b2_kaggle_20261026/launch011/ROOT_INTENT.json'))
    save(destination/'STAGING.json',value);return value

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);p.add_argument('--bootstrap');p.add_argument('--stage',action='store_true');a=p.parse_args()
    print(json.dumps(prepare(a.destination,a.bootstrap,a.stage),indent=2))
