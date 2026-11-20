"""Offline staging: one archive hardlink,17 exact library copies, pinned sources."""
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'.runtime/can_kaggle_20261026/runtime012_stage'
REPORT=ROOT/'reports/can_kaggle_20261026/runtime012_stage'
SOURCE=ROOT/'research/can_kaggle_20261026/runtime011_cloud'
DATASET='lotus30/can-cpu-restore-assets012'
MOUNT='/kaggle/input/datasets/'+DATASET

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def save(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2);f.write('\n')

def main():
    assets=json.loads((SOURCE/'ASSETS.json').read_text())
    external={k:v for k,v in assets['libraries'].items() if not k.startswith('/content/')}
    if shutil.disk_usage(BASE).free-sum(v['bytes'] for v in external.values())<3*1024**3:
        raise OSError('Staging would violate3GiB reserve')
    packet=BASE/'input';packet.mkdir()
    archive=ROOT/assets['archive']['local_path']
    if archive.stat().st_size!=assets['archive']['bytes'] or sha(archive)!=assets['archive']['sha256']:raise ValueError('Archive differs')
    linked=packet/'environment.bin';os.link(archive,linked)
    if not os.path.samefile(archive,linked) or sha(linked)!=assets['archive']['sha256']:raise ValueError('Hardlink verification failed')
    provenance={}
    for original,row in external.items():
        source=Path(assets['library_local_sources'][original]);target=packet/Path(original).name
        if source.stat().st_size!=row['bytes'] or sha(source)!=row['sha256']:raise ValueError('Library source drift')
        shutil.copyfile(source,target)
        if sha(target)!=row['sha256']:raise ValueError('Copied library drift')
        provenance[target.name]=str(source)
    manifest=json.loads((SOURCE/'SOURCE_SHA256.json').read_text())
    for row in manifest['files']:
        source=SOURCE/row['path']
        if source.stat().st_size!=row['bytes'] or sha(source)!=row['sha256']:raise ValueError('Source manifest differs')
        shutil.copyfile(source,packet/row['path'])
    shutil.copyfile(SOURCE/'SOURCE_SHA256.json',packet/'SOURCE_SHA256.json')
    config=json.loads((SOURCE/'CONFIG.template.json').read_text())
    config.update(python_root='/kaggle/input/datasets/lotus30/act-exact-runtime-cpu001-input',
        environment_tar=MOUNT+'/environment.bin',output='/kaggle/working/can_runtime012',execute=True,
        external_library_paths={k:MOUNT+'/'+Path(k).name for k in external},
        notes='Runtime012 proposed indexed mount binding. Root must verify actual indexed mounts/readback before submit; provider identity not yet established.')
    save(packet/'CONFIG.json',config)
    save(packet/'dataset-metadata.json',dict(id=DATASET,title='can-cpu-restore-assets012',
        licenses=[dict(name='other')],isPrivate=True,
        description='Private Can CPU environment restore inputs. Original upstream package licenses apply. Proposed version1; no scientific/native qualification.'))
    notebook=json.loads((SOURCE/'can_cpu_restore.ipynb').read_text())
    cell=next(c for c in notebook['cells'] if c['cell_type']=='code');text=''.join(cell['source'])
    text=text.replace('BUNDLE = None','BUNDLE = '+repr(MOUNT)).replace('CONFIG = None','CONFIG = '+repr(MOUNT+'/CONFIG.json')).replace('CONFIG_SHA256 = None','CONFIG_SHA256 = '+repr(sha(packet/'CONFIG.json')))
    compile(text,'runtime012_notebook','exec');cell['source']=text.splitlines(keepends=True)
    save(BASE/'notebook.ipynb',notebook)
    files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in packet.iterdir() if p.name!='dataset-metadata.json'}
    logical=sum(r['bytes'] for r in files.values())+(packet/'dataset-metadata.json').stat().st_size+(BASE/'notebook.ipynb').stat().st_size
    value=dict(status='PROPOSED_NOT_PROVIDER_VERIFIED',dataset_ref=DATASET+'/1',
        notebook_ref='lotus30/can-cpu-restore012',private=True,provider_calls=0,
        input_directory=str(packet),files=files,metadata_sha256=sha(packet/'dataset-metadata.json'),
        notebook_sha256=sha(BASE/'notebook.ipynb'),config_sha256=sha(packet/'CONFIG.json'),
        source_manifest_sha256=sha(packet/'SOURCE_SHA256.json'),logical_staged_bytes=logical,
        independent_new_staged_payload_bytes=logical-archive.stat().st_size,
        archive_hardlink=dict(original=str(archive),staged=str(linked),samefile=True,
            original_inode=archive.stat().st_ino,staged_inode=linked.stat().st_ino,nlink=linked.stat().st_nlink,independent_new_bytes=0),
        library_source_paths=provenance,expected_mounts=[MOUNT,config['python_root']],
        mount_status='EXPECTED_FROM_OBSERVED_PROVIDER_LAYOUT_NOT_VERIFIED_FOR_NEW_DATASET',
        reused_python_dataset=assets['python_dataset_ref'],python_dataset_copied=False)
    save(REPORT/'STAGING.json',value);print(json.dumps({k:value[k] for k in ('status','logical_staged_bytes','independent_new_staged_payload_bytes')}))

if __name__=='__main__':main()
