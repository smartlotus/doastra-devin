"""Stage unchanged native assets from the existing qualified source archive."""
from pathlib import Path
import argparse
import shutil
import tarfile
from .ledger import read,file_sha,durable_new

SOURCE_SHA='9ec7766691b9ed586bc717f8a9e7332450b8e49ecccdc62fd9e26bfdabcbdd8b'


def build(root,output):
    root=Path(root).resolve();output=Path(output).resolve();output.relative_to(root)
    source=root/'.runtime/pusht_pool_a160_20261021_v1/saved_timing_revision003.tar'
    if source.stat().st_size!=16926720 or file_sha(source)!=SOURCE_SHA:
        raise ValueError('Original qualified native source differs')
    decision=read(root/'plans/pusht_formal_eval_20261024/QUALIFICATION_PREFIX_001.json')
    output.mkdir(parents=True,exist_ok=False);qualification=output/'qualification_source'
    with tarfile.open(source) as archive:
        for member in archive.getmembers():
            if not member.isfile() or '\\' in member.name:raise ValueError('Unsafe original member')
            target=(qualification/member.name).resolve();target.relative_to(qualification)
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as stream:shutil.copyfileobj(archive.extractfile(member),stream)
    package=qualification/'fixture_package'
    for name,sha in decision['source_contract']['production_assets'].items():
        target=(package/name).resolve();target.relative_to(package)
        if file_sha(target)!=sha:raise ValueError('Original production asset differs: '+name)
    native=output/'native';native.mkdir()
    selected=[package/'pusht_r2/world.py']+sorted((package/'scene').rglob('*'))
    for source_file in selected:
        if not source_file.is_file():continue
        target=native/source_file.relative_to(package);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source_file,target)
    scene=read(root/'plans/pusht_data_extension_20261022/EXECUTION_CONTRACT.json')['native_config']['scene']
    if scene.startswith('/'):scene='scene/'+Path(scene).name
    path=(native/scene).resolve();path.relative_to(native)
    if not path.is_file():raise ValueError('Original scene missing')
    manifest=dict(entry='pusht_r2/world.py',scene=scene,mujoco_version='3.3.7',
        files={p.relative_to(native).as_posix():file_sha(p) for p in native.rglob('*') if p.is_file()})
    durable_new(native/'MANIFEST.json',manifest)
    result=dict(status='ORIGINAL_NATIVE_ASSETS_STAGED_NOT_EXECUTED',source_archive_sha256=SOURCE_SHA,
        native_manifest_sha256=file_sha(native/'MANIFEST.json'),qualification_assets_verified=len(decision['source_contract']['production_assets']),
        files={p.relative_to(output).as_posix():dict(bytes=p.stat().st_size,sha256=file_sha(p)) for p in output.rglob('*') if p.is_file()},
        model_loads=0,native_calls=0,network_requests=0)
    durable_new(output/'STAGING_RECEIPT.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();result=build(args.root,args.output)
    print(result['status'],result['qualification_assets_verified'])
