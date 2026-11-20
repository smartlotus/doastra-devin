"""Revalidate retained MX inputs, without redownloading data or loading a model."""
import hashlib
import json
from pathlib import Path
import re
import tarfile

from .environment import ARCHIVES, CONTRACT_SHA, sha, read, inside, verify_packet

ROOT = Path(__file__).resolve().parents[2]
PACKET = ROOT / '.runtime/mx_kaggle_20261025/environment004/cold'
PLAN_SHA = '73efde64687000b94206fc8e3622ccc9e9bfdd6eda8ac2e22b80520dbfc8e40f'


def verify_file(path, ref):
    path = Path(path)
    if path.stat().st_size != ref['bytes'] or sha(path) != ref['sha256']:
        raise ValueError('Retained input bytes differ: ' + str(path))
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=ref['bytes'], sha256=ref['sha256'])


def verify_ordered_archive(path, descriptor):
    """Check original ordered part ranges and whole TAR in one streaming pass."""
    whole = hashlib.sha256();offset=0
    with Path(path).open('rb') as stream:
        for index, part in enumerate(descriptor['parts'], 1):
            if (part['index'] != index or part['offset'] != offset
                    or type(part['bytes']) is not int or part['bytes'] <= 0):
                raise ValueError('Original ordered archive ranges differ')
            digest=hashlib.sha256();remaining=part['bytes']
            while remaining:
                block=stream.read(min(8*1024**2, remaining))
                if not block:raise ValueError('Truncated original archive')
                remaining-=len(block);digest.update(block);whole.update(block)
            if digest.hexdigest()!=part['sha256']:
                raise ValueError('Original archive part hash differs')
            offset+=part['bytes']
        if stream.read(1):raise ValueError('Unexpected original archive tail')
    if offset!=descriptor['artifact']['bytes'] or whole.hexdigest()!=descriptor['artifact']['sha256']:
        raise ValueError('Original whole archive hash differs')
    return dict(parts=len(descriptor['parts']),bytes=offset,sha256=whole.hexdigest())


def lock_rows(text):
    rows={}
    for line in text.splitlines():
        match=re.match(r'^([A-Za-z0-9_.-]+)==([^ ]+)\s+--hash=sha256:[0-9a-f]{64}$',line)
        if not match:raise ValueError('Expected original single-line hashed lock')
        name=match[1].lower().replace('_','-')
        if name in rows:raise ValueError('Duplicate original lock pin')
        rows[name]=match[2]
    return rows


def audit():
    native_metadata, archive_metadata=verify_packet(PACKET,PLAN_SHA)
    contract=read(PACKET/'MX_CONTRACT.json')
    provider=read(inside(PACKET,contract['data_provider']['path']))
    data_root=ROOT/'.runtime/pi0_data_restore_20261025_001'
    descriptor_path=data_root/'descriptor.json'
    descriptor_record=verify_file(descriptor_path,provider['descriptor'])
    descriptor=read(descriptor_path)
    if any(descriptor[k]!=provider[k] for k in ('transport_schema','artifact','parts')):
        raise ValueError('Retained descriptor differs from original MX publication')
    data_proof=verify_ordered_archive(data_root/'dataset.tar',descriptor)
    print('Original dataset: all 41 ranges and full archive verified',flush=True)
    sources=dict(dataset=dict(path=(data_root/'dataset.tar').relative_to(ROOT).as_posix(),**data_proof),
                 descriptor=descriptor_record)
    model_root=ROOT/'.runtime/kaggle_adapter_20261024/act_time_packet_bound024/inputs/model'
    model_provider=read(inside(PACKET,contract['initial_model']['provider']['path']))
    sources['checkpoint']=verify_file(model_root/model_provider['checkpoint_member'],contract['initial_model']['checkpoint'])
    sources['backbone']=verify_file(model_root/'resnet18-f37072fd.pth',contract['initial_model']['backbone'])
    for key,name in [('receipt','FINAL_COMMITTED.json'),('manifest','MODEL_MANIFEST.json'),('provider','CHECKPOINT_PROVIDER_REF.json')]:
        verify_file(model_root/name,contract['initial_model'][key])
    print('Original final5000 capsule and backbone verified; no model load',flush=True)
    training=ROOT/'.runtime/kaggle_adapter_20261024/environment_upload001/environment.tar'
    native=ROOT/'.runtime/mx_kaggle_20261025/native001/native.tar'
    sources['training_environment']=verify_file(training,ARCHIVES['training'])
    sources['native_environment']=verify_file(native,ARCHIVES['native'])
    with tarfile.open(training) as archive:
        training_lock=lock_rows(archive.extractfile('linux_requirements.lock').read().decode())
    with tarfile.open(native) as archive:
        members=archive.getmembers()
        if len({m.name for m in members})!=len(members) or any(not m.isfile() for m in members):
            raise ValueError('Duplicate or nonregular native member')
        manifest_bytes=archive.extractfile('manifest.json').read()
        if hashlib.sha256(manifest_bytes).hexdigest()!=archive_metadata['manifest_sha256']:
            raise ValueError('Original native manifest hash differs')
        manifest=json.loads(manifest_bytes)
        if {m.name for m in members}!={r['path'] for r in manifest['assets']}|{'manifest.json'}:
            raise ValueError('Original native inventory differs')
        for row in manifest['assets']:
            raw=archive.extractfile(row['path']).read()
            if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:
                raise ValueError('Original native wheel or lock differs')
        native_lock=lock_rows(archive.extractfile('requirements.lock').read().decode())
    conflicts={k:[training_lock[k],native_lock[k]] for k in training_lock.keys()&native_lock.keys()
               if training_lock[k]!=native_lock[k]}
    if conflicts!={'fsspec':['2026.2.0','2026.9.0']}:
        raise ValueError('Unexpected joint environment lock conflict')
    print('Both original environment archives and native member hashes verified',flush=True)
    return dict(status='MX_ORIGINAL_LOCAL_INPUTS_FULL_BYTES_VERIFIED_NOT_RUNTIME_QUALIFIED',
        contract_sha256=CONTRACT_SHA,environment_plan_sha256=PLAN_SHA,sources=sources,
        native_assets=len(manifest['assets']),lock_conflicts=conflicts,
        new_native_packages={k:v for k,v in native_lock.items() if k not in training_lock},
        source_python=native_metadata['python'],dataset_redownloaded=False,checkpoint_redownloaded=False,
        fresh_dataset_provider_GETs=0,model_loads=0,optimizer_updates=0,native_calls=0,
        formal_execution_admitted=False,provider_persistence_on_kaggle_verified=False)


if __name__=='__main__':
    destination=ROOT/'reports/mx_kaggle_20261025/INPUT_REUSE_001.json'
    if destination.exists():raise SystemExit('Existing input audit; do not overwrite')
    result=audit()
    with destination.open('x',encoding='utf8') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(result['status'])
