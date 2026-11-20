"""Explicit mounted-byte transport revision; no Drive GET or scientific calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from .environment import CONTRACT_SHA, inside, read, sha, verify_packet

SCHEMA='mx.mounted-original-inputs.v1'
STATUS='MX_MOUNTED_ORIGINAL_BYTES_VERIFIED'
_BOUND=None


def bind(package, expected_plan_sha):
    """Caller supplies the frozen plan; a receipt cannot establish this trust."""
    global _BOUND
    package=Path(package).resolve()
    verify_packet(package,expected_plan_sha)
    plan=read(package/'MX_ENVIRONMENT.json')
    if (plan.get('mounted_transport_revision',{}).get('schema')!=SCHEMA
            or sha(Path(__file__))!=plan['files']['research/mx_kaggle_20261025/mounted_inputs.py']['sha256']):
        raise ValueError('Explicit frozen mounted transport source required')
    binding=(package,expected_plan_sha)
    if _BOUND is not None and _BOUND!=binding:
        raise ValueError('One input package binding per process')
    _BOUND=binding
    return package


def checked(path, ref):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:
        raise ValueError('Mounted input bytes differ: '+str(path))
    return path


def ranges(archive, descriptor):
    """Verify all original ordered ranges and whole bytes, with no network."""
    whole=hashlib.sha256();offset=0
    with Path(archive).open('rb') as stream:
        for index,part in enumerate(descriptor['parts'],1):
            if (type(part['index']) is not int or part['index']!=index or part['offset']!=offset
                    or type(part['bytes']) is not int or part['bytes']<=0):
                raise ValueError('Original ordered range differs')
            digest=hashlib.sha256();remaining=part['bytes']
            while remaining:
                block=stream.read(min(8*1024**2,remaining))
                if not block:raise ValueError('Truncated original archive')
                remaining-=len(block);digest.update(block);whole.update(block)
            if digest.hexdigest()!=part['sha256']:raise ValueError('Original range bytes differ')
            offset+=part['bytes']
        if stream.read(1):raise ValueError('Extra archive tail')
    if offset!=descriptor['artifact']['bytes'] or whole.hexdigest()!=descriptor['artifact']['sha256']:
        raise ValueError('Original archive bytes differ')
    return dict(bytes=offset,sha256=whole.hexdigest(),parts=len(descriptor['parts']))


def metadata(package):
    from research.act_time_mix_20261021.formal_v1.cloud_inputs import metadata_ready
    contract=read(package/'MX_CONTRACT.json')
    return contract,metadata_ready(package,contract,read(package/'INPUT_DOWNLOADS.json'))


def verified_proof(provider, proof):
    """Only the explicitly bound process can admit a mounted proof."""
    if _BOUND is None:raise ValueError('Caller must bind the frozen mounted plan first')
    package,plan_sha=_BOUND
    contract,meta=metadata(package)
    if meta['provider']!=provider:raise ValueError('Provider differs from bound original metadata')
    if (proof.get('schema')!=SCHEMA or proof.get('status')!=STATUS
            or proof.get('fresh_provider_GETs')!=0 or proof.get('contract_sha256')!=CONTRACT_SHA
            or proof.get('environment_plan_sha256')!=plan_sha
            or proof.get('adapter_sha256')!=sha(Path(__file__))
            or proof.get('materialized_package')!=str(package)
            or proof.get('provider')!=provider
            or proof.get('publication_proof')!=contract['data_publication_proof']):
        raise ValueError('Mounted proof binding differs; no legacy fallback')
    descriptor=read(checked(proof['descriptor_path'],provider['descriptor']))
    if any(descriptor[k]!=provider[k] for k in ('transport_schema','artifact','parts')):
        raise ValueError('Original descriptor differs')
    actual=ranges(proof['archive_path'],descriptor)
    if actual!=proof['archive_readback']:raise ValueError('Mounted archive readback differs')
    # ready() independently verifies every materialized array, model and statistic.
    return actual


def retain(source, target, ref):
    """Hard-link immutable local inputs; copy when mounted on another filesystem."""
    source=checked(source,ref);target=Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        checked(target,ref);return
    try:os.link(source,target)
    except OSError:
        with source.open('rb') as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,8*1024**2)
    checked(target,ref)


def materialize(package,expected_plan_sha,archive,descriptor_path,data_tree,checkpoint,backbone):
    package=bind(package,expected_plan_sha)
    from research.pusht_act_pool_20261021.portable_unit.manifest import atomic, verify
    from research.act_time_mix_20261021.formal_v1 import inputs
    contract,meta=metadata(package);provider=meta['provider']
    # Durable intent forbids repeating a partial materialization in the same package.
    atomic(package/'MX_MOUNTED_INTENT.json',dict(schema=SCHEMA,expected_plan_sha=expected_plan_sha,
        fresh_provider_GETs=0,automatic_retry=False))
    descriptor=read(checked(descriptor_path,provider['descriptor']))
    if any(descriptor[k]!=provider[k] for k in ('transport_schema','artifact','parts')):
        raise ValueError('Mounted descriptor differs')
    result=ranges(archive,descriptor)
    tree=Path(data_tree).resolve();manifest_path=checked(tree/'manifest.json',contract['data'])
    manifest=verify(tree)
    target=inside(package,contract['data']['path']).parent
    retain(manifest_path,target/'manifest.json',contract['data'])
    for row in manifest['assets']:
        retain(inside(tree,row['relative_path']),inside(target,row['relative_path']),
            dict(bytes=row['size_bytes'],sha256=row['sha256']))
    for key,source in [('checkpoint',checkpoint),('backbone',backbone)]:
        ref=contract['initial_model'][key];retain(source,inside(package,ref['path']),ref)
    proof=dict(schema=SCHEMA,status=STATUS,provider=provider,contract_sha256=CONTRACT_SHA,
        environment_plan_sha256=expected_plan_sha,adapter_sha256=sha(Path(__file__)),
        materialized_package=str(package),descriptor_path=str(Path(descriptor_path).resolve()),
        archive_path=str(Path(archive).resolve()),archive_readback=result,
        publication_proof=contract['data_publication_proof'],fresh_provider_GETs=0,
        current_transport='LOCAL_OR_PROVIDER_MOUNTED_ORIGINAL_BYTES',formal_execution_admitted=False)
    atomic(package/'MX_DATA_RESTORE_RECEIPT.json',proof)
    dataset,manifest,batch=inputs.ready(package,contract)
    from research.act_time_mix_20261021.formal_v1 import train,prefix,native,job
    for module in (train,prefix,native,job):
        if module.ready is not inputs.ready:raise ValueError('Scientific reader import differs')
    result=dict(status='MX_MOUNTED_INPUTS_READY_NO_MODEL_OR_NATIVE_EXECUTION',
        environment_plan_sha256=expected_plan_sha,contract_sha256=CONTRACT_SHA,
        data_contract_id=manifest['contract_id'],assets=len(manifest['assets']),
        episodes=len(dataset.rows),first_batch=batch,transport_proof_sha256=sha(package/'MX_DATA_RESTORE_RECEIPT.json'),
        fresh_provider_GETs=0,model_loads=0,optimizer_updates=0,native_calls=0,formal_execution_admitted=False)
    atomic(package/'MX_MOUNTED_READY.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--packet',required=True);p.add_argument('--plan-sha',required=True)
    for name in ('archive','descriptor','data-tree','checkpoint','backbone'):p.add_argument('--'+name,required=True)
    a=p.parse_args()
    print(json.dumps(materialize(a.packet,a.plan_sha,a.archive,a.descriptor,a.data_tree,a.checkpoint,a.backbone),indent=2))


if __name__=='__main__':
    # -m creates __main__; the scientific reader imports the canonical module.
    # Bind and verify through that one module, never two independent contexts.
    from research.mx_kaggle_20261025.mounted_inputs import main as canonical_main
    canonical_main()
