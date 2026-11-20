"""Assemble actual four-final deployment inputs; never fills missing models."""
from pathlib import Path
import argparse
import json
import tarfile
from .bind_final import expected_bindings
from .design import specification
from .ledger import read, durable_new
from .models import sha

ROOT = Path(__file__).resolve().parents[2]
MODELS = ('24_7101','96_7101','24_7102','96_7102')


def asset(root, path):
    path = Path(path)
    return dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=sha(path))


def assemble(target, metadata):
    target=Path(target).resolve();target.relative_to(ROOT)
    if set(metadata)!=set(MODELS):
        raise ValueError('Four actual final directories required; missing models cannot be staged')
    # Read all metadata before creating a destination or touching any provider.
    original={}
    for model in MODELS:
        folder=Path(metadata[model]).resolve();folder.relative_to(ROOT)
        original[model]={name:(folder/name).read_bytes() for name in
            ('MODEL_MANIFEST.json','CHECKPOINT_PROVIDER_REF.json','FINAL_COMMITTED.json','RUN.json','TERMINAL.json')}
    source=ROOT/'.runtime/formal_eval_20261024/source_only002.tar'
    if sha(source)!='8c68cdb58498319820f0533977321d1f44f68a6a68141ab16384e29ee8387694':
        raise ValueError('Verified source-only packet differs')
    formal_packet=ROOT/'reports/pusht_vm_loss_recovery_20261024/package001/SOURCE_PACKET.tar'
    if sha(formal_packet)!='0901cdf02f29143bbcf0b7859800f918880e65c91c6b6244bc02a726fba0a209':
        raise ValueError('Original frozen training packet differs')
    with tarfile.open(formal_packet) as archive:
        formal={name:archive.extractfile('formal/'+name).read() for name in
            ('FORMAL_EXECUTION_CONTRACT.json','manifest.json','data_manifest.json',
             'model_assets/config.json','evidence/BACKBONE_PROVIDER_REF.json')}
    training=json.loads(formal['FORMAL_EXECUTION_CONTRACT.json'])
    target.mkdir(parents=True,exist_ok=False)
    with tarfile.open(source) as archive:
        for member in archive.getmembers():
            path=(target/member.name).resolve();path.relative_to(target)
            if not member.isfile() or '\\' in member.name:
                raise ValueError('Only regular source packet members allowed')
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as out:out.write(archive.extractfile(member).read())
    # Prospective deployment only: the original source-only archive and previous
    # assembled deployments remain immutable. Bind these overlays in CONFIG.
    overlays = {
        'research/pusht_formal_eval_20261024/bootstrap.py': ROOT/'research/pusht_formal_eval_20261024/bootstrap.py',
        'research/pusht_formal_eval_20261024/range_inputs.py': ROOT/'research/pusht_formal_eval_20261024/range_inputs.py',
        'research/b1_range_restore_20261024.py': ROOT/'research/b1_range_restore_20261024.py',
        'eval_io_common.py': ROOT/'reports/branch1_fresh120_prepare_20261023/io_common.py',
    }
    for name, origin in overlays.items():
        path=target/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(origin.read_bytes())
    def put(name, raw):
        path=target/name;path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as out:out.write(raw)
        return asset(target,path)
    def document(name, value):
        return put(name,(json.dumps(value,indent=2)+'\n').encode())
    training_asset=put('inputs/TRAINING.json',formal['FORMAL_EXECUTION_CONTRACT.json'])
    shared=dict(data_manifest=put('shared/data_manifest.json',formal['data_manifest.json']),
                config=put('shared/config.json',formal['model_assets/config.json']))
    backbone=json.loads(formal['evidence/BACKBONE_PROVIDER_REF.json'])['provider_receipt']
    shared['backbone']=dict(path='shared/resnet18-f37072fd.pth',bytes=backbone['bytes'],sha256=backbone['sha256'])
    runtime=json.loads(formal['manifest.json'])['runtime']
    runtime_asset=document('inputs/RUNTIME.json',dict(runtime={k:runtime[k] for k in ('provider','access_exchange')}))
    # Verify actual transport/module bytes before binding their runtime paths.
    provider=runtime['provider'];boundary=runtime['access_exchange']
    for path,digest in [(provider['transport_asset'],provider['transport_sha256']),
                        (provider['namespace_asset'],provider['namespace_sha256'])]+[
                        (boundary['module_directory']+'/'+n,h) for n,h in boundary['source_sha256'].items()]:
        if sha(target/path)!=digest:raise ValueError('Original runtime asset differs')
    inputs={};bindings={};manifests={}
    for model in MODELS:
        folder=target/'inputs/models'/model
        for name,raw in original[model].items():put('inputs/models/'+model+'/'+name,raw)
        inputs[model]=dict(model_manifest=asset(target,folder/'MODEL_MANIFEST.json'),
                           model_provider_ref=asset(target,folder/'CHECKPOINT_PROVIDER_REF.json'))
        bindings[model]=expected_bindings(folder,'models/'+model,shared,training,model)
        manifests[model]=read(folder/'MODEL_MANIFEST.json')
        assert not (target/'models'/model).exists()
    contract=specification();contract.update(status='FROZEN_MODEL_INPUTS_BOUND',model_bindings=manifests,
        runtime_qualification='REQUIRED_BEFORE_FIRST_FORMAL_EPISODE')
    contract.pop('unresolved_before_freeze')
    contract_asset=document('inputs/EVALUATION.json',contract)
    qualification=put('inputs/QUALIFICATION.json',(ROOT/'plans/pusht_formal_eval_20261024/QUALIFICATION_PREFIX_001.json').read_bytes())
    from .qualify import validate_plan
    validate_plan(target,read(target/qualification['path']))
    config=dict(status='FROZEN_EVAL_DEPLOYMENT',output='work',training=training_asset,
        runtime_manifest=runtime_asset,contract=contract_asset,qualification=qualification,
        native_manifest=asset(target,target/'native/MANIFEST.json'),models=bindings,
        source_sha256={p.relative_to(target).as_posix():sha(p) for p in target.rglob('*.py')})
    config_asset=document('CONFIG.json',config)
    native=read(ROOT/'plans/pusht_dataset192_cloud_20261022/HOST_BINDING.json')['job_config']['environment_ref']
    if native['sha256']!='6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378':
        raise ValueError('Original native environment differs')
    plan=dict(status='FROZEN_EVAL_BOOTSTRAP',config=config_asset,model_inputs=inputs,
        training_environment=training['training_environment'],native_environment=native,
        environment_metadata=asset(target,target/'qualification_source/fixture_package/metadata/OLD_NATIVE_ENVIRONMENT.json'),
        environment_archive_metadata=asset(target,target/'qualification_source/NATIVE_ENVIRONMENT_ARCHIVE.json'),
        downloads=[dict(provider=backbone,asset=shared['backbone'])])
    document('BOOTSTRAP_PLAN.json',plan)
    result=dict(status='FOUR_MODEL_DEPLOYMENT_ASSEMBLED_CLOUD_RESTORE_PENDING',
        config_sha256=config_asset['sha256'],evaluation_contract_sha256=contract_asset['sha256'],
        model_ids=list(MODELS),episode_denominator=384,actual_model_loads=0,actual_episodes=0,
        source_only_packet_sha256=sha(source),metadata_staging_separate_from_restore=True)
    durable_new(target/'ASSEMBLED.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--target',required=True)
    parser.add_argument('--model-directories',required=True,help='JSON map of four model IDs to original metadata directories')
    args=parser.parse_args();print(json.dumps(assemble(args.target,read(args.model_directories))))
