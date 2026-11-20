"""Materialize six verified inference bindings, not native execution admission."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from research.b1_cloud_eval_20261021.adapter import verify_package, read, sha, digest

ROOT=Path(__file__).resolve().parents[4]
REPORT=ROOT/'reports/b1_remaining_kaggle_20261025/paired_evaluation001'
ENV=ROOT/'.runtime/b1_remaining_20261024/integration003/package/native_source/lab/src/manipulation_lab/env.py'
HISTORICAL_SHA='18d486bc7d78d385c3907ca1c7b1c98561261ed28abbc189eeccbe4446006180'


def historical_package():
    """Extract once from the existing original full archive, with member hashes."""
    receipt=read(REPORT/'historical_inference_acceptance001/DOSE120_SEED886101.json')
    full=ROOT/receipt['source_archive']
    prefix=read(ROOT/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json')
    if sha(full)!=prefix['evidence']['second_archive']['sha256']:
        raise ValueError('Original historical full archive differs')
    with tarfile.open(full) as outer:
        raw=outer.extractfile(receipt['member']).read()
    if len(raw)!=receipt['bytes'] or hashlib.sha256(raw).hexdigest()!=HISTORICAL_SHA:
        raise ValueError('Original inference archive differs')
    target=ROOT/'.runtime/b1_remaining_kaggle_20261025/paired_evaluation001/historical120_materialized001'
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
        manifest=json.load(archive.extractfile('manifest.json'))
        assets={r['relative_path']:r for r in manifest['assets']}
        members=archive.getmembers()
        if len(members)!=len(assets)+1 or {m.name for m in members}!=set(assets)|{'manifest.json'}:
            raise ValueError('Exact historical archive membership required')
        if shutil.disk_usage(ROOT).free<3*1024**3+sum(m.size for m in members):
            raise OSError('Preserve original storage floor')
        target.mkdir(parents=True,exist_ok=True)
        for member in members:
            rel=PurePosixPath(member.name)
            if not member.isfile() or rel.is_absolute() or '..' in rel.parts or '\\' in member.name or ':' in member.name:
                raise ValueError('Unsafe member')
            content=archive.extractfile(member).read();actual=hashlib.sha256(content).hexdigest()
            if member.name!='manifest.json' and (len(content)!=assets[member.name]['size_bytes'] or actual!=assets[member.name]['sha256']):
                raise ValueError('Historical member differs')
            path=target/member.name;path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                if path.is_symlink() or sha(path)!=actual:raise ValueError('Existing materialized member differs')
            else:
                with path.open('xb') as out:out.write(content)
    return target,dict(source_archive=str(full.relative_to(ROOT)),member=receipt['member'],sha256=HISTORICAL_SHA)


def build():
    packages={}
    packages['dose30_seed886101']=(REPORT/'historical_export008/files/b1_export_cpu001/export/inference',
                                 REPORT/'historical_export008/ACCEPTANCE.json')
    packages['dose30_seed886102']=(REPORT/'cpu_dispatch005/files/b1_export_cpu001/export/inference',
                                 REPORT/'cpu_dispatch005/COLLECTION.json')
    for index,model in [(21,'dose120_seed886102'),(32,'dose30_seed886103'),(43,'dose120_seed886103')]:
        folder=REPORT/f'cpu_dispatch006_final{index:03d}'
        packages[model]=(folder/'files/b1_export_cpu001/export/inference',folder/'ACCEPTANCE.json')
    historical,origin=historical_package()
    packages['dose120_seed886101']=(historical,REPORT/'historical_inference_acceptance001/DOSE120_SEED886101.json')
    data=read(ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json')
    expected_models={f'dose{dose}_seed{seed}' for dose in (30,120) for seed in (886101,886102,886103)}
    if set(packages)!=expected_models:raise ValueError('All six original models required')
    result={}
    for model,(path,acceptance) in packages.items():
        m=read(path/'manifest.json');t=read(path/'TRAINING_CONTRACT.json')
        if m['registered_model']['id']!=model or t['data_contract']!=data['contract_id']:
            raise ValueError('Registered model/data differs')
        binding=dict(source_profile='FRESH_SAME_CLOUD120_MAX133',manifest_sha256=sha(path/'manifest.json'),
                     inference_contract_id=m['contract_id'],item=m['registered_model'],
                     data_contract_id=data['contract_id'],outer_input_contract_id=t['outer_contract'],
                     base30_fit_ids=data['data']['fit_ids'],shared_stats_sha256=digest(data['stats']),
                     recipe=read(path/'RECIPE.json'),model_sha256=sha(path/'model.safetensors'))
        verified=verify_package(path,binding,ENV)
        result[model]=dict(package=str(path.relative_to(ROOT)),expected=binding,
                           checkpoint_sha256=t['checkpoint_sha256'],verification=verified,
                           acceptance=str(acceptance.relative_to(ROOT)),acceptance_sha256=sha(acceptance))
    return dict(status='SIX_ORIGINAL_FIXED_FINAL_INFERENCE_BINDINGS_VERIFIED_NOT_LAUNCH_ADMISSION',
                models=result,environment_source=str(ENV.relative_to(ROOT)),environment_sha256=sha(ENV),
                historical_materialization=origin,model_loads=0,native_calls=0,provider_calls=0,
                native_ready=False,remaining=['exposure reconciliation','offline16 per-model provider evidence',
                                            'finite matrix contract','supervised execution and persistence hooks'])


if __name__=='__main__':
    value=build();destination=REPORT/'native_model_inputs001';destination.mkdir(exist_ok=True)
    with (destination/'MODEL_INPUTS.json').open('x') as out:json.dump(value,out,indent=2)
    print(value['status'])
