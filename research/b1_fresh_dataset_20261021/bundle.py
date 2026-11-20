"""Finish a fresh120 portable packet; no allocation, budget admission, model, or training."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from fresh import read,sha,digest,inside,training_modules


def finish(root,snapshot,runtime_path,plan_path,archive,*,allow_fixture=False):
    root,snapshot,runtime_path,plan_path,archive=map(lambda p:Path(p).resolve(),
        (root,snapshot,runtime_path,plan_path,archive))
    if (root/'manifest.json').exists() or archive.exists():
        raise FileExistsError('Immutable packet/transport archive already exists')
    plan=read(plan_path);data=read(root/'cubeplace_contract.json')
    admission=read(root/'ADMISSION.json')
    fixture=any(value.get('fixture_only',False) for value in
        (plan,data,admission,read(root/'SOURCE_ADMISSION.json'),read(runtime_path)))
    if fixture and not allow_fixture:
        raise ValueError('Synthetic fixture cannot be exported as scientific training input')
    if (plan.get('status')!='FROZEN_FRESH120_BUNDLE' or
        data.get('source_profile')!='FRESH_SAME_CLOUD120_MAX133' or
        sha(root/'cubeplace_contract.json')!=plan['dataset_contract_sha256'] or
        sha(runtime_path)!=plan['runtime_implementation_sha256']):
        raise ValueError('Exact fresh dataset/runtime bundle plan required')
    adapter,atomic,backend_digest=training_modules(snapshot)
    adapter.metadata(data,formal=True);adapter.verify(root,data,formal=True)
    if admission['status']!='PASS_FRESH120_SOURCE_AND_PORTABLE_VIEW_NOT_GPU_QUALIFIED' or admission['train']!=120:
        raise ValueError('Actual fresh120 source and legal view admission required')
    actual={p.relative_to(snapshot).as_posix():sha(p) for package in ('cubeplace_unit','portable_unit')
            for p in sorted((snapshot/package).glob('*.py'))}
    if actual!=plan['training_source_sha256']:
        raise ValueError('Frozen training implementation changed before bundle assembly')
    if plan['experiment']!=data['experiment']:
        raise ValueError('Dataset and bundle optimizer/split registration differ')
    # A copy of the exact new registration travels with the data. It is not a
    # substitute for actual model, GPU, budget or evaluation admission.
    shutil.copyfile(plan_path,root/'BUNDLE_PLAN.json')
    for package in ('cubeplace_unit','portable_unit'):
        destination=root/package;destination.mkdir()
        for source in sorted((snapshot/package).glob('*.py')):
            shutil.copyfile(source,destination/source.name)
    runtime=read(runtime_path);shutil.copyfile(runtime_path,root/'lerobot_source_hashes.json')
    from cubeplace_unit.export import VERSIONS
    maximum=plan['max_packet_bytes']
    if type(maximum)is not int or not 0<maximum<=2*1024**3:
        raise ValueError('Explicit <=2GiB input packet bound required')
    size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    if size>maximum or shutil.disk_usage(root).free<size+512*1024**2:
        raise ValueError('Packet or temporary archive storage reserve exceeded')
    budget=dict(min_free_bytes=8*1024**3,checkpoint_reserve_bytes=512*1024**2,
        max_output_bytes=14*1024**3,max_wall_seconds_per_model=2400,checkpoint_every_updates=1000,
        max_cloud_lag_seconds=180,max_interval_seconds=300,max_cu=None,
        cu_available_observed=None,cu_per_hour_observed=None,seconds_per_update_observed=None,
        prep_io_qualification_hours=None)
    outer=dict(schema='doastra.round2.portable.v1',
        status='FIXTURE_ONLY_NOT_LAUNCHABLE' if fixture else 'DATA_READY_BUDGET_NOT_YET_FROZEN',
        fixture_only=fixture,
        line_id='branch1_cubeplace',cubeplace_contract='cubeplace_contract.json',
        source_admission='SOURCE_ADMISSION.json',
        runtime=dict(versions=VERSIONS,lerobot_source_hashes=runtime),
        qualification=dict(seed=886102,max_seconds=300,max_updates=200,required_optimizer_calls=3,
                           run_name=plan['qualification_run_name']),
        budget=budget,assets=[dict(relative_path=p.relative_to(root).as_posix(),
            size_bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(root.rglob('*')) if p.is_file()])
    outer['contract_id']=backend_digest(outer);atomic(root/'manifest.json',outer)
    # Execute the actual training reader in a new process. No CUDA qualification,
    # model construction, environment installation, or budget freeze happens.
    code=('import sys,json\nfrom pathlib import Path\n'
          'root=Path(sys.argv[1]);sys.path.insert(0,str(root))\n'
          'from cubeplace_unit.worker import load_inputs\n'
          'o,c=load_inputs(root,formal=True)\n'
          'print(json.dumps(dict(status="PASS_ACTUAL_FIXED_WORKER_INPUT_READER",'
          'outer_contract_id=o["contract_id"],data_contract_id=c["contract_id"],'
          'model_updates=0,CUDA_qualification=False,budget_frozen=False)))\n')
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(root)],
        capture_output=True,text=True,timeout=120)
    if result.returncode:
        raise RuntimeError('Actual worker input reader rejected packet: '+result.stderr[-1500:])
    verified=json.loads(result.stdout)
    if verified['data_contract_id']!=data['contract_id'] or verified['outer_contract_id']!=outer['contract_id']:
        raise ValueError('Independent worker reader returned a different packet identity')
    archive.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'x:gz',compresslevel=1) as tar:
        for path in sorted(root.rglob('*')):
            if path.is_file():tar.add(path,arcname=path.relative_to(root).as_posix(),recursive=False)
    if archive.stat().st_size>maximum:
        raise ValueError('Transport archive exceeds frozen input packet cap')
    return dict(status='SYNTHETIC_READER_FIXTURE_ONLY_NOT_LAUNCHABLE' if fixture else
        'FRESH120_INPUT_PACKET_READER_PASS_NOT_GPU_OR_BUDGET_QUALIFIED',
        actual_reader=verified,archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
        packet_bytes=size,input_root=str(root),archive=str(archive),model_updates=0,
        qualification_not_run=True,budget_frozen=False,source_profile=data['source_profile'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('root','snapshot','runtime','plan','archive'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    print(json.dumps(finish(args.root,args.snapshot,args.runtime,args.plan,args.archive),indent=2))
