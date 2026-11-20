"""Seal an assembled four-final evaluation packet; no provider or model calls."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from .assemble import ROOT, MODELS
from .bind_final import expected_bindings
from .design import specification
from .ledger import read, durable_new
from .models import sha
from .run_worker import asset
from .qualify import validate_plan
from .restore_environment import TRAINING_SHA, NATIVE_SHA


def validate_downloads(root, downloads, backbone):
    if len(downloads)!=1 or downloads[0]['asset']!=backbone:
        raise ValueError('Only the pinned backbone download is expected')
    row=downloads[0];path=(root/row['asset']['path']).resolve();path.relative_to(root)
    if path.exists():raise FileExistsError('Fresh download target required')
    if any(row['provider'][k]!=backbone[k] for k in ('bytes','sha256')):
        raise ValueError('Pinned backbone download differs')


def validate_environments(plan, archive_metadata):
    for key,digest,size in (('training_environment',TRAINING_SHA,4531578880),
                            ('native_environment',NATIVE_SHA,34088960)):
        if plan[key]['sha256']!=digest or plan[key]['bytes']!=size:
            raise ValueError('Original environment reference differs')
    if archive_metadata['sha256']!=NATIVE_SHA:
        raise ValueError('Original native environment metadata differs')


def validate_inputs(root):
    root = Path(root).resolve()
    assembled = read(root/'ASSEMBLED.json')
    plan = read(root/'BOOTSTRAP_PLAN.json')
    if (assembled.get('status') != 'FOUR_MODEL_DEPLOYMENT_ASSEMBLED_CLOUD_RESTORE_PENDING'
            or plan.get('status') != 'FROZEN_EVAL_BOOTSTRAP'):
        raise ValueError('Actual four-final assembly required')
    config = read(asset(root, plan['config']))
    if config.get('status') != 'FROZEN_EVAL_DEPLOYMENT' or set(config['models']) != set(MODELS):
        raise ValueError('Four frozen model bindings required')
    if set(plan['model_inputs']) != set(MODELS):
        raise ValueError('Four original metadata inputs required')
    paths = {k:asset(root, config[k]) for k in
             ('training','runtime_manifest','contract','qualification','native_manifest')}
    training, contract = read(paths['training']), read(paths['contract'])
    for key, value in specification().items():
        if key not in ('status','unresolved_before_freeze') and contract.get(key) != value:
            raise ValueError('Registered evaluation scope differs: '+key)
    if contract.get('status') != 'FROZEN_MODEL_INPUTS_BOUND':
        raise ValueError('Bound evaluation contract required')
    if (assembled['config_sha256'] != sha(root/'CONFIG.json')
            or assembled['evaluation_contract_sha256'] != sha(paths['contract'])):
        raise ValueError('Assembly receipt differs')
    for name, digest in config['source_sha256'].items():
        path=(root/name).resolve();path.relative_to(root)
        if sha(path) != digest:raise ValueError('Frozen executable source differs')
    actual_sources={p.relative_to(root).as_posix() for p in root.rglob('*.py')}
    if set(config['source_sha256']) != actual_sources:
        raise ValueError('Unbound executable source in deployment')
    validate_plan(root, read(paths['qualification']))
    for key in ('environment_metadata','environment_archive_metadata'):
        asset(root,plan[key])
    validate_environments(plan,read(asset(root,plan['environment_archive_metadata'])))
    if plan['training_environment'] != training['training_environment']:
        raise ValueError('Original training environment differs')
    for model in MODELS:
        inputs=plan['model_inputs'][model];bindings=config['models'][model]
        folder=asset(root,inputs['model_manifest']).parent
        asset(root,inputs['model_provider_ref'])
        shared={k:bindings[k] for k in ('data_manifest','config','backbone')}
        asset(root,shared['data_manifest']);asset(root,shared['config'])
        expected=expected_bindings(folder,'models/'+model,shared,training,model)
        if expected != bindings or read(folder/'MODEL_MANIFEST.json') != contract['model_bindings'][model]:
            raise ValueError('Original model metadata and restore binding differ')
        if (root/'models'/model).exists():raise ValueError('Fresh cloud restore destination required')
        validate_downloads(root,plan['downloads'],shared['backbone'])
    return config, paths


def snapshot(root):
    root=Path(root).resolve();files={}
    for path in sorted(root.rglob('*')):
        name=path.relative_to(root).as_posix()
        if path.is_symlink():raise ValueError('Source symlink refused')
        if path.is_dir():continue
        if (path.relative_to(root).parts[0] in ('private','.private','work','models')
                or '__pycache__' in path.parts or path.suffix in ('.pyc','.pending')):
            raise ValueError('Runtime state cannot enter a source packet')
        data=path.read_bytes()
        files[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    if not files or sum(v['bytes'] for v in files.values())>32*1024**2:
        raise ValueError('Source packet exceeds qualified bootstrap bound')
    return files


def archive_checked(root, inventory, archive, cold):
    root,archive,cold=Path(root),Path(archive),Path(cold)
    if snapshot(root)!=inventory:raise ValueError('Source changed after admission')
    with tarfile.open(archive,'x',format=tarfile.USTAR_FORMAT) as tf:
        for name,row in inventory.items():
            data=(root/name).read_bytes()
            if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise ValueError('Source changed during packing')
            member=tarfile.TarInfo(name);member.size=len(data);member.mode=0o644
            tf.addfile(member,io.BytesIO(data))
    if archive.stat().st_size>32*1024**2:raise ValueError('Archive exceeds bootstrap bound')
    cold.mkdir(exist_ok=False)
    with tarfile.open(archive) as tf:
        members=tf.getmembers()
        if len(members)!=len(inventory) or {m.name for m in members}!=set(inventory):
            raise ValueError('Packed membership differs')
        for member in members:
            target=(cold/member.name).resolve();target.relative_to(cold.resolve())
            if not member.isfile():raise ValueError('Only regular packet members allowed')
            data=tf.extractfile(member).read();row=inventory[member.name]
            if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise ValueError('Packed bytes differ')
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as stream:stream.write(data)
    if snapshot(cold)!=inventory or snapshot(root)!=inventory:
        raise ValueError('Cold packet or original source changed')


def prepare(source, destination):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    source.relative_to(ROOT);destination.relative_to(ROOT)
    if source==destination or source in destination.parents or destination in source.parents:
        raise ValueError('Separate source and output directories required')
    config,paths=validate_inputs(source);inventory=snapshot(source)
    destination.mkdir(parents=True,exist_ok=False)
    archive=destination/'SOURCE_PACKET.tar';cold=destination/'cold'
    archive_checked(source,inventory,archive,cold)
    validate_inputs(cold)
    modules=('bootstrap','outer_launcher','job_launcher','cloud_job','run_worker','qualify','restore_model')
    code='import sys,importlib;sys.path.insert(0,sys.argv[1]);[importlib.import_module("research.pusht_formal_eval_20261024."+n) for n in '+repr(modules)+'];print("COLD_IMPORT_PASS")'
    check=subprocess.run([sys.executable,'-I','-B','-c',code,str(cold)],cwd=cold,capture_output=True,text=True)
    if check.returncode:raise RuntimeError('Cold evaluation imports failed: '+check.stderr[-2000:])
    durable_new(destination/'SOURCE_INDEX.json',inventory)
    result=dict(status='EVAL_PACKET_FROZEN_HOST_ADMISSION_REQUIRED',source_packet_sha256=sha(archive),
        source_packet_bytes=archive.stat().st_size,evaluation_contract_sha256=sha(paths['contract']),
        config_sha256=sha(source/'CONFIG.json'),bootstrap_plan_sha256=sha(source/'BOOTSTRAP_PLAN.json'),
        member_count=len(inventory),cold_imports=list(modules),actual_model_loads=0,actual_episodes=0,
        cloud_restore_and_native_qualification='PENDING',episode_denominator=384)
    durable_new(destination/'PREPARED.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);parser.add_argument('--destination',required=True)
    args=parser.parse_args();print(json.dumps(prepare(args.source,args.destination)))
