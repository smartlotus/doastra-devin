"""Accepted final segment -> unchanged original serializer, with no legacy gate forgery.

Run in an existing original environment only. Preflight never loads a model.
The export parent supervises one child for <=300s; an attempt is never replayed.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[3]
INPUT=ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001'
CAMPAIGN=ROOT/'.runtime/b1_remaining_kaggle_20261025/formal_batch001'
DEST=ROOT/'.runtime/b1_remaining_kaggle_20261025/paired_evaluation001/dose30_seed886102'
MANIFEST_SHA='ad0994a4a3ef92733a5132fa6a6e35222fe5175e822f55752fa9d8a51c8a43cf'
SERIALIZER_SHA='b6e0c7a7b228ad2d11b09ec42aa87ed4cdb6cad2e4d5b644d72a0181db8a2435'
ITEM=dict(id='dose30_seed886102',dose=30,seed=886102)
FLOOR=3*1024**3
RESERVE=110*1024**2

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def save(path,value):
    with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,indent=2,allow_nan=False)

def validate_final(receipt,binding):
    if (receipt.get('status')!='KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION'
        or receipt.get('tier')!='KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK'
        or receipt.get('provider_artifact_verified') is not True
        or receipt.get('unit',{}).get('model')!=ITEM
        or receipt['unit'].get('end_step')!=10000
        or receipt.get('cumulative_model_step')!=10000
        or binding.get('index')!=10 or binding.get('unit_id')!='dose30_seed886102/step10000'
        or binding.get('sha256')!=receipt.get('archive_sha256')
        or binding.get('original_provider')!=receipt.get('provider')):
        raise ValueError('Exact original accepted final/model/provider binding required')
    return receipt

def preflight():
    if sha(INPUT/'manifest.json')!=MANIFEST_SHA:raise ValueError('Original input manifest changed')
    outer=read(INPUT/'manifest.json');expected=outer['runtime']['versions'];actual={};missing=[]
    for key,value in expected.items():
        try:actual[key]=importlib.metadata.version(key)
        except importlib.metadata.PackageNotFoundError:actual[key]=None
        if actual[key]!=value:missing.append(dict(package=key,expected=value,actual=actual[key]))
    free=shutil.disk_usage(ROOT).free
    return dict(status='PREFLIGHT_PASS' if not missing and free>=FLOOR+RESERVE else 'PREFLIGHT_BLOCKED_NO_MODEL_LOAD',
        python=sys.version,executable=sys.executable,expected_packages=expected,actual_packages=actual,
        mismatches=missing,disk_free=free,disk_floor=FLOOR,output_reserve=RESERVE,
        disk_pass=free>=FLOOR+RESERVE,model_loads=0,model_constructions=0,forward_calls=0,
        native_calls=0,provider_calls=0,installed=False)

def verify_sources():
    outer=read(INPUT/'manifest.json');sources={}
    if sha(INPUT/'manifest.json')!=MANIFEST_SHA:raise ValueError('Frozen manifest changed')
    for asset in outer['assets']:
        name=asset['relative_path']
        if name.endswith('.py') or name=='cubeplace_contract.json':
            path=(INPUT/name).resolve();path.relative_to(INPUT.resolve())
            if path.stat().st_size!=asset['size_bytes'] or sha(path)!=asset['sha256']:
                raise ValueError('Frozen source changed: '+name)
            sources[name]=asset['sha256']
    if sources.get('cubeplace_unit/inference_export.py')!=SERIALIZER_SHA:
        raise ValueError('Unknown serializer source')
    return outer,sources

def child(binding_override=None, receipt_override=None, state_override=None):
    counts=dict(torch_load_calls=0,model_constructions=0,forward_calls=0,forward_anchors=0,
                native_calls=0,provider_calls=0,gpu_calls=0)
    save(DEST/'CHILD_ENTERED.json',dict(pid=os.getpid(),no_replay=True))
    try:
        pre=preflight()
        if pre['status']!='PREFLIGHT_PASS':raise ValueError('Environment or disk preflight no longer passes')
        if binding_override is None:
            from research.b1_remaining_kaggle_20261025.archive_retention import binding
            b=binding(10,require_archive=True)
        else:b=binding_override
        receipt_path=Path(receipt_override) if receipt_override else CAMPAIGN/'unit010/export/B1_PREDECESSOR_ACCEPTANCE.json'
        if sha(receipt_path)!=b['source_acceptance_sha256']:raise ValueError('Unknown acceptance source')
        receipt=validate_final(read(receipt_path),b)
        state=Path(state_override) if state_override else receipt_path.with_name('state.pt')
        if state.stat().st_size!=receipt['capsule_bytes'] or sha(state)!=receipt['capsule_sha256']:
            raise ValueError('Full accepted state bytes differ')
        outer,sources=verify_sources();data=read(INPUT/'cubeplace_contract.json')
        sys.path.insert(0,str(INPUT))
        from cubeplace_unit import inference_export as original
        if sha(original.__file__)!=SERIALIZER_SHA:raise ValueError('Ambient serializer differs')
        import torch
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        real_load=torch.load
        def load(*args,**kwargs):
            if counts['torch_load_calls']:raise RuntimeError('Repeated checkpoint load forbidden')
            counts['torch_load_calls']+=1
            return real_load(*args,**kwargs)
        torch.load=load
        real_model=original.vendor_model.model
        def model(*args,**kwargs):
            counts['model_constructions']+=1
            policy=real_model(*args,**kwargs);forward=policy.predict_action_chunk
            def observed(batch):
                counts['forward_calls']+=1
                counts['forward_anchors']+=int(next(iter(batch.values())).shape[0])
                return forward(batch)
            policy.predict_action_chunk=observed
            return policy
        original.vendor_model.model=model
        result=dict(schema='doastra.b1.segment_fixed_final_result_bridge.v1',status='COMPLETE_FIXED_FINAL',
            step=10000,identity=receipt['identity'],sampled_windows=40000,
            original_acceptance_sha256=sha(receipt_path),original_acceptance=str(receipt_path),
            provenance='Original accepted segmented final; no legacy six-model completion receipt')
        record=dict(schema='doastra.b1.segment_checkpoint_source_bridge.v1',step=10000,
            sha256=receipt['capsule_sha256'],bytes=receipt['capsule_bytes'],identity=receipt['identity'],
            original_acceptance_sha256=sha(receipt_path),archive_sha256=receipt['archive_sha256'])
        save(DEST/'SOURCE_BRIDGE.json',dict(binding=b,source_files=sources,result=result,record=record))
        output=original.serialize(INPUT,DEST,ITEM['id'],DEST/'inference',outer,data,result,record,state,receipt_path)
        manifest=read(DEST/'inference/manifest.json')
        if manifest['model_fingerprint']!=receipt['raw_field_fingerprints']['model']:
            raise ValueError('Serialized model fingerprint differs from accepted full state')
        original.verify(DEST/'inference')
        # Full compressed-pack readback against every manifest asset, no unpack/model reload.
        with tarfile.open(output['archive'],'r:gz') as stream:
            members={m.name:m for m in stream.getmembers()}
            expected={a['relative_path']:a for a in manifest['assets']}
            if set(members)!=set(expected)|{'manifest.json'}:raise ValueError('Pack membership differs')
            for name,member in members.items():
                if not member.isfile():raise ValueError('Non-file pack member')
                content=stream.extractfile(member).read()
                target=expected.get(name,dict(size_bytes=(DEST/'inference/manifest.json').stat().st_size,sha256=sha(DEST/'inference/manifest.json')))
                if len(content)!=target['size_bytes'] or hashlib.sha256(content).hexdigest()!=target['sha256']:
                    raise ValueError('Full pack readback differs')
        if shutil.disk_usage(ROOT).free<FLOOR:raise ValueError('Disk floor crossed')
        save(DEST/'BRIDGE_RECEIPT.json',dict(schema='doastra.b1.segment_inference_export_bridge.v1',
            status='ORIGINAL_SERIALIZER_CPU_EXPORT_AND_FULL_PACK_READBACK_PASS',output=output,counts=counts,
            cpu_threads=torch.get_num_threads(),thread_adapter='Original serializer default2 preserved; no setter monkeypatch',
            original_serializer_sha256=SERIALIZER_SHA,source_binding=b,native_evaluated=False,
            scientific_learning_claim=False,legacy_six_model_receipt_created=False))
    except Exception as exc:
        save(DEST/'FAILURE.json',dict(status='EXPORT_FAILED_NO_REPLAY',error=type(exc).__name__+': '+str(exc),counts=counts))
        raise

def launch():
    pre=preflight()
    if pre['status']!='PREFLIGHT_PASS':raise RuntimeError(json.dumps(pre))
    DEST.mkdir(parents=True,exist_ok=False)
    save(DEST/'ATTEMPT.json',dict(preflight=pre,seconds=300,automatic_replay=False))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
    start=time.monotonic()
    with (DEST/'stdout.txt').open('x') as out,(DEST/'stderr.txt').open('x') as err:
        process=subprocess.Popen([sys.executable,'-B','-m',__spec__.name,'child'],cwd=ROOT,env=env,stdout=out,stderr=err)
        timed_out=False
        try:code=process.wait(timeout=max(1,300-(time.monotonic()-start)))
        except subprocess.TimeoutExpired:
            timed_out=True;process.kill();code=process.wait(timeout=10)
    save(DEST/'SUPERVISOR.json',dict(returncode=code,timed_out=timed_out,elapsed_s=time.monotonic()-start,no_replay=True))
    if code or timed_out:raise RuntimeError('Original export failed; preserve attempt, do not retry')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','export','child']);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.action=='preflight':
        value=preflight();print(json.dumps(value,indent=2))
        if a.output:save(a.output,value)
    elif a.action=='export':launch()
    else:child()
