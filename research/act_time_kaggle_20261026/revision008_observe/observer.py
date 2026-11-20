"""Root-launched read-only observer for the single submitted prospective006."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
PACKET=ROOT/'reports/act_time_kaggle_20261026/revision007_launch/packet002'
HOST=ROOT/'.runtime/act_time_kaggle_20261026/prospective006_host'
GLOBAL=ROOT/'.runtime/act_time_kaggle_20261026/prospective006_claims/ACTTIME-KAGGLE-PROSPECTIVE-QUALIFICATION-20261026-001.json'
REF='lotus30/acttime-prospective006'
NONCE='32ba58e3b60f4e1497b089c26ff29db6'
NOTEBOOK_SHA='d04c23ab9fcfa10b294d08d77701837b9835438e8165dc49306c375becf8682f'
OUTPUTS=('ACTTIME_BOOTSTRAP007_RESULT.json','ACTTIME_PROSPECTIVE006_RESULT.json')
TERMINAL={'COMPLETE','ERROR','CANCELLED','CANCEL_ACKNOWLEDGED'}
def read(path):return json.loads(Path(path).read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n')
def binding():
    frozen=read(PACKET/'FROZEN.json');intent=read(PACKET/'lifecycle/INTENT.json')
    submission=read(PACKET/'lifecycle/SUBMISSION.json');config=Path(frozen['packet006'])/'CONFIG.json'
    cfg=read(config)
    if (submission!={'kernel_id':140913225,'version':1,'ref':REF} or cfg['nonce']!=NONCE
        or frozen['nonce']!=NONCE or sha(PACKET/'notebook.ipynb')!=NOTEBOOK_SHA
        or frozen['notebook_sha256']!=NOTEBOOK_SHA or intent['notebook_sha256']!=NOTEBOOK_SHA
        or intent['budget_seconds']!=43200 or sha(config)!=frozen['config_sha256']):
        raise ValueError('Exact submitted packet identity differs')
    return dict(submission=submission,nonce=NONCE,notebook_sha256=NOTEBOOK_SHA,
                config_sha256=frozen['config_sha256'],dataset_refs=frozen['dataset_refs'])
def source_verified(value,bound):
    from research.b1_exposure_screen_20261025.provider_readback import code_identity
    meta=value['metadata'];submission=bound['submission']
    if (meta.get('id')!=submission['kernel_id'] or meta.get('currentVersionNumber')!=submission['version']
        or meta.get('ref','').removeprefix('/code/')!=submission['ref'] or meta.get('isPrivate') is not True
        or not meta.get('enableGpu') or meta.get('enableTpu',False)):
        raise ValueError('Actual provider identity differs')
    if code_identity(json.loads(value['blob']['source']))!=code_identity(read(PACKET/'notebook.ipynb')):
        raise ValueError('Provider AST differs; nonce not established')
    return dict(kernel_id=meta['id'],version=meta['currentVersionNumber'],ref=submission['ref'],
                notebook_sha256=bound['notebook_sha256'],nonce=bound['nonce'],source_ast_verified=True)
def stop_host(proof,bound,host=HOST,global_path=GLOBAL):
    host=Path(host).resolve()
    if host!=HOST.absolute() or not host.is_dir():raise ValueError('Exact non-redirected host path required')
    host.relative_to((ROOT/'.runtime/act_time_kaggle_20261026').resolve())
    claim=read(host/'CLAIM.json');global_claim=read(global_path)
    if (proof.get('provider_status') not in TERMINAL or proof.get('source_ast_verified') is not True
        or proof.get('nonce')!=NONCE or proof.get('kernel_id')!=bound['submission']['kernel_id']
        or proof.get('version')!=1 or proof.get('notebook_sha256')!=NOTEBOOK_SHA
        or claim.get('nonce')!=NONCE or global_claim.get('nonce')!=NONCE
        or global_claim.get('config_sha256')!=bound['config_sha256']
        or Path(global_claim.get('private','')).resolve()!=host):raise ValueError('Terminal/host claim mismatch')
    target=host/'STOP'
    if target.exists():return 'EXISTING_STOP_PRESERVED'
    write(target,dict(reason='EXACT_CLOUD_TERMINAL',nonce=NONCE,kernel_id=proof['kernel_id'],version=1))
    return 'EXACT_HOST_STOP_REQUESTED'
def delay(index):return (60,120,180)[min(index,2)]
def child(command,destination):
    # Explicit root invocation only; imports and tests never authenticate.
    from research.act_time_kaggle_20261026.revision005.windows_store_bridge import dependency_check
    dependency_check()
    from research.kaggle_adapter_20261024.account import authenticated_api
    from research.b1_remaining_kaggle_20261025.provider_snapshot import snapshot
    bound=binding()
    if command=='status':
        # Exact existing status_probe ABI; status alone never authorizes STOP.
        result=authenticated_api().kernels_status(REF).to_dict()
        return dict(provider_status=str(result.get('status','UNKNOWN')).upper())
    view=snapshot(REF);proof=source_verified(view['before'],bound);source_verified(view['after'],bound)
    proof['provider_status']=str(view['status'].get('status','UNKNOWN')).upper()
    if command=='snapshot' or proof['provider_status'] not in TERMINAL:return proof
    from research.b1_remaining_kaggle_20261025.output_download import list_outputs,download_resumable
    import requests
    target=Path(destination);target.mkdir(parents=True,exist_ok=True)
    listed=list_outputs(authenticated_api(),REF);records={}
    with requests.Session() as session:
        for name in OUTPUTS:
            if name not in listed:records[name]=dict(status='MISSING');continue
            path=target/name
            try:
                download_resumable(session,listed[name],path,attempts=1)
                value=read(path)
                if name==OUTPUTS[1] and value.get('nonce')!=NONCE:raise ValueError('Output nonce differs')
                records[name]=dict(status='DOWNLOADED_NOT_SCIENTIFIC_ACCEPTANCE',bytes=path.stat().st_size,sha256=sha(path))
            except Exception as error:
                records[name]=dict(status='PARTIAL_RETAINED',error_type=type(error).__name__,
                    bytes=path.stat().st_size if path.exists() else 0)
    after=snapshot(REF);source_verified(after['before'],bound);source_verified(after['after'],bound)
    return dict(proof,outputs=records,scientific_acceptance=False)
def call(command,destination,timeout):
    argv=[sys.executable,'-B','-m','research.act_time_kaggle_20261026.revision008_observe.observer',
          command,'--destination',str(destination)]
    result=subprocess.run(argv,cwd=ROOT,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=timeout)
    if result.returncode:raise RuntimeError('Read child failed; no mutation')
    return json.loads(result.stdout)
def observe(destination):
    bound=binding();destination=Path(destination).resolve()
    destination.relative_to(ROOT/'reports/act_time_kaggle_20261026/revision008_observe')
    destination.mkdir(parents=True,exist_ok=False)
    started=(PACKET/'lifecycle/SAVE_ATTEMPT.json').stat().st_mtime
    end=time.monotonic()+max(0,started+43200+600-time.time())
    write(destination/'IDENTITY.json',dict(bound,started_epoch=started,maximum_seconds_from_submission=43800,observer_pid=os.getpid()))
    index=0;terminal=None
    while time.monotonic()<end:
        observation=dict(index=index,observed_epoch=time.time())
        try:
            status=call('status',destination,min(60,max(.1,end-time.monotonic())))
            observation.update(status)
            if status['provider_status'] in TERMINAL:
                proof=call('snapshot',destination,min(180,max(.1,end-time.monotonic())))
                observation['proof']=proof
                if proof['provider_status'] in TERMINAL:
                    observation['host_stop']=stop_host(proof,bound);terminal=proof
        except Exception as error:observation['error_type']=type(error).__name__
        write(destination/('POLL_%04d.json'%index),observation)
        if terminal:break
        time.sleep(min(delay(index),max(0,end-time.monotonic())));index+=1
    result=dict(status='OBSERVER_DEADLINE_NOT_TERMINAL',scientific_acceptance=False,identity=bound)
    if terminal:
        result=dict(status='EXACT_PROVIDER_TERMINAL_NOT_SCIENTIFIC_ACCEPTANCE',proof=terminal,scientific_acceptance=False)
        try:result['collection']=call('collect',destination/'outputs',min(480,max(.1,end-time.monotonic())))
        except Exception as error:result['collection_error_type']=type(error).__name__
    # Always inventory retained partial files without exposing their JSON bodies.
    result['retained']={name:dict(bytes=p.stat().st_size,sha256=sha(p)) for name in OUTPUTS
                        if (p:=destination/'outputs'/name).is_file()}
    write(destination/'RESULT.json',result);return result
def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['observe','status','snapshot','collect']);p.add_argument('--destination',required=True)
    args=p.parse_args()
    try:
        if args.command=='observe':result=observe(args.destination)
        else:
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):result=child(args.command,args.destination)
        print(json.dumps(result));return 0
    except Exception as error:
        print(json.dumps(dict(status='OBSERVER_STOPPED',error_type=type(error).__name__)));return 1
if __name__=='__main__':raise SystemExit(main())
