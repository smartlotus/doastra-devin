"""Root-invoked CPU export only. Imports never authenticate or submit."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import uuid
from research.b1_remaining_kaggle_20261025.paired_evaluation001.segment_bridge import read,sha,validate_final
from research.pusht_formal_act_20261024.portable_unit.manifest import digest,atomic as save

ROOT=Path(__file__).resolve().parents[4]
PREP=ROOT/'research/b1_remaining_kaggle_20261025/paired_evaluation001/export_cpu001/revision002'
BASE=ROOT/'.runtime/b1_remaining_kaggle_20261025/paired_evaluation001/cpu_dispatch001'
DATASET='lotus30/b1-final886102-cpu-export001'
REF='lotus30/b1-final886102-cpu-export001'
NOTEBOOK_SHA='ad2456ee7b8774b829a53ab9b88283399859506b2c2fc3046ba6c394f4671f28'
INPUTS=['lotus30/doastra-original-cp313-environment-20261024-v2/1','lotus30/act-exact-runtime-cpu001-input/1','lotus30/doastra-b1-exposure-qual-20261025/1']
SCHEMA='b1.final-cpu-export-input.v1'
CPU_READBACK_SHA='25c853a45539fcea5dd6b7b98e09137fe64ac6b243a45f0fb1094cb596076c1c'


def validate_cpu_index(index):
    receipt=ROOT/'reports/act_eval_resume_20261024/cpu_runtime001_evidence/INPUT_READBACK.json'
    if sha(receipt)!=CPU_READBACK_SHA:raise ValueError('Original CPU readback evidence changed')
    verified=read(receipt)
    if verified['status']!='PRIVATE_VERSION1_FULL_BYTES_VERIFIED' or verified['ref']!=INPUTS[1]:
        raise ValueError('Exact CPU runtime receipt required')
    expected={name:item['bytes'] for name,item in verified['files'].items()}
    if index!=expected:raise ValueError('Exact expanded CPU runtime index differs from full-byte readback')
    return expected

def frozen():
    p=read(PREP/'PREPARED.json')
    expected=dict(private=True,gpu=False,tpu=False,internet=False,wall_seconds=1200,
        automatic_replay=False,optimizer_updates=0,native_calls=0,
        expected_model_constructions=1,expected_forward_calls=1,expected_forward_anchors=2)
    if any(p.get(k)!=v for k,v in expected.items()) or p['existing_datasets']!=INPUTS:
        raise ValueError('Frozen CPU budget/privacy/input identity differs')
    if sha(PREP/'notebook.ipynb')!=NOTEBOOK_SHA or p['notebook_sha256']!=NOTEBOOK_SHA:
        raise ValueError('Frozen notebook differs')
    return p

def validate_packet(packet):
    p=frozen();v=read(packet/'PACKET.json')
    if (v.get('schema')!=SCHEMA or v.get('role')!='ACCEPTED_FINAL_CPU_EXPORT_ONLY'
        or v.get('dataset_ref')!=DATASET or v.get('version')!=1 or v.get('private') is not True
        or v.get('automatic_replay') is not False or v.get('model_input_admitted') is not False
        or v.get('packet_id')!=digest({k:x for k,x in v.items() if k not in ('packet_id','dataset_ref')})):
        raise ValueError('CPU export packet identity differs')
    expected={'state.pt':dict(bytes=p['final_input']['state_bytes'],sha256=p['final_input']['state_sha256']),
        'B1_PREDECESSOR_ACCEPTANCE.json':dict(bytes=Path(p['final_input']['receipt_path']).stat().st_size,sha256=p['final_input']['receipt_sha256'])}
    if v['files']!=expected or set(x.name for x in packet.iterdir())!=set(expected)|{'PACKET.json','dataset-metadata.json'}:
        raise ValueError('Exact two-file original final input required')
    for name,item in expected.items():
        q=packet/name
        if q.is_symlink() or q.stat().st_size!=item['bytes'] or sha(q)!=item['sha256']:raise ValueError('Packet bytes changed')
    m=read(packet/'dataset-metadata.json')
    if m['id']!=DATASET or m['licenses']!=[dict(name='CC0-1.0')]:raise ValueError('Metadata changed')
    validate_final(read(packet/'B1_PREDECESSOR_ACCEPTANCE.json'),p['host_full_archive_verified'])
    return v

def prepare():
    p=frozen()
    from research.b1_remaining_kaggle_20261025.archive_retention import binding
    b=binding(10,require_archive=True)
    if b!=p['host_full_archive_verified']:raise ValueError('Original full archive binding differs')
    receipt=Path(p['final_input']['receipt_path']);state=Path(p['final_input']['state_path'])
    validate_final(read(receipt),b)
    if sha(receipt)!=p['final_input']['receipt_sha256'] or sha(state)!=p['final_input']['state_sha256']:
        raise ValueError('Original final bytes differ')
    if shutil.disk_usage(ROOT).free<3*1024**3+350*1024**2:raise ValueError('3GiB floor plus readback reserve required')
    BASE.mkdir(parents=True,exist_ok=False);packet=BASE/'packet';packet.mkdir()
    for src in (state,receipt):os.link(src,packet/src.name)
    v=dict(schema=SCHEMA,role='ACCEPTED_FINAL_CPU_EXPORT_ONLY',private=True,version=1,
        automatic_replay=False,model_input_admitted=False,notebook_sha256=NOTEBOOK_SHA,
        files={q.name:dict(bytes=q.stat().st_size,sha256=sha(q)) for q in (state,receipt)})
    v['packet_id']=digest(v);v['dataset_ref']=DATASET
    save(packet/'PACKET.json',v)
    save(packet/'dataset-metadata.json',dict(id=DATASET,title='B1 Accepted Final CPU Export001',licenses=[dict(name='CC0-1.0')]))
    validate_packet(packet)
    save(BASE/'PREPARED.json',dict(notebook_sha256=NOTEBOOK_SHA,packet_sha256=sha(packet/'PACKET.json'),
        hardlink_verified=all(os.path.samefile(q,packet/q.name) for q in (state,receipt)),provider_calls=0))
    return dict(status='PREPARED_NO_PROVIDER',directory=str(BASE))

def inputs(api):
    from .transport import metadata,indexed_files
    p=validate_packet(BASE/'packet');r=read(BASE/'publish/READBACK.json')
    expected=dict(p['files'],**{'PACKET.json':dict(bytes=(BASE/'packet/PACKET.json').stat().st_size,sha256=sha(BASE/'packet/PACKET.json'))})
    if (r['status']!='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED' or r['dataset_ref']!=DATASET+'/1'
        or r['packet_id']!=p['packet_id'] or r['files']!=expected or r['private'] is not True):raise ValueError('Verified exact private readback required')
    for name,v in expected.items():
        q=BASE/'publish/readback'/name
        if q.stat().st_size!=v['bytes'] or sha(q)!=v['sha256']:raise ValueError('Readback changed')
    indexed={}
    for ref in INPUTS+[DATASET+'/1']:
        if metadata(api,ref.rsplit('/',1)[0])!=dict(private=True,version=1):raise ValueError('Exact private version1 required')
        indexed[ref]=indexed_files(api,ref)
        if not indexed[ref]:raise ValueError('Input not indexed')
    if indexed[DATASET+'/1']!={k:v['bytes'] for k,v in expected.items()}:raise ValueError('Final index changed')
    from research.b1_exposure_screen_20261025.submit_qualification import BINDING_SHA,validate_index
    b=ROOT/'.runtime/b1_exposure_screen_20261025/qualification_packet001/BINDING.json'
    if sha(b)!=BINDING_SHA:raise ValueError('Original data binding changed')
    validate_index(indexed[INPUTS[2]],read(b)['assets'],b.stat().st_size)
    if not {'manifest.json','linux_requirements.lock'}<=set(indexed[INPUTS[0]]):raise ValueError('Environment index incomplete')
    validate_cpu_index(indexed[INPUTS[1]])
    return indexed

def request_values():
    frozen()
    return dict(slug=REF,new_title='B1 Final10000 CPU Inference Export001',text=(PREP/'notebook.ipynb').read_bytes().decode('utf8'),
        language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,
        enable_internet=False,dataset_data_sources=INPUTS+[DATASET+'/1'],kernel_data_sources=[],session_timeout_seconds=1200)

def target_absent(api):
    token=None
    for _ in range(8):
        response=api.kernels_list_with_response(mine=True,user='lotus30',page_size=100,page_token=token)
        if response is None:raise ValueError('Inventory unavailable')
        if any(x.ref.removeprefix('/code/')==REF for x in response.kernels or []):raise ValueError('Target exists; reconcile only')
        token=response.next_page_token
        if not token:return
    raise ValueError('Inventory incomplete')

def request():
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    req=ApiSaveKernelRequest()
    for k,v in request_values().items():setattr(req,k,v)
    req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    return req

def submit(api):
    if (BASE/'submit').exists():raise FileExistsError('Prior attempt; never resubmit')
    indexes=inputs(api);target_absent(api)
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    req=request()
    dest=BASE/'submit';dest.mkdir(exist_ok=False)
    save(dest/'INTENT.json',dict(schema='b1.cpu-export-submit.v1',ref=REF,notebook_sha256=NOTEBOOK_SHA,
        inputs=indexes,wall_seconds=1200,private=True,gpu=False,tpu=False,internet=False,
        automatic_replay=False,observed_utc=datetime.now(timezone.utc).isoformat()))
    with api.build_kaggle_client() as client,single_save_transport(client):raw=client.kernels.kernels_api_client.save_kernel(req).to_dict()
    save(dest/'RESPONSE.json',raw)
    if (type(raw.get('kernelId')) is not int or raw['kernelId']<=0 or raw.get('versionNumber')!=1
        or raw.get('ref','').removeprefix('/code/')!=REF):raise ValueError('Unexpected saved identity; reconcile only')
    identity=dict(kernel_id=raw['kernelId'],version=1,ref=REF)
    save(dest/'SUBMISSION.json',identity);return identity

def observe(api,kernel_id=None):
    from research.b1_remaining_kaggle_20261025.session_termination_probe import sdk_snapshot
    from research.b1_exposure_screen_20261025.provider_readback import code_identity
    dest=BASE/'submit';intent=read(dest/'INTENT.json')
    if intent['ref']!=REF or intent['notebook_sha256']!=NOTEBOOK_SHA:raise ValueError('Intent differs')
    identity=read(dest/'SUBMISSION.json') if (dest/'SUBMISSION.json').exists() else (
        assigned_identity(read(dest/'RESPONSE.json')) if (dest/'RESPONSE.json').exists()
        else dict(kernel_id=kernel_id,version=1,ref=REF))
    if type(identity['kernel_id']) is not int or identity['kernel_id']<=0:raise ValueError('Actual kernel ID required after lost response')
    view=sdk_snapshot(api,identity)
    for side in ('before','after'):
        m=view[side]['metadata']
        if (m['id']!=identity['kernel_id'] or m['currentVersionNumber']!=1 or m['ref'].removeprefix('/code/')!=identity['ref']
            or m.get('isPrivate') is not True or m.get('enableGpu',False) or m.get('enableTpu',False)
            or m.get('enableInternet',False) or code_identity(json.loads(view[side]['blob']['source']))!=code_identity(read(PREP/'notebook.ipynb'))):raise ValueError('Exact private CPU source differs')
    if not (dest/'SUBMISSION.json').exists():save(dest/'SUBMISSION.json',identity)
    out=BASE/('observation-'+uuid.uuid4().hex);out.mkdir()
    save(out/'SNAPSHOT.private.json',view)
    result=dict(identity=identity,requested_ref=REF,status=view['status']['status'],source_verified=True,notebook_sha256=NOTEBOOK_SHA,scientific_acceptance=False)
    save(out/'RESULT.json',result);return result

def assigned_identity(response):
    # A create may use the title-derived canonical slug. Bind the retained
    # SaveKernel response, then verify both exact source snapshots before writing
    # SUBMISSION. Do not change the original requested ref or send another save.
    ref=response.get('ref','').removeprefix('/code/')
    if (type(response.get('kernelId')) is not int or response['kernelId']<=0
        or response.get('versionNumber')!=1 or not re.fullmatch(r'lotus30/[a-z0-9-]+',ref)):
        raise ValueError('Actual original SaveKernel response identity required')
    return dict(kernel_id=response['kernelId'],version=1,ref=ref)


def outputs(api,kernel_id=None):
    before=observe(api,kernel_id)
    from research.b1_remaining_kaggle_20261025.output_download import list_outputs
    listed=list_outputs(api,before['identity']['ref'])
    after=observe(api,kernel_id)
    if before['identity']!=after['identity']:raise ValueError('Identity changed across output listing')
    result=dict(identity=after['identity'],notebook_sha256=NOTEBOOK_SHA,outputs=sorted(listed),signed_urls_omitted=True,scientific_acceptance=False)
    save(BASE/('OUTPUT_INDEX-'+uuid.uuid4().hex+'.json'),result);return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','publish','reconcile','submit','observe','outputs']);parser.add_argument('--kernel-id',type=int)
    args=parser.parse_args()
    if args.action=='prepare':result=prepare()
    else:
        if args.action=='publish' and (BASE/'publish').exists():raise FileExistsError('Prior publish attempt; reconcile only')
        if args.action=='submit' and (BASE/'submit').exists():raise FileExistsError('Prior submit attempt; observe only')
        if args.action in ('publish','reconcile') and shutil.disk_usage(ROOT).free<3*1024**3+350*1024**2:
            raise ValueError('3GiB floor plus full-byte readback reserve required')
        from research.kaggle_adapter_20261024.account import authenticated_api
        api=authenticated_api()
        from .transport import create_once,reconcile
        if args.action=='publish':result=create_once(BASE/'packet',BASE/'publish',api)
        elif args.action=='reconcile':result=reconcile(BASE/'packet',BASE/'publish',api)
        elif args.action=='submit':result=submit(api)
        elif args.action=='observe':result=observe(api,args.kernel_id)
        else:result=outputs(api,args.kernel_id)
    print(json.dumps(result))

if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps(dict(status='FAILED_OR_UNKNOWN_NO_REPLAY',error_type=type(error).__name__)));raise SystemExit(1)
