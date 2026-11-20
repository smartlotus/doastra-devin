import sys
from pathlib import Path
sys.dont_write_bytecode=True
_TASK=Path(__file__).resolve().parent
_ROOT=_TASK.parents[2]
_LEGACY=_ROOT/'reports/three_lines_completion_20261031/act/recovery026_native/input_visibility_diagnosis'
sys.path[:0]=[str(_LEGACY/'transport029'),str(_LEGACY),str(_ROOT)]
"""One Save of byte-verified datasetv2 transport, plus read-only snapshots."""
import argparse, importlib.util, json, sys, time
from pathlib import Path
from dataset_version029 import A,ROOT,P,TX,REF,DATASET,read,row,put,verify,stop
H=_TASK
PRIVATE=H/'observer029/private'

def save():
    f,meta=verify();v=read(P/'VERIFICATION.json');rb=read(TX/'READBACK.json')
    assert v['status']=='ACT029_ACTUAL_DATASETV3_NOTEBOOK_FULL88_BYTES_EQUAL_NATIVE026_CPU_PASS' and v['freeze']==row(P/'FREEZE.json')
    assert rb['status']=='PRIVATE_VERSION3_FULL_BYTES_VERIFIED_V1_V2_INDEX_PRESERVED'
    assert rb['ref']==DATASET+'/3' and rb['files']==f['input_files']
    assert not (TX/'save').exists()
    from research.kaggle_adapter_20261024.account import authenticated_api,inspect_account
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata,indexed_files
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    api=authenticated_api();assert metadata(api,DATASET)['private'] is True
    assert indexed_files(api,DATASET+'/3')=={n:p['bytes'] for n,p in f['input_files'].items()}
    quota=inspect_account()['quota']['gpuQuota'];seconds=lambda x:float(str(x).removesuffix('s'))
    assert seconds(quota['totalTimeAllowed'])-seconds(quota['timeUsed'])-seconds(quota['timeReserved'])>=2400
    absence=targeted_absence(api,REF,{'ref':'lotus30/doastra-act-t4-fp32-native-20261103-027'})
    (TX/'save').mkdir();binding=dict(ref=REF,freeze=row(P/'FREEZE.json'),verification=row(P/'VERIFICATION.json'),readback=row(TX/'READBACK.json'),quota=quota,absence=absence,scientific_scope_unchanged=True,automatic_replay=False)
    put(TX/'save/INTENT.json',binding)
    spec=importlib.util.spec_from_file_location('act029_global_unique_claim',A.parent/'formal_one_dispatch001/dispatch.py')
    claims=importlib.util.module_from_spec(spec);spec.loader.exec_module(claims);claims.HERE=A;claims.claim('save',REF,binding,TX)
    req=ApiSaveKernelRequest();req.slug=REF;req.new_title=meta['title'];req.text=(P/'kernel/notebook.ipynb').read_text('utf8')
    req.language='python';req.kernel_type='notebook';req.is_private=True;req.enable_gpu=True;req.enable_tpu=False
    req.enable_internet=True;req.machine_shape='NvidiaTeslaT4';req.dataset_data_sources=meta['dataset_sources'];req.kernel_data_sources=[]
    req.session_timeout_seconds=2400;req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    stop();assert verify()[0]==f
    put(TX/'save/SAVE_ATTEMPT.json',dict(ref=REF,automatic_replay=False,observed_epoch=time.time()))
    with api.build_kaggle_client() as client,single_save_transport(client):result=client.kernels.kernels_api_client.save_kernel(req).to_dict()
    put(TX/'save/SAVE_RESPONSE.json',result)
    assert result.get('kernelId') and result['versionNumber']==1 and result['ref'].removeprefix('/code/')==REF
    assert not any(v for k,v in result.items() if k.startswith('invalid'))
    print(json.dumps(dict(status='ACT029_SINGLE_SAVE_SUCCEEDED',ref=REF,kernel_id=result['kernelId'],version=1)),flush=True)

def snapshot():
    spec=importlib.util.spec_from_file_location('act029_original_source_snapshot',ROOT/'reports/three_lines_completion_20261031/smolvla/recovery042_native/provider042.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.P=P;m.TX=TX/'save';m.REF=REF;m.PRIVATE=PRIVATE;PRIVATE.mkdir(parents=True,exist_ok=True);m.snapshot()

def accept(output):
    spec=importlib.util.spec_from_file_location('act029_native026_semantic_acceptor',A/'accept026.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.P=P;m.REF=REF;original=m.read
    def bound(path):
        if Path(path).resolve()==(A/'dispatch026/save/SAVE_RESPONSE.json').resolve():return original(TX/'save/SAVE_RESPONSE.json')
        return original(path)
    m.read=bound;result=m.verify(output)
    result.update(transport_revision='029_DATASET022_VERSION3_NATIVE026_UNCHANGED',transport_freeze=row(P/'FREEZE.json'),input_readback=row(TX/'READBACK.json'))
    put(H/'ACCEPTANCE029.json',result)
    print(json.dumps(dict(status=result['status'],partition=result['formal_partition_after'])),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['save','snapshot','accept']);ap.add_argument('--output',type=Path);args=ap.parse_args()
    if args.mode=='save':save()
    elif args.mode=='snapshot':snapshot()
    else:assert args.output;accept(args.output)
