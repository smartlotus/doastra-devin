"""Root-only one-Save ACT030. CPU preparation never calls this implicitly."""
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from build030 import ROOT,A,P,TX,REF,SOURCE,BASE,read,row,put,verify,stop
PRIVATE=H/'observer030/private'
sys.path[:0]=[str(ROOT),str(ROOT/'reports/three_lines_completion_20261031')]
def validate():
 f,meta=verify();v=read(P/'VERIFICATION.json');comparison=read(H/'SOURCE_COMPARISON.json')
 assert v['status']=='ACT030_ACTUAL_NOTEBOOK_PARENT88_FULL_BYTES_REAL52_NATIVE_CPU_PASS' and v['freeze']==row(P/'FREEZE.json')
 assert comparison['status']=='DEPLOYED026_TO_PROSPECTIVE027_SCIENTIFIC_LOOP_AND_CAPS_IDENTICAL' and all(comparison['checks'].values())
 for name,proof in v['all_reconstructed_files'].items():assert row(P/'reconstructed001'/name)==proof
 assert v['selected']==f['selected'] and v['partition_before']==dict(accepted=52,unknown_no_replay=2,known_unexecuted=330)
 assert v['cumulative_qualification_before']==56 and v['qualification_new_cap']==4 and v['worker_intercepted'] and not v['scientific_calls']
 return f,meta

def source_now(api):
 from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
 from live_relay_pin import notebook_equivalent
 identity=read(H.parent/'ACCEPTANCE029.json')['identity'];assert identity['provider_status']=='COMPLETE'
 ref=SOURCE.rsplit('/',1)[0];assert api.kernels_status(ref).status.name=='COMPLETE'
 q=ApiGetKernelRequest();q.user_name='lotus30';q.kernel_slug=ref.split('/')[1];q.version_label='v1'
 with api.build_kaggle_client() as client:actual=client.kernels.kernels_api_client.get_kernel(q)
 assert actual.metadata.id==identity['kernel_id']==142697818 and actual.metadata.current_version_number==1 and actual.metadata.is_private and actual.metadata.ref==ref
 assert hashlib.sha256(actual.blob.source.encode()).hexdigest()==identity['source_sha256']
 assert notebook_equivalent(actual.blob.source,(BASE/'kernel/notebook.ipynb').read_text('utf8'))
 return dict(kernel_id=identity['kernel_id'],ref=ref,version=1,provider_status='COMPLETE',source_sha256=identity['source_sha256'],mount_member_hash_gate_before_science=True,mount_verified=False)

def save():
 f,meta=validate();assert not TX.exists(),'Existing ACT030 transaction: reconcile, never resend'
 from research.kaggle_adapter_20261024.account import authenticated_api,inspect_account
 from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
 from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
 from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
 api=authenticated_api();source=source_now(api);quota=inspect_account()['quota']['gpuQuota'];seconds=lambda x:float(str(x).removesuffix('s'))
 assert seconds(quota['totalTimeAllowed'])-seconds(quota['timeUsed'])-seconds(quota['timeReserved'])>=2400
 absence=targeted_absence(api,REF,{'ref':SOURCE.rsplit('/',1)[0]})
 TX.mkdir();(TX/'save').mkdir();binding=dict(ref=REF,freeze=row(P/'FREEZE.json'),verification=row(P/'VERIFICATION.json'),source=source,quota=quota,absence=absence,provider_seconds=2400,original_budget_unchanged=True,automatic_replay=False,authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016')
 put(TX/'save/INTENT.json',binding)
 spec=importlib.util.spec_from_file_location('act030_single_global_claim',A.parent/'formal_one_dispatch001/dispatch.py');claims=importlib.util.module_from_spec(spec);spec.loader.exec_module(claims);claims.HERE=A;claims.claim('save',REF,binding,TX)
 req=ApiSaveKernelRequest();req.slug=REF;req.new_title=meta['title'];req.text=(P/'kernel/notebook.ipynb').read_text('utf8');req.language='python';req.kernel_type='notebook';req.is_private=True;req.enable_gpu=True;req.enable_tpu=False;req.enable_internet=True;req.machine_shape='NvidiaTeslaT4';req.dataset_data_sources=meta['dataset_sources'];req.kernel_data_sources=meta['kernel_sources'];req.session_timeout_seconds=2400;req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
 stop();assert validate()[0]==f and source_now(api)==source
 put(TX/'save/SAVE_ATTEMPT.json',dict(ref=REF,automatic_replay=False,observed_epoch=time.time()))
 with api.build_kaggle_client() as client,single_save_transport(client):result=client.kernels.kernels_api_client.save_kernel(req).to_dict()
 put(TX/'save/SAVE_RESPONSE.json',result)
 assert result.get('kernelId') and result['versionNumber']==1 and result['ref'].removeprefix('/code/')==REF and not any(v for k,v in result.items() if k.startswith('invalid'))
 print(json.dumps(dict(status='ACT030_SINGLE_SAVE_RETURNED_VERIFY_LIVE_MOUNT_BEFORE_CLAIMING_ADMISSION',ref=REF,kernel_id=result['kernelId'],version=1)),flush=True)

def snapshot():
 path=ROOT/'reports/three_lines_completion_20261031/smolvla/recovery042_native/provider042.py';s=importlib.util.spec_from_file_location('act030_exact_snapshot',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 m.P=P;m.TX=TX/'save';m.REF=REF;m.PRIVATE=PRIVATE;PRIVATE.mkdir(parents=True,exist_ok=True);m.snapshot()

def accept(output):
 import accept030
 result=accept030.verify(output);result.update(transport_revision='030_EXACT_ACCEPTED029_KERNEL_OUTPUT_NATIVE027_RUNTIME',transport_freeze=row(P/'FREEZE.json'),scientific_runtime_comparison=row(H/'SOURCE_COMPARISON.json'))
 put(H/'ACCEPTANCE030.json',result);print(json.dumps(dict(status=result['status'],partition=result['formal_partition_after'])),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['validate','save','snapshot','accept']);ap.add_argument('--output',type=Path);args=ap.parse_args()
 if args.mode=='validate':validate();print('ACT030_ROOT_OFFLINE_VALIDATION_PASS')
 elif args.mode=='save':save()
 elif args.mode=='snapshot':snapshot()
 else:assert args.output;accept(args.output)
