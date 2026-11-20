"""Root-only one-Save ACT034. CPU preparation never calls this implicitly."""
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from build034 import ROOT,A,P,BACKING,TX,REF,SOURCE,P033,ACC033,QUALIFICATION_BEFORE,QUALIFICATION_CAP,CPU_PASS,read,row,put,verify,stop
PRIVATE=H/'observer034/private'
sys.path[:0]=[str(ROOT),str(ROOT/'reports/three_lines_completion_20261031')]

def validate():
 f,meta=verify();v=read(P/'VERIFICATION.json')
 assert v['status']==CPU_PASS and v['freeze']==row(P/'FREEZE.json')
 for name,proof in v['all_reconstructed_files'].items():assert row(BACKING/'reconstructed001'/name)==proof
 assert v['selected']==f['selected'] and v['partition_before']==f['partition_before']
 assert v['cumulative_qualification_before']==QUALIFICATION_BEFORE and v['qualification_new_cap']==QUALIFICATION_CAP and v['worker_intercepted'] and not v['scientific_calls']
 assert v['provider_mutations']==0 and not v['provider_mount_verified']
 return f,meta

def source_now(api, source, acceptance, prepared):
 from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiGetKernelSessionStatusRequest
 from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
 from live_relay_pin import notebook_equivalent
 identity=read(acceptance)['identity'];assert identity['provider_status']=='COMPLETE'
 ref=source.rsplit('/',1)[0];assert ref==identity['ref']
 status=ApiGetKernelSessionStatusRequest();status.user_name='lotus30';status.kernel_slug=ref.split('/')[1]
 assert sdk_read(api,'get_kernel_session_status',status).status.name=='COMPLETE'
 q=ApiGetKernelRequest();q.user_name='lotus30';q.kernel_slug=ref.split('/')[1];q.version_label='v1'
 actual=sdk_read(api,'get_kernel',q)
 assert actual.metadata.id==identity['kernel_id'] and actual.metadata.current_version_number==1 and actual.metadata.is_private and actual.metadata.ref==ref
 assert hashlib.sha256(actual.blob.source.encode()).hexdigest()==identity['source_sha256']
 assert notebook_equivalent(actual.blob.source,(prepared/'kernel/notebook.ipynb').read_text('utf8'))
 return dict(kernel_id=identity['kernel_id'],ref=ref,version=1,provider_status='COMPLETE',source_sha256=identity['source_sha256'],mount_member_hash_gate_before_science=True,mount_verified=False)

def sources_now(api, meta):
    from build034 import ACC029,ACC030,ACC031,ACC032,BASE
    bindings=[(ACC029,BASE),(ACC030,H.parent/'continuation003/prepared002'),(ACC031,H.parent/'continuation004/prepared001'),(ACC032,H.parent/'continuation005/prepared001'),(ACC033,P033)]
    return [source_now(api,ref,acceptance,prepared) for ref,(acceptance,prepared) in zip(meta['kernel_sources'],bindings,strict=True)]

def save(resume_pre_attempt=False):
 f,meta=validate()
 save_dir=TX/'save'
 assert not (save_dir/'SAVE_ATTEMPT.json').exists() and not (save_dir/'SAVE_RESPONSE.json').exists(),'Existing ACT034 send boundary: reconcile, never resend'
 assert TX.exists()==resume_pre_attempt,'Select the exact untouched intent explicitly'
 from research.kaggle_adapter_20261024.account import authenticated_api,normalized_quota
 from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
 from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
 from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
 from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
 api=authenticated_api();sources=sources_now(api,meta);quota=normalized_quota(sdk_read(api,'get_accelerator_quota_statistics'))['gpuQuota'];seconds=lambda x:float(str(x).removesuffix('s'))
 assert seconds(quota['totalTimeAllowed'])-seconds(quota['timeUsed'])-seconds(quota['timeReserved'])>=2400
 absence=targeted_absence(api,REF,{'ref':SOURCE.rsplit('/',1)[0]})
 binding=dict(ref=REF,freeze=row(P/'FREEZE.json'),verification=row(P/'VERIFICATION.json'),sources=sources,quota=quota,absence=absence,provider_seconds=2400,original_budget_unchanged=True,automatic_replay=False,authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016')
 if resume_pre_attempt:
  prior=read(save_dir/'INTENT.json')
  claim=read(A/'save_claims'/f'{hashlib.sha256(REF.encode()).hexdigest()}.json')
  assert claim==dict(ref=REF,binding=prior,transaction=str(TX.resolve()),automatic_replay=False)
  assert {k:v for k,v in prior.items() if k not in ('quota','absence')}=={k:v for k,v in binding.items() if k not in ('quota','absence')}
  put(save_dir/'PRE_ATTEMPT_RECONCILIATION.json',dict(ref=REF,intent=row(save_dir/'INTENT.json'),new_readback=binding,observed_epoch=time.time()))
 else:
  TX.mkdir();save_dir.mkdir();put(save_dir/'INTENT.json',binding)
  spec=importlib.util.spec_from_file_location('act034_single_global_claim',A.parent/'formal_one_dispatch001/dispatch.py');claims=importlib.util.module_from_spec(spec);spec.loader.exec_module(claims);claims.HERE=A;claims.claim('save',REF,binding,TX)
 req=ApiSaveKernelRequest();req.slug=REF;req.new_title=meta['title'];req.text=(P/'kernel/notebook.ipynb').read_text('utf8');req.language='python';req.kernel_type='notebook';req.is_private=True;req.enable_gpu=True;req.enable_tpu=False;req.enable_internet=True;req.machine_shape='NvidiaTeslaT4';req.dataset_data_sources=meta['dataset_sources'];req.kernel_data_sources=meta['kernel_sources'];req.session_timeout_seconds=2400;req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
 stop();assert validate()[0]==f and sources_now(api,meta)==sources
 stop()
 assert not (save_dir/'SAVE_ATTEMPT.json').exists() and not (save_dir/'SAVE_RESPONSE.json').exists()
 put(TX/'save/SAVE_ATTEMPT.json',dict(ref=REF,automatic_replay=False,observed_epoch=time.time()))
 with api.build_kaggle_client() as client,single_save_transport(client):result=client.kernels.kernels_api_client.save_kernel(req).to_dict()
 put(TX/'save/SAVE_RESPONSE.json',result)
 assert result.get('kernelId') and result['versionNumber']==1 and result['ref'].removeprefix('/code/')==REF and not any(v for k,v in result.items() if k.startswith('invalid'))
 print(json.dumps(dict(status='ACT034_SINGLE_SAVE_RETURNED_VERIFY_LIVE_MOUNT_BEFORE_CLAIMING_ADMISSION',ref=REF,kernel_id=result['kernelId'],version=1)),flush=True)

def snapshot():
 path=ROOT/'reports/three_lines_completion_20261031/smolvla/recovery042_native/provider042.py';s=importlib.util.spec_from_file_location('act034_exact_snapshot',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 m.P=P;m.TX=TX/'save';m.REF=REF;m.PRIVATE=PRIVATE;PRIVATE.mkdir(parents=True,exist_ok=True);m.snapshot()

def accept(output):
 import accept034
 result=accept034.verify(output);result.update(transport_revision='034_EXACT_ACCEPTED033_KERNEL_OUTPUT_NATIVE027_RUNTIME',transport_freeze=row(P/'FREEZE.json'))
 put(H/'ACCEPTANCE034.json',result);print(json.dumps(dict(status=result['status'],partition=result['formal_partition_after'])),flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['validate','save','snapshot','accept']);ap.add_argument('--output',type=Path);ap.add_argument('--resume-pre-attempt',action='store_true');args=ap.parse_args()
 if args.mode=='validate':print(json.dumps({'validate':'PASS','freeze':row(P/'FREEZE.json')}))
 elif args.mode=='save':save(args.resume_pre_attempt)
 elif args.mode=='snapshot':snapshot()
 else:accept(args.output)

