"""Bind root-supplied actual publication/paths, never produce an admission ticket."""
import argparse
from pathlib import Path
from .host import ROOT,TASK,read,sha,write,old
def bind(draft_path,publication_path,runtime_path,destination):
 draft=read(draft_path);publication=read(publication_path);runtime=read(runtime_path);dest=Path(destination).resolve()
 dest.relative_to(ROOT)
 if dest.exists():raise FileExistsError('New immutable binding directory required')
 original=read(ROOT/'reports/b1_remaining_20261024/successor004/HOST_BINDING.json')
 keys=('policy_mode','user_time_cap','user_CU_cap','allocation_transaction','drive_adapter','drive_transport_path',
       'original_drive_transport_sha256','network_route','route_fingerprint')
 b={key:original[key] for key in keys}
 for key in ('run_dir','private_dir','access_path','sdk_credential_path','alias','owner_thread'):
  if not runtime.get(key):raise ValueError('Root actual path/identity missing: '+key)
  b[key]=runtime[key]
 if runtime['owner_thread']!=draft['provider_binding']['owner_thread']:raise ValueError('Deployment owner differs')
 ref=publication.get('provider_receipt',publication)
 if (ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK' or ref.get('bytes')!=draft['packet_archive_bytes']
  or ref.get('sha256')!=draft['packet_archive_sha256'] or not ref.get('file_id')):raise ValueError('Actual complete packet publication required')
 for k in ('max_small_archive_bytes','max_result_archive_bytes','min_free_bytes','termination_grace_seconds'):
  if type(runtime['runtime_limits'][k]) not in (int,float) or runtime['runtime_limits'][k]<=0:raise ValueError('Explicit runtime limit required')
 inputs=dict(draft,packet_provider=ref,runtime_limits=runtime['runtime_limits'],status='REAL_INPUTS_BOUND_NOT_GPU_ADMITTED')
 sources={}
 prefixes=('scripts/colab_maintenance_20261021/','reports/branch1_fresh120_prepare_20261024/host/',
           'research/pusht_host_repair_20261024/','research/pusht_dataset192_export_fix_20261023/')
 for name,expected in original['source_sha256'].items():
  if name.startswith(prefixes):
   if sha(ROOT/name)!=expected:raise ValueError('Original host infrastructure drift: '+name)
   sources[name]=expected
 for name in ('research/b1_formal30_20261024/host.py','research/pusht_dataset192_cloud_20261022/common.py'):
  sources[name]=sha(ROOT/name)
 for p in Path(__file__).parent.glob('*.py'):sources[p.relative_to(ROOT).as_posix()]=sha(p)
 for row in inputs['t1_sources'].values():
  if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Original T1 source differs')
  sources[row['path']]=row['sha256']
 dest.mkdir(parents=True);write(dest/'INPUTS.json',inputs)
 b.update(schema='b1.paired-evaluation.host003.v1',scope=TASK,scientific_task_id=TASK,
  ownership_revision='REJECT_PREEXISTING_ENDPOINT_V2',canonical_project_root=str(ROOT),
  inputs_path=(dest/'INPUTS.json').relative_to(ROOT).as_posix(),inputs_sha256=sha(dest/'INPUTS.json'),
  source_sha256=sources,sdk_request=dict(variant='GPU',accelerator='T4',shape=0),accelerator='T4',
  max_new_assignments=1,replacement_attempts=0,qualification_only=False,
  provider_lease_deadline_epoch=runtime.get('provider_lease_deadline_epoch'))
 write(dest/'HOST_BINDING.json',b)
 write(dest/'BOUND.json',dict(status='ACTUAL_BINDING_REQUIRES_ROOT_PUBLIC_TICKET_AND_RESOURCE_RESERVATION',
  host_binding_sha256=sha(dest/'HOST_BINDING.json'),inputs_sha256=b['inputs_sha256'],provider_calls=0))
 return dest/'HOST_BINDING.json'
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('draft','publication','runtime','destination'):p.add_argument('--'+k,required=True)
 a=p.parse_args();print(bind(a.draft,a.publication,a.runtime,a.destination))
