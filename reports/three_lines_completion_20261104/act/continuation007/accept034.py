"""Accept complete source-bound ACT034 native terminal bytes, never live progress."""
import argparse,hashlib,importlib.util,io,json,sys,time
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;ROOT=H.parents[3];sys.path[:0]=[str(H),str(ROOT)]
from build034 import A,P,BACKING,TX,REF,ACC033,ACC032,ACC031,ACC030,ACC029,QUALIFICATION_BEFORE,QUALIFICATION_CAP,INHERITED_COUNT,read,row,put

def verify(output):
 sys.path.insert(0,str(BACKING/"reconstructed001"))
 import native
 output=Path(output).resolve();collection=read(output/'ROOT_COLLECTION.json');saved=read(TX/'save/SAVE_RESPONSE.json');freeze=read(P/'FREEZE.json');payload=read(P/'delta_input/PAYLOAD.json')
 assert collection['status']=='EXACT_TERMINAL_OUTPUT_COLLECTED' and collection['inventory_complete']
 assert (collection['ref'],collection['kernel_id'],collection['version'])==(REF,saved['kernelId'],1) and saved['versionNumber']==1
 assert saved['ref'].removeprefix('/code/')==REF and collection['provider_status'] in ('COMPLETE','ERROR','CANCELLED')
 assert collection['source_binding']=='ALL_JSON_FIELDS_EQUAL_AFTER_SOURCE_ARRAY_JOIN' and collection['frozen_notebook']==freeze['notebook']==row(P/'kernel/notebook.ipynb')
 for name,proof in collection['files'].items():
  path=output/name;assert path.resolve().is_relative_to(output) and row(path)==proof,name
 names=[n for n in collection['files'] if n.count('/')==1 and n.endswith('/FORMAL_SCOPE.json')];assert len(names)==1
 home=(output/names[0]).parent;scope=read(home/'FORMAL_SCOPE.json');work=home/'formal_work';evaluation=work/'evaluation';contract=read(evaluation/'CONTRACT.json')
 reconstructed=BACKING/'reconstructed001'
 parent_manifests=[]
 parent_root=reconstructed
 manifest=read(parent_root/'FRONTIER034.json')
 while manifest.get('schema')=='ACT026_NATIVE_TERMINAL_FRONTIER_V1':
  parent_manifests.append(manifest)
  parent_root=parent_root/'parent025'
  manifest=read(parent_root/manifest['parent_frontier']['path'])
 previous_committed=read(parent_root/'ROOT_ACCEPTANCE.json')['committed_units']
 for manifest in reversed(parent_manifests):
  previous_committed+=manifest['completed_units']
 partition=freeze['partition_before']
 assert len(previous_committed)==len(set(previous_committed))==partition['accepted']-INHERITED_COUNT
 assert scope['formal_batch']['root_admission']==payload['formal_admission']
 assert scope['formal_batch']['selected']==freeze['selected'] and scope['formal_batch']['previous_committed']==previous_committed
 assert scope['original_contract_sha256']==native.digest(contract)==read(A.parent/'recovery025/frontier_candidate002/ROOT_ACCEPTANCE.json')['original_contract_sha256']
 assert scope['native_persistence_revision']==dict(schema='ACT027_NATIVE_OUTPUT_V1',qualification_queries_before=QUALIFICATION_BEFORE,qualification_query_cap=QUALIFICATION_CAP,provider_output_verified=False)
 assert scope['unknown']==['2036103200/home/24_7101','2036103204/home/24_7101'] and scope['denominator']==384 and not scope['old_run_reopened']
 assert read(home/'LIFECYCLE.json')['after_reap']==[]
 terminal=read(work/'WORKER_TERMINAL.json');assert terminal['scope_sha256']==native.digest(scope) and terminal['summary']['counts']['UNKNOWN_OPEN_NO_REPLAY']==2
 assert not terminal['confirmatory_statistics_allowed'] and terminal['denominator']==384
 receipt=read(home/'NATIVE_TERMINAL.json');assert receipt['status']==native.STATUS and receipt['provider_output_verified'] is False
 assert receipt['archive']==native.proof(home/'FORMAL_TERMINAL.tar','TERMINAL',None)
 from frontier import members
 archive=members((home/'FORMAL_TERMINAL.tar').read_bytes())
 for name,raw in archive.items():
  path=home/('formal_work/'+name[5:] if name.startswith('work/') else name);assert path.read_bytes()==raw,name
 assert archive['FORMAL_SCOPE.json']==(home/'FORMAL_SCOPE.json').read_bytes()
 import numpy as np
 selected=freeze['selected'];directories=sorted((evaluation/'episodes').iterdir()) if (evaluation/'episodes').exists() else []
 completed=[];costs=dict(controls=0,physics_steps=0,neural_queries=0);commits=[]
 for unit in selected:
  d=evaluation/'episodes'/native.digest(unit)
  if not d.exists():continue
  r=native.validate_commit(d,contract,unit);completed.append(unit);commits.append(r);result=read(d/'RESULT.json')
  bound=contract['model_bindings'][result['model_id']]
  assert all(result['identity'].get(k)==bound[k] for k in ('model_id','dose','seed','step','checkpoint_sha256','normalization_sha256'))
  with np.load(d/'INITIAL_PIXELS.npz') as pixels:pixel_sha=hashlib.sha256(b''.join(pixels[k].tobytes() for k in ('cam_top','cam_side'))).hexdigest()
  assert result['initial_pixels_sha256']==pixel_sha
  for key,counter in [('controls','control_entered'),('physics_steps','physics_reserved'),('neural_queries','query_entered')]:costs[key]+=result['counters'].get(counter,0)
  assert {p.name for p in d.iterdir() if p.is_file()}==set(native.FILES)|{native.COMMIT}
 assert completed==selected[:len(completed)] and {p.name for p in directories}=={native.digest(u) for u in completed}
 assert [r['unit'] for r in terminal['native_local_commits']]==completed and terminal['native_local_commits']==commits
 assert terminal['inherited_native_commits']==read(ACC029)['native_commits']+read(ACC030)['native_commits']+read(ACC031)['native_commits']+read(ACC032)['native_commits']+read(ACC033)['native_commits']
 assert terminal['summary']['counts']['NOT_RUN']==partition['known_unexecuted']-len(completed)
 assert sum(terminal['summary']['counts'][k] for k in ('SUCCESS','FAILURE','INVALID_INITIAL'))==partition['accepted']+len(completed)
 # Verify existing local qualification evidence only; no qualifier/model execution.
 qualification=read(work/'QUALIFICATION_NATIVE.json');assert qualification['status']==native.STATUS and qualification['provider_output_verified'] is False
 assert qualification['qualification_queries_before']==QUALIFICATION_BEFORE and qualification['qualification_query_cap']==QUALIFICATION_CAP
 assert qualification['contract_sha256']==native.digest(contract) and qualification['decision_sha256']==scope['original_decision_sha256'] and qualification['continuation_id']==scope['continuation_id'] and qualification['deployment_identity']==scope['deployment_identity']
 assert qualification['files']=={p.relative_to(work/'qualification').as_posix():native.sha(p) for p in (work/'qualification').rglob('*') if p.is_file()}
 q=read(work/'qualification/RESULT.json');assert q['status']=='FOUR_MODEL_NATIVE_PREFIX_PASS' and q['counts']==dict(query_entered=4,query_returned=4,served_action=4)
 result=dict(status='ROOT_ACT034_EXACT_TERMINAL_NATIVE_EPISODES_VERIFIED',identity={k:collection[k] for k in ('ref','kernel_id','version','provider_status','source_sha256')},collection=dict(path=str(output/'ROOT_COLLECTION.json'),**row(output/'ROOT_COLLECTION.json')),native_terminal=row(home/'NATIVE_TERMINAL.json'),scope=row(home/'FORMAL_SCOPE.json'),contract_sha256=native.digest(contract),source_output_root=str(home),raw_files=collection['files'],native_commits=commits,completed_units=completed,known_qualification_queries_after=QUALIFICATION_BEFORE+QUALIFICATION_CAP,costs_new=costs,formal_partition_after=dict(accepted=partition['accepted']+len(completed),unknown_no_replay=2,known_unexecuted=partition['known_unexecuted']-len(completed)),next_units=selected[len(completed):],original_provider_status=collection['provider_status'],original_worker_status=terminal['status'],original_error_type=terminal['error_type'],original_unknown_no_replay=scope['unknown'],native_receipts_remain_local_pending_historical_record=True,remote_terminal_verified=True,scientific_success_claimed=False,provider_release_confirmed=False,observed_epoch=time.time())
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--receipt',type=Path,default=H/'ACCEPTANCE034.json');args=ap.parse_args();assert not args.receipt.exists();result=verify(args.output)
 put(args.receipt,result);print(json.dumps(dict(status=result['status'],partition=result['formal_partition_after'],qualification_queries=result['known_qualification_queries_after'])),flush=True)

if __name__=='__main__':main()
