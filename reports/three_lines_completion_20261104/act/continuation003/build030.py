"""ACT030 bounded CPU preparation; embeds only new metadata/runtime in the notebook.
No provider calls. Runtime027 is reused literally to consume real accepted029.
"""
import argparse,ast,copy,hashlib,importlib.util,json,os,subprocess,sys,time,uuid
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;ROOT=H.parents[3]
A=ROOT/'reports/three_lines_completion_20261031/act/recovery026_native';LEG=A/'input_visibility_diagnosis'
P=H/'prepared002';TX=H/'dispatch030';REF='lotus30/doastra-act-t4-fp32-native-20261104-030';SOURCE='lotus30/doastra-act-t4-fp32-native-20261104-029/1'
BASE=LEG/'transport029/prepared001';OLD=A.parent/'recovery025/frontier_candidate002'
sys.path[:0]=[str(A),str(LEG),str(ROOT)]
from build026 import read,row,put

def stop():
 assert not any(p.exists() for p in (ROOT/'STOP',A/'STOP',LEG/'STOP',H/'STOP',P/'STOP'))
def link(src,dst):
 dst.parent.mkdir(parents=True,exist_ok=True);os.link(src,dst)
def needed():
 f=read(OLD/'FRONTIER.json');names={'FRONTIER.json','ROOT_ACCEPTANCE.json','AUDIT.json'}
 for e in f['committed']:
  names.update(e[k]['object']['path'] for k in ('terminal','open','result'))
  if 'recovery' in e:names.add(e['recovery']['path'])
 return sorted(names)
def prepare():
 stop();assert not P.exists();P.mkdir();(P/'kernel').mkdir();(P/'delta_input').mkdir();F=P/'frontier_input';F.mkdir()
 a=read(H.parent/'ACCEPTANCE029.json');home=Path(a['source_output_root']);science=read(H/'SCIENCE029.json')
 assert a['formal_partition_after']==dict(accepted=52,unknown_no_replay=2,known_unexecuted=330) and a['known_qualification_queries_after']==56
 for name in needed():link(OLD/name,F/'parent025'/name)
 for src,name in [(H.parent/'ACCEPTANCE029.json','ACCEPTANCE029.json'),(home/'FORMAL_SCOPE.json','scope029.json'),(home/'formal_work/WORKER_TERMINAL.json','worker029.json'),(home/'FORMAL_TERMINAL.tar','terminal029.tar.bin')]:link(src,F/name)
 import native
 contract=read(home/'formal_work/evaluation/CONTRACT.json')
 for unit in a['completed_units']:
  d=home/'formal_work/evaluation/episodes'/native.digest(unit)
  native.validate_commit(d,contract,unit)
  for source in d.iterdir():
   assert source.is_file();link(source,F/'native026/episodes'/native.digest(unit)/source.name)
 ref=lambda name:dict(path=name,**row(F/name))
 manifest=dict(schema='ACT026_NATIVE_TERMINAL_FRONTIER_V1',source_packet_sha256=read(OLD/'ROOT_ACCEPTANCE.json')['source_packet_sha256'],original_contract_sha256=a['contract_sha256'],original_unknown_replayed=False,parent_frontier=dict(path='FRONTIER.json',**row(OLD/'FRONTIER.json')),parent_acceptance=dict(path='ROOT_ACCEPTANCE.json',**row(OLD/'ROOT_ACCEPTANCE.json')),acceptance=ref('ACCEPTANCE029.json'),scope=ref('scope029.json'),worker_terminal=ref('worker029.json'),terminal_archive=ref('terminal029.tar.bin'),completed_units=a['completed_units'],qualification_queries_before_next_deployment=56)
 put(F/'FRONTIER030.json',manifest)
 runtime={n:BASE/'reconstructed001'/n for n in read(BASE/'delta_input/PAYLOAD.json')['runtime_sources']}
 runtime.update({p.name:p for p in (A/'successor027/runtime').glob('*.py')})
 for name,src in runtime.items():link(src,P/'delta_input'/name)
 payload=copy.deepcopy(read(BASE/'delta_input/PAYLOAD.json'));old=payload['notebook_uuid'];nonce=str(uuid.uuid4())
 for k in ('root','home','input','output'):payload[k]=payload[k].replace(old.replace('-',''),nonce.replace('-',''))
 payload['notebook_uuid']=nonce;payload['config']['worker_base']=payload['root'];payload['native_delta_ref']='KERNEL_OUTPUT:'+SOURCE
 payload['runtime_sources']={n:row(s) for n,s in runtime.items()}
 payload['frontier']=dict(path='FRONTIER030.json',**row(F/'FRONTIER030.json'));payload['frontier_acceptance']=dict(path='ACCEPTANCE029.json',**row(F/'ACCEPTANCE029.json'))
 payload['formal_admission'].update(status='ROOT_FROZEN_NATIVE_BATCH027',notebook_uuid=nonce,known_qualification_query_spend=56,episodes=4,whole_case_wall_seconds=400,frontier_sha256=payload['frontier']['sha256'],frontier_acceptance_sha256=payload['frontier_acceptance']['sha256'])
 put(P/'delta_input/PAYLOAD.json',payload)
 nb=read(BASE/'kernel/notebook.ipynb');code=''.join(nb['cells'][0]['source']);lines=code.splitlines(True);assert lines[-1].startswith('subprocess.run(');dispatch=lines.pop();code=''.join(lines)
 old_input=read(BASE/'delta_input/PAYLOAD.json')['input'];assert code.count(repr(old_input))==1;code=code.replace(repr(old_input),repr(payload['input']))
 oldfiles=read(BASE/'VERIFICATION.json')['files']
 # Prove the old assembler really reconstructs all88 bytes before overlaying.
 patch='\nparent_inventory='+repr(oldfiles)+'\n'
 patch+='for name,proof in parent_inventory.items():\n raw=(target/name).read_bytes()\n assert len(raw)==proof["bytes"] and hashlib.sha256(raw).hexdigest()==proof["sha256"]\n'
 patch+='parent_paths='+repr(needed())+'\n'
 patch+='for name in parent_paths:\n dest=target/"parent025"/name\n dest.parent.mkdir(parents=True,exist_ok=True)\n dest.write_bytes((target/name).read_bytes())\n'
 embedded={n:(F/n).read_bytes() for n in ('FRONTIER030.json','ACCEPTANCE029.json')}
 embedded.update({p.name:p.read_bytes() for p in (P/'delta_input').iterdir()})
 patch+='embedded030='+repr(embedded)+'\n'
 patch+='for name,value in embedded030.items():\n (target/name).write_bytes(value)\n'
 routes={'scope029.json':'FORMAL_SCOPE.json','worker029.json':'formal_work/WORKER_TERMINAL.json','terminal029.tar.bin':'FORMAL_TERMINAL.tar'}
 for unit in a['completed_units']:
  for src in (F/'native026/episodes'/native.digest(unit)).iterdir():routes[src.relative_to(F).as_posix()]='formal_work/evaluation/episodes/'+native.digest(unit)+'/'+src.name
 proofs={n:row(F/n) for n in routes}
 patch+='source_scope_proof='+repr(row(home/'FORMAL_SCOPE.json'))+'\n'
 patch+='candidates=[]\nfor candidate in Path("/kaggle/input").rglob("FORMAL_SCOPE.json"):\n if candidate.is_file():\n  raw=candidate.read_bytes()\n  if len(raw)==source_scope_proof["bytes"] and hashlib.sha256(raw).hexdigest()==source_scope_proof["sha256"]:candidates.append(candidate.parent)\n'
 patch+='assert len(candidates)==1,"Exact accepted029 output mount absent or ambiguous before scientific calls"\nparent029=candidates[0]\n'
 patch+='routes030='+repr(routes)+'\nproofs030='+repr(proofs)+'\n'
 patch+='for name,route in routes030.items():\n raw=(parent029/route).read_bytes()\n proof=proofs030[name]\n assert len(raw)==proof["bytes"] and hashlib.sha256(raw).hexdigest()==proof["sha256"]\n dest=target/name\n dest.parent.mkdir(parents=True,exist_ok=True)\n dest.write_bytes(raw)\n'
 code+=patch+dispatch;ast.parse(code);nb['cells'][0]['source']=code.splitlines(True);nb['cells'][0]['id']='act030-real029-native-successor'
 put(P/'kernel/notebook.ipynb',nb);meta=read(BASE/'kernel/kernel-metadata.json');meta.update(id=REF,title=REF.split('/')[1],kernel_sources=[SOURCE]);put(P/'kernel/kernel-metadata.json',meta)
 put(P/'FREEZE.json',dict(status='ACT030_NEXT4_REAL029_NATIVE_FRONTIER_PREPARED_CPU_NOT_YET_VERIFIED',ref=REF,kernel_source=SOURCE,notebook=row(P/'kernel/notebook.ipynb'),metadata=row(P/'kernel/kernel-metadata.json'),payload=row(P/'delta_input/PAYLOAD.json'),parent_freeze=row(BASE/'FREEZE.json'),parent_acceptance=row(H.parent/'ACCEPTANCE029.json'),parent_inventory=oldfiles,frontier_files={p.relative_to(F).as_posix():row(p) for p in F.rglob('*') if p.is_file()},embedded_files={n:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for n,v in embedded.items()},mount_files=proofs,selected=science['global_next_four'],qualification_before=56,qualification_new_cap=4,partition_before=dict(accepted=52,unknown_no_replay=2,known_unexecuted=330),original_contract_sha256=a['contract_sha256'],original_budget_unchanged=True,provider_seconds=2400,source030=row(Path(__file__)),provider_mutations=0,provider_mount_verified=False,observed_epoch=time.time()))
 print('ACT030_PREPARED_NO_PROVIDER_CALL',flush=True)
def verify():
 stop();f=read(P/'FREEZE.json');assert f['source030']==row(Path(__file__))
 assert f['parent_acceptance']==row(H.parent/'ACCEPTANCE029.json')
 for k,n in [('notebook','kernel/notebook.ipynb'),('metadata','kernel/kernel-metadata.json'),('payload','delta_input/PAYLOAD.json')]:assert f[k]==row(P/n)
 for n,p in f['frontier_files'].items():assert row(P/'frontier_input'/n)==p
 meta=read(P/'kernel/kernel-metadata.json');assert meta['id']==REF and meta['kernel_sources']==[SOURCE] and meta['is_private']
 return f,meta

def fixture():
 f,meta=verify();T=P/'reconstructed001';assert not T.exists()
 payload=read(P/'delta_input/PAYLOAD.json');code=''.join(read(P/'kernel/notebook.ipynb')['cells'][0]['source'])
 # Adapt only machine paths. Every actual notebook hash gate remains executed.
 replacements=[('/kaggle/input/datasets/lotus30/doastra-act-cli-formal-20261101-input015',(A.parent/'formal_frontier002/prepared_formal015/flat_input').as_posix()),('/kaggle/input/datasets/lotus30/doastra-act-cli-formal-20261102-input022',(BASE/'input').as_posix()),('/kaggle/input/datasets/'+payload['source_packet_route']['dataset_ref'].rsplit('/',1)[0]+'/'+payload['source_packet_route']['filename'],(ROOT/'.runtime/act_continuation_20261027/recovery351/deployment003/launch002/input/RECOVERY351_PACKET.tar.bin').as_posix()),('Path('+repr(payload['input'])+')','Path('+repr(T.as_posix())+')'),('Path("/kaggle/input")','Path('+repr(Path(read(H.parent/'ACCEPTANCE029.json')['source_output_root']).parent.as_posix())+')')]
 for old,new in replacements:assert old in code,old;code=code.replace(old,new)
 from link_fixture import Materializer
 material=Materializer(ROOT,T,A.parent/'formal_frontier002/prepared_formal015/input',OLD,read(A/'c_staging/old022_delta/TRANSPORT.json'))
 for root in (BASE/'reconstructed001',P/'frontier_input',P/'delta_input'):
  for p in root.rglob('*'):
   if p.is_file():proof=row(p);material.index.setdefault((proof['bytes'],proof['sha256']),[]).append(p)
 original=subprocess.run;symlink=Path.symlink_to;calls=[]
 def intercept(args,**kwargs):calls.append(args);return subprocess.CompletedProcess(args,0)
 def link_to(path,source,*args,**kw):os.link(source,path)
 material.install();subprocess.run=intercept;Path.symlink_to=link_to
 try:exec(compile(code,'actual030_notebook','exec'),{})
 finally:material.restore();subprocess.run=original;Path.symlink_to=symlink
 assert len(calls)==1 and calls[0][2].endswith('entry.py')
 for n,proof in f['frontier_files'].items():assert row(T/n)==proof
 for n,proof in f['embedded_files'].items():assert row(T/n)==proof
 # Real accepted52, prospective runtime027: no synthetic science, no model hook.
 sys.path[:0]=[str(T),str(ROOT)]
 for name in ('batch','native','frontier','core_native','paired','frontier_legacy025','frontier_native026'):
  sys.modules.pop(name,None)
 import batch,native,frontier
 packet=T/'SOURCE_PACKET.tar.bin'
 import tarfile
 with tarfile.open(packet) as tf:plan=json.load(tf.extractfile('DEPLOYMENT003.json'))
 from research.act_continuation_20261027.recovery351.evidence import Evidence,ELIGIBLE
 evidence=Evidence(ROOT,plan['inheritance'])
 runtime_payload=copy.deepcopy(payload);runtime_payload['input']=str(T);runtime_payload['started_wall']=time.time()
 # scope_and_units consumes the actual deployed plan at root; all frozen source
 # packet files already exist identically in ROOT. Supply exact plan only in test root.
 admission=batch.validate_admission(runtime_payload)
 verified,costs,manifest=frontier.load(T,runtime_payload['frontier'],runtime_payload['frontier_acceptance'],evidence.value['contract'],ELIGIBLE,payload['source_packet']['sha256'],plan['source'])
 assert len(verified)==21 and ELIGIBLE[len(verified):len(verified)+4]==f['selected']
 # Full actual scope construction: point its one root plan read at frozen packet plan,
 # while keeping Evidence's actual project-root ownership and hash checks.
 original_read=__import__('research.pusht_formal_eval_20261024.ledger',fromlist=['read']).read
 import research.pusht_formal_eval_20261024.ledger as ledger_module
 def planned_read(path):
  if Path(path)==ROOT/'DEPLOYMENT003.json':return plan
  return original_read(path)
 ledger_module.read=planned_read
 try:scope,ev,selected=batch.scope_and_units(ROOT,runtime_payload,boot_file=H/'CPU_BOOT_ID.txt')
 finally:ledger_module.read=original_read
 assert selected==f['selected'] and scope['native_persistence_revision']['qualification_queries_before']==56
 scope['cpu_only']=True;scope['continuation_id']='act384-suffix-cpu030-real029';scope['deployment_identity']={};scope.pop('started_wall',None)
 # Use the existing CPU scope fixture shape for identity checks while preserving budgets.
 from research.act_continuation_20261027.recovery351.test_adapter import fixture as cpu_scope
 test=cpu_scope(evidence);test['budget']=scope['budget'];test['native_persistence_revision']=scope['native_persistence_revision']
 target=H/'cpu_ledger002';frontier.install(target,verified);native.install_preload()
 from research.act_continuation_20261027.recovery351 import adapter
 ledger,factory=adapter.preload(ROOT,test,target)
 assert ledger.summary()['counts']['NOT_RUN']==330 and ledger.summary()['counts']['UNKNOWN_OPEN_NO_REPLAY']==2 and ledger.next_unit()['id']==selected[0]
 from paired import initial_pairs
 pairs,pixels=initial_pairs(ledger);assert len(ledger.native_units)==4
 rejected=[]
 for unit in read(H.parent/'ACCEPTANCE029.json')['completed_units']+evidence.value['unknown']:
  try:ledger.open(unit)
  except (ValueError,AssertionError):rejected.append(unit)
  else:raise AssertionError('Accepted or UNKNOWN replay was admitted')
 result=dict(status='ACT030_ACTUAL_NOTEBOOK_PARENT88_FULL_BYTES_REAL52_NATIVE_CPU_PASS',freeze=row(P/'FREEZE.json'),notebook=f['notebook'],metadata=f['metadata'],payload=f['payload'],parent88_hashed_in_actual_notebook=True,all_reconstructed_files={p.relative_to(T).as_posix():row(p) for p in T.rglob('*') if p.is_file()},real_inherited31=31,real_legacy_frontier17=17,real_native029=4,partition_before=f['partition_before'],selected=selected,cumulative_qualification_before=56,qualification_new_cap=4,scope_budget=scope['budget'],prior_frontier_costs=costs,pair_groups=len(pairs),replay_rejections=rejected,worker_intercepted=True,scientific_calls=0,provider_mutations=0,provider_mount_verified=False,materializer_links=material.links,materializer_new_bytes=material.new_bytes,source_revision='EXACT_PREEXISTING_SUCCESSOR027_RUNTIME',observed_epoch=time.time())
 put(P/'VERIFICATION.json',result);print(json.dumps({k:v for k,v in result.items() if k!='all_reconstructed_files'}),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','verify','fixture']);args=ap.parse_args()
 if args.mode=='prepare':prepare()
 elif args.mode=='fixture':fixture()
 else:verify();print('ACT030_REHASH_PASS')

