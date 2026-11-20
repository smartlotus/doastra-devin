"""ACT031 bounded CPU preparation; embeds only new metadata/runtime in the notebook.
No provider calls. The accepted030 native frontier is consumed as the parent of a
new accepted031 native terminal frontier; runtime027 sources are reused literally
except frontier_native026.py, whose parent dispatch resolves a second accepted
native hop (accepted030 -> accepted029 -> legacy025) with every original check.
"""
import argparse,ast,copy,hashlib,importlib.util,json,os,subprocess,sys,time,uuid
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;ROOT=H.parents[3]
A=ROOT/'reports/three_lines_completion_20261031/act/recovery026_native';LEG=A/'input_visibility_diagnosis'
P=H/'prepared001';TX=H/'dispatch031'
REF='lotus30/doastra-act-t4-fp32-native-20261104-031'
SOURCE='lotus30/doastra-act-t4-fp32-native-20261104-030/1'
SOURCE029='lotus30/doastra-act-t4-fp32-native-20261104-029/1'
BASE=LEG/'transport029/prepared001';OLD=A.parent/'recovery025/frontier_candidate002'
P030=H.parent/'continuation003/prepared002';ACC030=H.parent/'continuation003/ACCEPTANCE030.json';ACC029=H.parent/'ACCEPTANCE029.json'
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
 a=read(ACC030);home=Path(a['source_output_root']);a029=read(ACC029);home029=Path(a029['source_output_root']);science=read(H/'SCIENCE030.json')
 assert a['formal_partition_after']==dict(accepted=56,unknown_no_replay=2,known_unexecuted=326) and a['known_qualification_queries_after']==60
 assert a029['formal_partition_after']==dict(accepted=52,unknown_no_replay=2,known_unexecuted=330) and a029['known_qualification_queries_after']==56
 # Whole accepted030 frontier package becomes parent025 of the new frontier, preserving layout.
 src030=P030/'frontier_input';assert src030.is_dir()
 for p in src030.rglob('*'):
  if p.is_file():link(p,F/'parent025'/p.relative_to(src030))
 for name in needed():assert (F/'parent025'/'parent025'/name).is_file(),name
 import native
 contract=read(home/'formal_work/evaluation/CONTRACT.json')
 for unit in a029['completed_units']:
  native.validate_commit(home029/'formal_work/evaluation/episodes'/native.digest(unit),contract,unit)
 for unit in a['completed_units']:
  d=home/'formal_work/evaluation/episodes'/native.digest(unit)
  native.validate_commit(d,contract,unit)
  for source in d.iterdir():
   assert source.is_file();link(source,F/'native026/episodes'/native.digest(unit)/source.name)
 for src,name in [(ACC030,'ACCEPTANCE030.json'),(home/'FORMAL_SCOPE.json','scope030.json'),(home/'formal_work/WORKER_TERMINAL.json','worker030.json'),(home/'FORMAL_TERMINAL.tar','terminal030.tar.bin')]:link(src,F/name)
 ref=lambda name:dict(path=name,**row(F/name))
 manifest=dict(schema='ACT026_NATIVE_TERMINAL_FRONTIER_V1',source_packet_sha256=read(OLD/'ROOT_ACCEPTANCE.json')['source_packet_sha256'],original_contract_sha256=a['contract_sha256'],original_unknown_replayed=False,parent_frontier=dict(path='FRONTIER030.json',**row(F/'parent025/FRONTIER030.json')),parent_acceptance=dict(path='ACCEPTANCE029.json',**row(F/'parent025/ACCEPTANCE029.json')),acceptance=ref('ACCEPTANCE030.json'),scope=ref('scope030.json'),worker_terminal=ref('worker030.json'),terminal_archive=ref('terminal030.tar.bin'),completed_units=a['completed_units'],qualification_queries_before_next_deployment=60)
 put(F/'FRONTIER031.json',manifest)
 runtime={n:BASE/'reconstructed001'/n for n in read(BASE/'delta_input/PAYLOAD.json')['runtime_sources']}
 runtime.update({p.name:p for p in (A/'successor027/runtime').glob('*.py')})
 runtime['frontier_native026.py']=H/'runtime031/frontier_native026.py'
 for name,src in runtime.items():link(src,P/'delta_input'/name)
 payload=copy.deepcopy(read(BASE/'delta_input/PAYLOAD.json'));old=payload['notebook_uuid'];nonce=str(uuid.uuid4())
 for k in ('root','home','input','output'):payload[k]=payload[k].replace(old.replace('-',''),nonce.replace('-',''))
 payload['notebook_uuid']=nonce;payload['config']['worker_base']=payload['root'];payload['native_delta_ref']='KERNEL_OUTPUT:'+SOURCE
 payload['runtime_sources']={n:row(s) for n,s in runtime.items()}
 payload['frontier']=dict(path='FRONTIER031.json',**row(F/'FRONTIER031.json'));payload['frontier_acceptance']=dict(path='ACCEPTANCE030.json',**row(F/'ACCEPTANCE030.json'))
 payload['formal_admission'].update(status='ROOT_FROZEN_NATIVE_BATCH027',notebook_uuid=nonce,known_qualification_query_spend=60,episodes=4,whole_case_wall_seconds=400,frontier_sha256=payload['frontier']['sha256'],frontier_acceptance_sha256=payload['frontier_acceptance']['sha256'])
 put(P/'delta_input/PAYLOAD.json',payload)
 nb=read(BASE/'kernel/notebook.ipynb');code=''.join(nb['cells'][0]['source']);lines=code.splitlines(True);assert lines[-1].startswith('subprocess.run(');dispatch=lines.pop();code=''.join(lines)
 old_input=read(BASE/'delta_input/PAYLOAD.json')['input'];assert code.count(repr(old_input))==1;code=code.replace(repr(old_input),repr(payload['input']))
 oldfiles=read(BASE/'VERIFICATION.json')['files']
 # Prove the old assembler really reconstructs all88 bytes before overlaying.
 patch='\nparent_inventory='+repr(oldfiles)+'\n'
 patch+='for name,proof in parent_inventory.items():\n raw=(target/name).read_bytes()\n assert len(raw)==proof["bytes"] and hashlib.sha256(raw).hexdigest()==proof["sha256"]\n'
 patch+='parent_paths='+repr(needed())+'\n'
 patch+='for name in parent_paths:\n dest=target/"parent025"/"parent025"/name\n dest.parent.mkdir(parents=True,exist_ok=True)\n dest.write_bytes((target/name).read_bytes())\n'
 embedded={n:(F/n).read_bytes() for n in ('FRONTIER031.json','ACCEPTANCE030.json','parent025/FRONTIER030.json','parent025/ACCEPTANCE029.json')}
 embedded.update({p.name:p.read_bytes() for p in (P/'delta_input').iterdir()})
 patch+='embedded031='+repr(embedded)+'\n'
 patch+='for name,value in embedded031.items():\n dest=target/name\n dest.parent.mkdir(parents=True,exist_ok=True)\n dest.write_bytes(value)\n'
 routes029={};routes030={}
 for unit in a029['completed_units']:
  for src in (F/'parent025/native026/episodes'/native.digest(unit)).iterdir():routes029['parent025/native026/episodes/'+native.digest(unit)+'/'+src.name]='formal_work/evaluation/episodes/'+native.digest(unit)+'/'+src.name
 for unit in a['completed_units']:
  for src in (F/'native026/episodes'/native.digest(unit)).iterdir():routes030['native026/episodes/'+native.digest(unit)+'/'+src.name]='formal_work/evaluation/episodes/'+native.digest(unit)+'/'+src.name
 routes029.update({'parent025/scope029.json':'FORMAL_SCOPE.json','parent025/worker029.json':'formal_work/WORKER_TERMINAL.json','parent025/terminal029.tar.bin':'FORMAL_TERMINAL.tar'})
 routes030.update({'scope030.json':'FORMAL_SCOPE.json','worker030.json':'formal_work/WORKER_TERMINAL.json','terminal030.tar.bin':'FORMAL_TERMINAL.tar'})
 proofs={n:row(F/n) for n in list(routes029)+list(routes030)}
 patch+='source_scope_proofs='+repr({'parent029':row(F/'parent025/scope029.json'),'parent030':row(F/'scope030.json')})+'\n'
 patch+='found={"parent029":[],"parent030":[]}\nfor candidate in Path("/kaggle/input").rglob("FORMAL_SCOPE.json"):\n if candidate.is_file():\n  raw=candidate.read_bytes()\n  for label,proof in source_scope_proofs.items():\n   if len(raw)==proof["bytes"] and hashlib.sha256(raw).hexdigest()==proof["sha256"]:found[label].append(candidate.parent)\n'
 patch+='assert all(len(v)==1 for v in found.values()),"Exact accepted parent029/parent030 outputs absent or ambiguous before scientific calls"\nparent029=found["parent029"][0];parent030=found["parent030"][0]\n'
 patch+='routes029='+repr(routes029)+'\nroutes030='+repr(routes030)+'\nproofs031='+repr(proofs)+'\n'
 patch+='for base,route_map in ((parent029,routes029),(parent030,routes030)):\n for name,route in route_map.items():\n  raw=(base/route).read_bytes()\n  proof=proofs031[name]\n  assert len(raw)==proof["bytes"] and hashlib.sha256(raw).hexdigest()==proof["sha256"]\n  dest=target/name\n  dest.parent.mkdir(parents=True,exist_ok=True)\n  dest.write_bytes(raw)\n'
 code+=patch+dispatch;ast.parse(code);nb['cells'][0]['source']=code.splitlines(True);nb['cells'][0]['id']='act031-real030-native-successor'
 put(P/'kernel/notebook.ipynb',nb);meta=read(BASE/'kernel/kernel-metadata.json');meta.update(id=REF,title=REF.split('/')[1],kernel_sources=[SOURCE029,SOURCE]);put(P/'kernel/kernel-metadata.json',meta)
 put(P/'FREEZE.json',dict(status='ACT031_NEXT4_REAL030_NATIVE_FRONTIER_PREPARED_CPU_NOT_YET_VERIFIED',ref=REF,kernel_sources=[SOURCE029,SOURCE],kernel_source=SOURCE,kernel_source_parent=SOURCE029,notebook=row(P/'kernel/notebook.ipynb'),metadata=row(P/'kernel/kernel-metadata.json'),payload=row(P/'delta_input/PAYLOAD.json'),parent_freeze=row(BASE/'FREEZE.json'),parent_acceptance=row(ACC030),grandparent_acceptance=row(ACC029),parent_inventory=oldfiles,frontier_files={p.relative_to(F).as_posix():row(p) for p in F.rglob('*') if p.is_file()},embedded_files={n:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for n,v in embedded.items()},mount_files=proofs,selected=science['global_next_four'],qualification_before=60,qualification_new_cap=4,partition_before=dict(accepted=56,unknown_no_replay=2,known_unexecuted=326),original_contract_sha256=a['contract_sha256'],original_budget_unchanged=True,provider_seconds=2400,source031=row(Path(__file__)),runtime_sources={n:row(s) for n,s in runtime.items()},runtime027_frontier_extension='frontier_native026.py resolves a second accepted native parent; all other runtime027 sources byte-identical',provider_mutations=0,provider_mount_verified=False,observed_epoch=time.time()))
 print('ACT031_PREPARED_NO_PROVIDER_CALL',flush=True)
def verify():
 stop();f=read(P/'FREEZE.json');assert f['source031']==row(Path(__file__))
 assert f['parent_acceptance']==row(ACC030)
 for k,n in [('notebook','kernel/notebook.ipynb'),('metadata','kernel/kernel-metadata.json'),('payload','delta_input/PAYLOAD.json')]:assert f[k]==row(P/n)
 for n,p in f['frontier_files'].items():assert row(P/'frontier_input'/n)==p
 for n,p in f['embedded_files'].items():assert any(path.is_file() and row(path)==p for path in (P/'frontier_input'/n,P/'delta_input'/n))
 meta=read(P/'kernel/kernel-metadata.json');assert meta['id']==REF and meta['kernel_sources']==[SOURCE029,SOURCE] and meta['is_private']
 assert f['selected']==read(H/'SCIENCE030.json')['global_next_four']
 return f,meta

def fixture():
 f,meta=verify();T=P/'reconstructed001';assert not T.exists()
 payload=read(P/'delta_input/PAYLOAD.json');code=''.join(read(P/'kernel/notebook.ipynb')['cells'][0]['source'])
 a=read(ACC030);a029=read(ACC029);home=Path(a['source_output_root']);home029=Path(a029['source_output_root'])
 # Local read-only mounts mirror exactly what the deployed notebook finds under /kaggle/input.
 M=P/'fixture_mounts';assert not M.exists()
 for src,dst in ((home029,M/'parent029'),(home,M/'parent030')):
  for p in src.rglob('*'):
   if p.is_file():link(p,dst/p.relative_to(src))
 # Adapt only machine paths. Every actual notebook hash gate remains executed.
 replacements=[('/kaggle/input/datasets/lotus30/doastra-act-cli-formal-20261101-input015',(A.parent/'formal_frontier002/prepared_formal015/flat_input').as_posix()),('/kaggle/input/datasets/lotus30/doastra-act-cli-formal-20261102-input022',(BASE/'input').as_posix()),('/kaggle/input/datasets/'+payload['source_packet_route']['dataset_ref'].rsplit('/',1)[0]+'/'+payload['source_packet_route']['filename'],(ROOT/'.runtime/act_continuation_20261027/recovery351/deployment003/launch002/input/RECOVERY351_PACKET.tar.bin').as_posix()),('Path('+repr(payload['input'])+')','Path('+repr(T.as_posix())+')'),('Path("/kaggle/input")','Path('+repr(M.as_posix())+')')]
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
 try:exec(compile(code,'actual031_notebook','exec'),{})
 finally:material.restore();subprocess.run=original;Path.symlink_to=symlink
 assert len(calls)==1 and calls[0][2].endswith('entry.py')
 for n,proof in f['frontier_files'].items():assert row(T/n)==proof
 for n,proof in f['embedded_files'].items():assert row(T/n)==proof
 # Real accepted60 frontier, prospective runtime027: no synthetic science, no model hook.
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
 assert len(verified)==25 and ELIGIBLE[len(verified):len(verified)+4]==f['selected']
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
 assert selected==f['selected'] and scope['native_persistence_revision']['qualification_queries_before']==60
 scope['cpu_only']=True;scope['continuation_id']='act384-suffix-cpu031-real030';scope['deployment_identity']={};scope.pop('started_wall',None)
 # Use the existing CPU scope fixture shape for identity checks while preserving budgets.
 from research.act_continuation_20261027.recovery351.test_adapter import fixture as cpu_scope
 test=cpu_scope(evidence);test['budget']=scope['budget'];test['native_persistence_revision']=scope['native_persistence_revision']
 target=H/'cpu_ledger001';installer=Materializer(ROOT,target,A.parent/'formal_frontier002/prepared_formal015/input',OLD,read(A/'c_staging/old022_delta/TRANSPORT.json'))
 for root in (T,H.parent/'continuation003/cpu_ledger002'):
  for p in root.rglob('*'):
   if p.is_file():proof=row(p);installer.index.setdefault((proof['bytes'],proof['sha256']),[]).append(p)
 installer.install()
 try:
  frontier.install(target,verified);native.install_preload()
  from research.act_continuation_20261027.recovery351 import adapter
  ledger,factory=adapter.preload(ROOT,test,target)
 finally:installer.restore()
 assert ledger.summary()['counts']['NOT_RUN']==326 and ledger.summary()['counts']['UNKNOWN_OPEN_NO_REPLAY']==2 and ledger.next_unit()['id']==selected[0]
 from paired import initial_pairs
 pairs,pixels=initial_pairs(ledger);assert len(ledger.native_units)==8
 rejected=[]
 for unit in a029['completed_units']+a['completed_units']+evidence.value['unknown']:
  try:ledger.open(unit)
  except (ValueError,AssertionError):rejected.append(unit)
  else:raise AssertionError('Accepted or UNKNOWN replay was admitted')
 result=dict(status='ACT031_ACTUAL_NOTEBOOK_PARENT_FULL_BYTES_REAL60_NATIVE_CPU_PASS',freeze=row(P/'FREEZE.json'),notebook=f['notebook'],metadata=f['metadata'],payload=f['payload'],parent88_hashed_in_actual_notebook=True,all_reconstructed_files={p.relative_to(T).as_posix():row(p) for p in T.rglob('*') if p.is_file()},real_inherited31=31,real_legacy_frontier17=17,real_native029=4,real_native030=4,partition_before=f['partition_before'],selected=selected,cumulative_qualification_before=60,qualification_new_cap=4,scope_budget=scope['budget'],prior_frontier_costs=costs,pair_groups=len(pairs),replay_rejections=rejected,worker_intercepted=True,scientific_calls=0,provider_mutations=0,provider_mount_verified=False,materializer_links=material.links,materializer_new_bytes=material.new_bytes,install_links=installer.links,source_revision='EXACT_PREEXISTING_SUCCESSOR027_RUNTIME_PLUS_NESTED_PARENT_DISPATCH',observed_epoch=time.time())
 put(P/'VERIFICATION.json',result);print(json.dumps({k:v for k,v in result.items() if k!='all_reconstructed_files'}),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','verify','fixture']);args=ap.parse_args()
 if args.mode=='prepare':prepare()
 elif args.mode=='fixture':fixture()
 else:verify();print('ACT031_REHASH_PASS')
