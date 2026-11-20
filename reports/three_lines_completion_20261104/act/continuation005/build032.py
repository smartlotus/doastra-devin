"""Build and check the exact ACT032 successor without provider calls."""
import argparse,ast,copy,hashlib,json,os,re,shutil,subprocess,sys,time,uuid
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;ROOT=H.parents[3]
PREV=H.parent/'continuation004';P031=PREV/'prepared001'
sys.path[:0]=[str(PREV)]
from build031 import A,LEG,BASE,OLD,ACC029,ACC030,read,row,put,needed,link
P=H/'prepared001';TX=H/'dispatch032';ACC031=PREV/'ACCEPTANCE031.json'
REF='lotus30/doastra-act-t4-fp32-native-20261104-032'
SOURCE=REF[:-3]+'031/1'
PARTITION=dict(accepted=60,unknown_no_replay=2,known_unexecuted=322)
def stop():
 assert not any(p.exists() for p in (ROOT/'STOP',A/'STOP',LEG/'STOP',PREV/'STOP',H/'STOP',P/'STOP'))
def prepare():
 stop();assert not P.exists()
 a=read(ACC031);assert a['remote_terminal_verified'] and a['identity']['provider_status']=='COMPLETE'
 assert a['formal_partition_after']==PARTITION and a['known_qualification_queries_after']==64
 assert len(a['completed_units'])==4
 home=Path(a['source_output_root']).resolve()
 scope_names=[n for n in a['raw_files'] if n.count('/')==1 and n.endswith('/FORMAL_SCOPE.json')]
 assert scope_names==[home.name+'/FORMAL_SCOPE.json']
 from research.act_continuation_20261027.recovery351.evidence import ELIGIBLE
 selected=ELIGIBLE[29:33];assert selected==read(H/'SCIENCE031.json')['global_next_four']
 assert a['completed_units']==ELIGIBLE[25:29] and a['original_unknown_no_replay']==['2036103200/home/24_7101','2036103204/home/24_7101']
 sys.path.insert(0,str(P031/'reconstructed001'))
 import native
 contract=read(home/'formal_work/evaluation/CONTRACT.json')
 routes031={'scope031.json':'FORMAL_SCOPE.json','worker031.json':'formal_work/WORKER_TERMINAL.json','terminal031.tar.bin':'FORMAL_TERMINAL.tar'}
 for unit in a['completed_units']:
  rel='formal_work/evaluation/episodes/'+native.digest(unit)
  native.validate_commit(home/rel,contract,unit)
  for src in (home/rel).iterdir():
   assert src.is_file()
   routes031['native026/episodes/'+native.digest(unit)+'/'+src.name]=rel+'/'+src.name
 prior=read(P031/'FREEZE.json')
 assert read(P031/'VERIFICATION.json')['freeze']==row(P031/'FREEZE.json')
 assert prior['notebook']==row(P031/'kernel/notebook.ipynb')
 P.mkdir();(P/'kernel').mkdir();(P/'delta_input').mkdir();F=P/'frontier_input';F.mkdir()
 assert shutil.disk_usage(P).free>sum(a['raw_files'][home.name+'/'+src]['bytes'] for src in routes031.values())+256*1024**2
 for name,proof in prior['frontier_files'].items():
  src=P031/'frontier_input'/name;assert row(src)==proof;link(src,F/'parent025'/name)
 for name,source in routes031.items():
  src=home/source;assert src.resolve().is_relative_to(home)
  proof=a['raw_files'][home.name+'/'+source]
  assert row(src)==proof
  dest=F/name;dest.parent.mkdir(parents=True,exist_ok=True)
  # E -> C has no hardlink support. Make a single verified copy here.
  shutil.copyfile(src,dest);assert row(dest)==proof
 link(ACC031,F/'ACCEPTANCE031.json')
 ref=lambda name:dict(path=name,**row(F/name))
 put(F/'FRONTIER032.json',dict(schema='ACT026_NATIVE_TERMINAL_FRONTIER_V1',source_packet_sha256=read(OLD/'ROOT_ACCEPTANCE.json')['source_packet_sha256'],original_contract_sha256=a['contract_sha256'],original_unknown_replayed=False,parent_frontier=dict(path='FRONTIER031.json',**row(F/'parent025/FRONTIER031.json')),parent_acceptance=dict(path='ACCEPTANCE030.json',**row(F/'parent025/ACCEPTANCE030.json')),acceptance=ref('ACCEPTANCE031.json'),scope=ref('scope031.json'),worker_terminal=ref('worker031.json'),terminal_archive=ref('terminal031.tar.bin'),completed_units=a['completed_units'],qualification_queries_before_next_deployment=64))
 payload=copy.deepcopy(read(P031/'delta_input/PAYLOAD.json'))
 runtime={name:P031/'delta_input'/name for name in payload['runtime_sources']}
 runtime['frontier_native026.py']=H/'runtime032/frontier_native026.py'
 for name,src in runtime.items():link(src,P/'delta_input'/name)
 nonce=str(uuid.uuid4());old=payload['notebook_uuid'];old_input=payload['input']
 for k in ('root','home','input','output'):payload[k]=payload[k].replace(old.replace('-',''),nonce.replace('-',''))
 payload['notebook_uuid']=nonce;payload['config']['worker_base']=payload['root'];payload['native_delta_ref']='KERNEL_OUTPUT:'+SOURCE
 payload['runtime_sources']={n:row(s) for n,s in runtime.items()}
 payload['frontier']=ref('FRONTIER032.json');payload['frontier_acceptance']=ref('ACCEPTANCE031.json')
 payload['formal_admission'].update(notebook_uuid=nonce,known_qualification_query_spend=64,frontier_sha256=payload['frontier']['sha256'],frontier_acceptance_sha256=payload['frontier_acceptance']['sha256'])
 put(P/'delta_input/PAYLOAD.json',payload)
 nb=read(P031/'kernel/notebook.ipynb')
 lines=''.join(nb['cells'][0]['source']).splitlines(True);dispatch=lines.pop()
 assert dispatch.startswith('subprocess.run(')
 code=''.join(lines);assert code.count(repr(old_input))==1;code=code.replace(repr(old_input),repr(payload['input']))
 code=code[:code.index('\nembedded031=')]
 code=code.replace('dest=target/"parent025"/"parent025"/name','dest=target/"parent025"/"parent025"/"parent025"/name')
 original=''.join(nb['cells'][0]['source'])
 routes={}
 for rev in (29,30):
  match=re.search(r'^routes0'+str(rev)+r'=(.+)$',original,re.M);assert match
  routes['parent0'+str(rev)]={'parent025/'+name:route for name,route in ast.literal_eval(match[1]).items()}
 routes['parent031']=routes031
 embedded={p.relative_to(F).as_posix():p.read_bytes() for p in F.rglob('*.json') if p.name.startswith(('FRONTIER','ACCEPTANCE')) and 'native026' not in p.parts}
 embedded.update({p.name:p.read_bytes() for p in (P/'delta_input').iterdir()})
 proofs={name:row(F/name) for route in routes.values() for name in route}
 scopes={label:proofs[next(name for name,src in route.items() if src=='FORMAL_SCOPE.json')] for label,route in routes.items()}
 code+='\nembedded032='+repr(embedded)+'\n'
 code+='for name,value in embedded032.items():\n dest=target/name\n dest.parent.mkdir(parents=True,exist_ok=True)\n dest.write_bytes(value)\n'
 code+='routes='+repr(routes)+'\nproofs='+repr(proofs)+'\nsource_scope_proofs='+repr(scopes)+'\n'
 code+='''found={label:[] for label in routes}
for candidate in Path("/kaggle/input").rglob("FORMAL_SCOPE.json"):
 if candidate.is_file():
  raw=candidate.read_bytes()
  for label,proof in source_scope_proofs.items():
   if len(raw)==proof["bytes"] and hashlib.sha256(raw).hexdigest()==proof["sha256"]:found[label].append(candidate.parent)
assert all(len(v)==1 for v in found.values()),"Exact accepted ACT029/030/031 inputs absent or ambiguous before scientific calls"
for label,route_map in routes.items():
 for name,route in route_map.items():
  raw=(found[label][0]/route).read_bytes()
  proof=proofs[name]
  assert len(raw)==proof["bytes"] and hashlib.sha256(raw).hexdigest()==proof["sha256"]
  dest=target/name
  dest.parent.mkdir(parents=True,exist_ok=True)
  dest.write_bytes(raw)
'''
 code+=dispatch;ast.parse(code);nb['cells'][0]['source']=code.splitlines(True);nb['cells'][0]['id']='act032-real031-native-successor'
 put(P/'kernel/notebook.ipynb',nb);meta=read(P031/'kernel/kernel-metadata.json')
 meta.update(id=REF,title=REF.split('/')[1],kernel_sources=[*meta['kernel_sources'],SOURCE]);put(P/'kernel/kernel-metadata.json',meta)
 put(P/'FREEZE.json',dict(status='ACT032_NEXT4_REAL031_NATIVE_FRONTIER_PREPARED_CPU_NOT_YET_VERIFIED',ref=REF,kernel_sources=meta['kernel_sources'],kernel_source=SOURCE,notebook=row(P/'kernel/notebook.ipynb'),metadata=row(P/'kernel/kernel-metadata.json'),payload=row(P/'delta_input/PAYLOAD.json'),parent_freeze=row(P031/'FREEZE.json'),parent_acceptance=row(ACC031),frontier_files={p.relative_to(F).as_posix():row(p) for p in F.rglob('*') if p.is_file()},embedded_files={n:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for n,v in embedded.items()},mount_files=proofs,routes=routes,selected=selected,qualification_before=64,qualification_new_cap=4,partition_before=PARTITION,original_contract_sha256=a['contract_sha256'],original_budget_unchanged=True,provider_seconds=2400,source032=row(Path(__file__)),runtime_sources=payload['runtime_sources'],runtime_change='admit Root ACT031 terminal acceptance label in recursive consumer',cross_volume_copy_bytes=sum(proofs[n]['bytes'] for n in routes031),provider_mutations=0,provider_mount_verified=False,observed_epoch=time.time()))
 print('ACT032_PREPARED_NO_PROVIDER_CALL',flush=True)

def verify():
 stop();f=read(P/'FREEZE.json')
 assert f['source032']==row(Path(__file__)) and f['parent_acceptance']==row(ACC031) and f['parent_freeze']==row(P031/'FREEZE.json')
 for k,n in [('notebook','kernel/notebook.ipynb'),('metadata','kernel/kernel-metadata.json'),('payload','delta_input/PAYLOAD.json')]:assert f[k]==row(P/n)
 for n,p in f['frontier_files'].items():assert row(P/'frontier_input'/n)==p
 for n,p in f['embedded_files'].items():assert any(path.is_file() and row(path)==p for path in (P/'frontier_input'/n,P/'delta_input'/n))
 meta=read(P/'kernel/kernel-metadata.json')
 assert meta['id']==REF and meta['kernel_sources']==f['kernel_sources']==[*read(P031/'kernel/kernel-metadata.json')['kernel_sources'],SOURCE] and meta['is_private']
 assert f['selected']==read(H/'SCIENCE031.json')['global_next_four']
 return f,meta

def fixture():
 f,meta=verify();T=P/'reconstructed001';assert not T.exists()
 payload=read(P/'delta_input/PAYLOAD.json');code=''.join(read(P/'kernel/notebook.ipynb')['cells'][0]['source'])
 
 # Local read-only mounts mirror exactly what the deployed notebook finds under /kaggle/input.
 M=P/'fixture_mounts';assert not M.exists()
 for label,routes in f['routes'].items():
  for dst,src in routes.items():link(P/'frontier_input'/dst,M/label/src)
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
 try:exec(compile(code,'actual032_notebook','exec'),{})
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
 assert len(verified)==29 and ELIGIBLE[len(verified):len(verified)+4]==f['selected']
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
 assert selected==f['selected'] and scope['native_persistence_revision']['qualification_queries_before']==64
 scope['cpu_only']=True;scope['continuation_id']='act384-suffix-cpu032-real031';scope['deployment_identity']={};scope.pop('started_wall',None)
 # Use the existing CPU scope fixture shape for identity checks while preserving budgets.
 from research.act_continuation_20261027.recovery351.test_adapter import fixture as cpu_scope
 test=cpu_scope(evidence);test['budget']=scope['budget'];test['native_persistence_revision']=scope['native_persistence_revision']
 target=H/'cpu_ledger001';installer=Materializer(ROOT,target,A.parent/'formal_frontier002/prepared_formal015/input',OLD,read(A/'c_staging/old022_delta/TRANSPORT.json'))
 for root in (T,H.parent/'continuation004/cpu_ledger001'):
  for p in root.rglob('*'):
   if p.is_file():proof=row(p);installer.index.setdefault((proof['bytes'],proof['sha256']),[]).append(p)
 installer.install()
 try:
  frontier.install(target,verified);native.install_preload()
  from research.act_continuation_20261027.recovery351 import adapter
  ledger,factory=adapter.preload(ROOT,test,target)
 finally:installer.restore()
 assert ledger.summary()['counts']['NOT_RUN']==322 and ledger.summary()['counts']['UNKNOWN_OPEN_NO_REPLAY']==2 and ledger.next_unit()['id']==selected[0]
 from paired import initial_pairs
 pairs,pixels=initial_pairs(ledger);assert len(ledger.native_units)==12
 rejected=[]
 for unit in list(verified)[-12:]+evidence.value['unknown']:
  try:ledger.open(unit)
  except (ValueError,AssertionError):rejected.append(unit)
  else:raise AssertionError('Accepted or UNKNOWN replay was admitted')
 result=dict(status='ACT032_ACTUAL_NOTEBOOK_PARENT_FULL_BYTES_REAL64_NATIVE_CPU_PASS',freeze=row(P/'FREEZE.json'),notebook=f['notebook'],metadata=f['metadata'],payload=f['payload'],parent88_hashed_in_actual_notebook=True,all_reconstructed_files={p.relative_to(T).as_posix():row(p) for p in T.rglob('*') if p.is_file()},real_inherited31=31,real_legacy_frontier17=17,real_native029=4,real_native030=4,real_native031=4,partition_before=f['partition_before'],selected=selected,cumulative_qualification_before=64,qualification_new_cap=4,scope_budget=scope['budget'],prior_frontier_costs=costs,pair_groups=len(pairs),replay_rejections=rejected,worker_intercepted=True,scientific_calls=0,provider_mutations=0,provider_mount_verified=False,materializer_links=material.links,materializer_new_bytes=material.new_bytes,install_links=installer.links,source_revision='REUSE_ACT031_RECURSIVE_RUNTIME_WITH_ACT031_ACCEPTANCE_LABEL',observed_epoch=time.time())
 put(P/'VERIFICATION.json',result);print(json.dumps({k:v for k,v in result.items() if k!='all_reconstructed_files'}),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','verify','fixture']);args=ap.parse_args()
 if args.mode=='prepare':prepare()
 elif args.mode=='fixture':fixture()
 else:verify();print('ACT032_REHASH_PASS')
