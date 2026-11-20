"""Build and check the exact ACT034 successor without provider calls."""
import argparse,ast,copy,hashlib,json,os,re,shutil,subprocess,sys,time,uuid
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;ROOT=H.parents[3]
PREV=H.parent/'continuation006';P033=PREV/'prepared001'
sys.path[:0]=[str(PREV)]
from build033 import A,LEG,BASE,OLD,ACC029,ACC030,ACC031,ACC032,read,row,put,link
P=H/'prepared001';BACKING=Path('E:/doastraforgpt_three_lines_20261101/act_finite_chain_scratch/act034_exact001');TX=H/'dispatch034';ACC033=PREV/'ACCEPTANCE033.json'
REF='lotus30/doastra-act-t4-fp32-native-20261104-034'
SOURCE=REF[:-3]+'033/1'
QUALIFICATION_BEFORE=72
QUALIFICATION_CAP=4
INHERITED_COUNT=31
LEGACY_FRONTIER_COUNT=17
CPU_PASS='ACT034_ACTUAL_NOTEBOOK_PARENT_FULL_BYTES_REAL72_NATIVE_CPU_PASS'
UNKNOWN=['2036103200/home/24_7101','2036103204/home/24_7101']
def stop():
 assert not any(p.exists() for p in (ROOT/'STOP',A/'STOP',LEG/'STOP',PREV/'STOP',H/'STOP',P/'STOP',BACKING/'STOP'))
def accepted_prefix(acceptance, prior):
 from research.act_continuation_20261027.recovery351.evidence import ELIGIBLE
 assert acceptance['status']=='ROOT_ACT033_EXACT_TERMINAL_NATIVE_EPISODES_VERIFIED'
 assert acceptance['remote_terminal_verified'] and acceptance['identity']['provider_status']=='COMPLETE'
 assert acceptance['identity']['ref']==SOURCE.rsplit('/',1)[0] and acceptance['identity']['version']==1
 assert acceptance['known_qualification_queries_after']==QUALIFICATION_BEFORE
 assert acceptance['contract_sha256']==prior['original_contract_sha256']
 assert acceptance['original_unknown_no_replay']==UNKNOWN
 assert prior['qualification_before']+prior['qualification_new_cap']==QUALIFICATION_BEFORE
 before=prior['partition_before']['accepted']-INHERITED_COUNT
 previous_batch=ELIGIBLE[before:before+QUALIFICATION_CAP]
 assert prior['selected']==previous_batch
 committed=acceptance['completed_units']
 assert len(committed)<=len(previous_batch) and committed==previous_batch[:len(committed)]
 assert acceptance['next_units']==previous_batch[len(committed):]
 consumed=before+len(committed)
 partition=dict(accepted=INHERITED_COUNT+consumed,unknown_no_replay=2,known_unexecuted=len(ELIGIBLE)-consumed)
 assert partition==acceptance['formal_partition_after']
 selected=ELIGIBLE[consumed:consumed+QUALIFICATION_CAP]
 assert len(selected)==QUALIFICATION_CAP
 return partition,selected

def check_parent_routes(prior):
 notebook=P033/'kernel/notebook.ipynb'
 assert prior['notebook']==row(notebook)
 source=''.join(read(notebook)['cells'][0]['source'])
 tree=ast.parse(source)
 def literal(name):
  assignments=[node.value for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id==name for target in node.targets)]
  assert len(assignments)==1,name
  return ast.literal_eval(assignments[0])
 routes=prior['routes']
 assert routes==literal('routes') and prior['mount_files']==literal('proofs')
 source_numbers=[ref.split('/')[1].rsplit('-',1)[-1] for ref in prior['kernel_sources']]
 assert list(routes)==['parent'+number for number in source_numbers]
 scopes={}
 destinations=set()
 for label,route in routes.items():
  assert len(route.values())==len(set(route.values()))
  scope_dest=[name for name,source in route.items() if source=='FORMAL_SCOPE.json']
  assert len(scope_dest)==1
  scopes[label]=prior['mount_files'][scope_dest[0]]
  for name in route:
   assert name not in destinations and prior['frontier_files'][name]==prior['mount_files'][name]
   destinations.add(name)
 assert destinations==set(prior['mount_files']) and scopes==literal('source_scope_proofs')
 assert len({proof['sha256'] for proof in scopes.values()})==len(scopes)

def verify_parent_receipt(acceptance, prepared, save_response, verify_output):
 """Recompute the predecessor's terminal acceptance against collected originals."""
 assert acceptance['transport_freeze']==row(prepared/'FREEZE.json')
 saved=read(save_response)
 identity=acceptance['identity']
 assert saved['versionNumber']==identity['version']==1
 assert saved['kernelId']==identity['kernel_id']
 assert saved['ref'].removeprefix('/code/')==identity['ref']
 collection=Path(acceptance['collection']['path']).resolve()
 assert acceptance['collection']==dict(path=str(collection),**row(collection))
 actual=verify_output(collection.parent)
 assert {k:v for k,v in actual.items() if k!='observed_epoch'}=={
  k:v for k,v in acceptance.items() if k not in ('observed_epoch','transport_revision','transport_freeze')}

def stage(source,destination):
 destination.parent.mkdir(parents=True,exist_ok=True)
 if source.drive.casefold()==destination.drive.casefold():
  link(source,destination)
 else:
  assert not destination.exists()
  shutil.copyfile(source,destination)

def prepare():
 stop();assert not P.exists() and not BACKING.exists()
 a=read(ACC033);prior=read(P033/'FREEZE.json')
 partition,selected=accepted_prefix(a,prior)
 assert a['identity']['kernel_id']==143010962
 from accept033 import verify as verify033
 verify_parent_receipt(a,P033,PREV/'dispatch033/save/SAVE_RESPONSE.json',verify033)
 check_parent_routes(prior)
 home=Path(a['source_output_root']).resolve()
 scope_names=[n for n in a['raw_files'] if n.count('/')==1 and n.endswith('/FORMAL_SCOPE.json')]
 assert scope_names==[home.name+'/FORMAL_SCOPE.json']
 sys.path.insert(0,str(P033/'reconstructed001'))
 import native
 contract=read(home/'formal_work/evaluation/CONTRACT.json')
 routes033={'scope033.json':'FORMAL_SCOPE.json','worker033.json':'formal_work/WORKER_TERMINAL.json','terminal033.tar.bin':'FORMAL_TERMINAL.tar'}
 for unit in a['completed_units']:
  rel='formal_work/evaluation/episodes/'+native.digest(unit)
  native.validate_commit(home/rel,contract,unit)
  for src in (home/rel).iterdir():
   assert src.is_file()
   routes033['native026/episodes/'+native.digest(unit)+'/'+src.name]=rel+'/'+src.name
 assert read(P033/'VERIFICATION.json')['freeze']==row(P033/'FREEZE.json')
 assert prior['notebook']==row(P033/'kernel/notebook.ipynb')
 assert shutil.disk_usage(BACKING.parent).free>4*1024**3
 P.mkdir();(P/'kernel').mkdir();(P/'delta_input').mkdir()
 BACKING.mkdir();F=BACKING/'frontier_input';F.mkdir()
 for name,proof in prior['frontier_files'].items():
  src=P033/'frontier_input'/name;assert row(src)==proof;stage(src,F/'parent025'/name)
 for name,source in routes033.items():
  src=home/source;assert src.resolve().is_relative_to(home)
  proof=a['raw_files'][home.name+'/'+source]
  assert row(src)==proof
  dest=F/name;dest.parent.mkdir(parents=True,exist_ok=True)
  stage(src,dest);assert row(dest)==proof
 stage(ACC033.resolve(),F/'ACCEPTANCE033.json')
 ref=lambda name:dict(path=name,**row(F/name))
 put(F/'FRONTIER034.json',dict(schema='ACT026_NATIVE_TERMINAL_FRONTIER_V1',source_packet_sha256=read(OLD/'ROOT_ACCEPTANCE.json')['source_packet_sha256'],original_contract_sha256=a['contract_sha256'],original_unknown_replayed=False,parent_frontier=dict(path='FRONTIER033.json',**row(F/'parent025/FRONTIER033.json')),parent_acceptance=dict(path='ACCEPTANCE032.json',**row(F/'parent025/ACCEPTANCE032.json')),acceptance=ref('ACCEPTANCE033.json'),scope=ref('scope033.json'),worker_terminal=ref('worker033.json'),terminal_archive=ref('terminal033.tar.bin'),completed_units=a['completed_units'],qualification_queries_before_next_deployment=QUALIFICATION_BEFORE))
 payload=copy.deepcopy(read(P033/'delta_input/PAYLOAD.json'))
 runtime={name:P033/'delta_input'/name for name in payload['runtime_sources']}
 runtime['frontier_native026.py']=H/'runtime034/frontier_native026.py'
 for name,src in runtime.items():link(src,P/'delta_input'/name)
 nonce=str(uuid.uuid4());old=payload['notebook_uuid'];old_input=payload['input']
 for k in ('root','home','input','output'):payload[k]=payload[k].replace(old.replace('-',''),nonce.replace('-',''))
 payload['notebook_uuid']=nonce;payload['config']['worker_base']=payload['root'];payload['native_delta_ref']='KERNEL_OUTPUT:'+SOURCE
 payload['runtime_sources']={n:row(s) for n,s in runtime.items()}
 payload['frontier']=ref('FRONTIER034.json');payload['frontier_acceptance']=ref('ACCEPTANCE033.json')
 payload['formal_admission'].update(notebook_uuid=nonce,known_qualification_query_spend=QUALIFICATION_BEFORE,frontier_sha256=payload['frontier']['sha256'],frontier_acceptance_sha256=payload['frontier_acceptance']['sha256'])
 put(P/'delta_input/PAYLOAD.json',payload)
 nb=read(P033/'kernel/notebook.ipynb')
 lines=''.join(nb['cells'][0]['source']).splitlines(True);dispatch=lines.pop()
 assert dispatch.startswith('subprocess.run(')
 code=''.join(lines);assert code.count(repr(old_input))==1;code=code.replace(repr(old_input),repr(payload['input']))
 assert '\nembedded033=' in code
 code=code[:code.index('\nembedded033=')]
 legacy_routes=re.findall(r'^ +dest=target(?:/"parent025")+/name$',code,re.MULTILINE)
 assert len(legacy_routes)==1
 legacy_dest=legacy_routes[0]
 code=code.replace(legacy_dest,legacy_dest.removesuffix('/name')+'/"parent025"/name')
 routes={label:{'parent025/'+name:source for name,source in route.items()} for label,route in prior['routes'].items()}
 routes['parent033']=routes033
 embedded={p.relative_to(F).as_posix():p.read_bytes() for p in F.rglob('*.json') if p.name.startswith(('FRONTIER','ACCEPTANCE')) and 'native026' not in p.parts}
 embedded.update({p.name:p.read_bytes() for p in (P/'delta_input').iterdir()})
 proofs={name:row(F/name) for route in routes.values() for name in route}
 scopes={label:proofs[next(name for name,src in route.items() if src=='FORMAL_SCOPE.json')] for label,route in routes.items()}
 code+='\nembedded034='+repr(embedded)+'\n'
 code+='for name,value in embedded034.items():\n dest=target/name\n dest.parent.mkdir(parents=True,exist_ok=True)\n dest.write_bytes(value)\n'
 code+='routes='+repr(routes)+'\nproofs='+repr(proofs)+'\nsource_scope_proofs='+repr(scopes)+'\n'
 code+='''found={label:[] for label in routes}
for candidate in Path("/kaggle/input").rglob("FORMAL_SCOPE.json"):
 if candidate.is_file():
  raw=candidate.read_bytes()
  for label,proof in source_scope_proofs.items():
   if len(raw)==proof["bytes"] and hashlib.sha256(raw).hexdigest()==proof["sha256"]:found[label].append(candidate.parent)
assert all(len(v)==1 for v in found.values()),"Exact accepted ACT029/030/031/032/033 inputs absent or ambiguous before scientific calls"
for label,route_map in routes.items():
 for name,route in route_map.items():
  raw=(found[label][0]/route).read_bytes()
  proof=proofs[name]
  assert len(raw)==proof["bytes"] and hashlib.sha256(raw).hexdigest()==proof["sha256"]
  dest=target/name
  dest.parent.mkdir(parents=True,exist_ok=True)
  dest.write_bytes(raw)
'''
 code+=dispatch;ast.parse(code);nb['cells'][0]['source']=code.splitlines(True);nb['cells'][0]['id']='act034-real033-native-successor'
 put(P/'kernel/notebook.ipynb',nb);meta=read(P033/'kernel/kernel-metadata.json')
 meta.update(id=REF,title=REF.split('/')[1],kernel_sources=[*meta['kernel_sources'],SOURCE]);put(P/'kernel/kernel-metadata.json',meta)
 put(P/'FREEZE.json',dict(status='ACT034_NEXT4_REAL033_NATIVE_FRONTIER_PREPARED_CPU_NOT_YET_VERIFIED',ref=REF,kernel_sources=meta['kernel_sources'],kernel_source=SOURCE,notebook=row(P/'kernel/notebook.ipynb'),metadata=row(P/'kernel/kernel-metadata.json'),payload=row(P/'delta_input/PAYLOAD.json'),parent_freeze=row(P033/'FREEZE.json'),parent_acceptance=row(ACC033),frontier_files={p.relative_to(F).as_posix():row(p) for p in F.rglob('*') if p.is_file()},embedded_files={n:dict(bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for n,v in embedded.items()},mount_files=proofs,routes=routes,selected=selected,qualification_before=QUALIFICATION_BEFORE,qualification_new_cap=QUALIFICATION_CAP,partition_before=partition,original_contract_sha256=a['contract_sha256'],original_budget_unchanged=True,provider_seconds=2400,source034=row(Path(__file__)),runtime_sources=payload['runtime_sources'],runtime_change='admit Root ACT033 terminal acceptance label in recursive consumer',local_fixture_backing=BACKING.as_posix(),cross_volume_parent_bytes=sum(p['bytes'] for p in prior['frontier_files'].values()),provider_mutations=0,provider_mount_verified=False,observed_epoch=time.time()))
 print('ACT034_PREPARED_NO_PROVIDER_CALL',flush=True)

def verify():
 stop();f=read(P/'FREEZE.json')
 assert f['local_fixture_backing']==BACKING.as_posix()
 assert f['source034']==row(Path(__file__)) and f['parent_acceptance']==row(ACC033) and f['parent_freeze']==row(P033/'FREEZE.json')
 for k,n in [('notebook','kernel/notebook.ipynb'),('metadata','kernel/kernel-metadata.json'),('payload','delta_input/PAYLOAD.json')]:assert f[k]==row(P/n)
 for n,p in f['frontier_files'].items():assert row(BACKING/'frontier_input'/n)==p
 for n,p in f['embedded_files'].items():assert any(path.is_file() and row(path)==p for path in (BACKING/'frontier_input'/n,P/'delta_input'/n))
 meta=read(P/'kernel/kernel-metadata.json')
 assert meta['id']==REF and meta['kernel_sources']==f['kernel_sources']==[*read(P033/'kernel/kernel-metadata.json')['kernel_sources'],SOURCE] and meta['is_private']
 partition,selected=accepted_prefix(read(ACC033),read(P033/'FREEZE.json'))
 assert (f['partition_before'],f['selected'])==(partition,selected)
 return f,meta

def fixture():
 f,meta=verify();T=BACKING/'reconstructed001';assert not T.exists()
 payload=read(P/'delta_input/PAYLOAD.json');code=''.join(read(P/'kernel/notebook.ipynb')['cells'][0]['source'])
 
 # Local read-only mounts mirror exactly what the deployed notebook finds under /kaggle/input.
 M=BACKING/'fixture_mounts';assert not M.exists()
 for label,routes in f['routes'].items():
  for dst,src in routes.items():link(BACKING/'frontier_input'/dst,M/label/src)
 # Adapt only machine paths. Every actual notebook hash gate remains executed.
 replacements=[('/kaggle/input/datasets/lotus30/doastra-act-cli-formal-20261101-input015',(A.parent/'formal_frontier002/prepared_formal015/flat_input').as_posix()),('/kaggle/input/datasets/lotus30/doastra-act-cli-formal-20261102-input022',(BASE/'input').as_posix()),('/kaggle/input/datasets/'+payload['source_packet_route']['dataset_ref'].rsplit('/',1)[0]+'/'+payload['source_packet_route']['filename'],(ROOT/'.runtime/act_continuation_20261027/recovery351/deployment003/launch002/input/RECOVERY351_PACKET.tar.bin').as_posix()),('Path('+repr(payload['input'])+')','Path('+repr(T.as_posix())+')'),('Path("/kaggle/input")','Path('+repr(M.as_posix())+')')]
 for old,new in replacements:assert old in code,old;code=code.replace(old,new)
 original=subprocess.run;symlink=Path.symlink_to;calls=[]
 def intercept(args,**kwargs):calls.append(args);return subprocess.CompletedProcess(args,0)
 def local_packet(path,source,*args,**kw):stage(Path(source),path)
 subprocess.run=intercept;Path.symlink_to=local_packet
 try:exec(compile(code,'actual034_notebook','exec'),{})
 finally:subprocess.run=original;Path.symlink_to=symlink
 assert len(calls)==1 and calls[0][2].endswith('entry.py')
 for n,proof in f['frontier_files'].items():assert row(T/n)==proof
 for n,proof in f['embedded_files'].items():assert row(T/n)==proof
 # Real accepted ACT033 frontier, prospective runtime027: no synthetic science, no model hook.
 fixture_root=BACKING/'frozen_source'
 sys.path.insert(0,str(T))
 for name in ('entry','batch','native','frontier','core_native','paired','frontier_legacy025','frontier_native026'):
  sys.modules.pop(name,None)
 import entry
 packet=entry.checked(T/'SOURCE_PACKET.tar.bin',payload['source_packet'])
 entry.unpack(packet,fixture_root)
 for relative,proof in payload['source_overlay'].items():
  source=entry.checked(T/proof['filename'],proof)
  destination=fixture_root/relative
  assert destination.resolve().is_relative_to(fixture_root)
  destination.parent.mkdir(parents=True,exist_ok=True)
  destination.write_bytes(source.read_bytes())
 sys.path.insert(0,str(fixture_root))
 import batch,native,frontier
 from research.act_continuation_20261027.recovery351.evidence import ELIGIBLE
 runtime_payload=copy.deepcopy(payload)
 runtime_payload.update(input=str(T),root=str(fixture_root),started_wall=time.time())
 scope,evidence,selected=batch.scope_and_units(fixture_root,runtime_payload,boot_file=H/'CPU_BOOT_ID.txt')
 plan=read(fixture_root/'DEPLOYMENT003.json')
 verified,costs,manifest=frontier.load(T,runtime_payload['frontier'],runtime_payload['frontier_acceptance'],evidence.value['contract'],ELIGIBLE,payload['source_packet']['sha256'],plan['source'])
 assert len(verified)==f['partition_before']['accepted']-INHERITED_COUNT
 assert selected==ELIGIBLE[len(verified):len(verified)+QUALIFICATION_CAP]==f['selected']
 assert scope['native_persistence_revision']['qualification_queries_before']==QUALIFICATION_BEFORE
 from research.act_continuation_20261027.recovery351.test_adapter import fixture as cpu_scope
 from research.act_continuation_20261027.recovery351 import adapter
 test=cpu_scope(evidence);test['budget']=scope['budget'];test['native_persistence_revision']=scope['native_persistence_revision']
 target=fixture_root/'cpu_ledger001'
 frontier.install(target,verified);native.install_preload()
 ledger,factory=adapter.preload(fixture_root,test,target)
 assert ledger.summary()['counts']['NOT_RUN']==f['partition_before']['known_unexecuted'] and ledger.summary()['counts']['UNKNOWN_OPEN_NO_REPLAY']==2 and ledger.next_unit()['id']==selected[0]
 from paired import initial_pairs
 pairs,pixels=initial_pairs(ledger);assert len(ledger.native_units)==len(verified)-LEGACY_FRONTIER_COUNT
 rejected=[]
 for unit in list(verified)[LEGACY_FRONTIER_COUNT:]+evidence.value['unknown']:
  try:ledger.open(unit)
  except (ValueError,AssertionError):rejected.append(unit)
  else:raise AssertionError('Accepted or UNKNOWN replay was admitted')
 result=dict(status=CPU_PASS,freeze=row(P/'FREEZE.json'),notebook=f['notebook'],metadata=f['metadata'],payload=f['payload'],mounted_members_hashed_in_actual_notebook=len(f['mount_files']),all_reconstructed_files={p.relative_to(T).as_posix():row(p) for p in T.rglob('*') if p.is_file()},real_inherited31=31,real_legacy_frontier17=17,real_native029=4,real_native030=4,real_native031=len(read(ACC031)['completed_units']),real_native032=len(read(ACC032)['completed_units']),real_native033=len(read(ACC033)['completed_units']),partition_before=f['partition_before'],selected=selected,cumulative_qualification_before=QUALIFICATION_BEFORE,qualification_new_cap=QUALIFICATION_CAP,scope_budget=scope['budget'],prior_frontier_costs=costs,pair_groups=len(pairs),replay_rejections=rejected,worker_intercepted=True,scientific_calls=0,provider_mutations=0,provider_mount_verified=False,fixture_backing=BACKING.as_posix(),source_revision='REUSE_ACT033_RECURSIVE_RUNTIME_WITH_ACT033_ACCEPTANCE_LABEL',observed_epoch=time.time())
 put(P/'VERIFICATION.json',result);print(json.dumps({k:v for k,v in result.items() if k!='all_reconstructed_files'}),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['check-parent-routes','prepare','verify','fixture']);args=ap.parse_args()
 if args.mode=='check-parent-routes':check_parent_routes(read(P033/'FREEZE.json'));print('ACT034_PARENT_ROUTES_STATIC_PASS')
 elif args.mode=='prepare':prepare()
 elif args.mode=='fixture':fixture()
 else:verify();print('ACT034_REHASH_PASS')
