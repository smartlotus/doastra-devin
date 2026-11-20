"""Recompute ACT48 measurements from source-bound raw episode evidence; no simulation."""
import collections, hashlib, importlib.util, io, json, math, statistics, sys, tarfile
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent; ROOT=H.parents[2]
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def checked(p,proof):
 assert p.stat().st_size==proof['bytes'] and sha(p)==proof['sha256'],str(p)
def archive(p):
 with tarfile.open(p) as tf:return {n:json.load(tf.extractfile(n)) for n in ('RESULT.json','TRAJECTORY.json')}
base=ROOT/'reports/three_lines_completion_20261031/act/recovery025/frontier_candidate002'
frontier=read(base/'FRONTIER.json'); accept=read(base/'ROOT_ACCEPTANCE.json'); audit=read(base/'AUDIT.json')
assert sha(base/'FRONTIER.json')==accept['frontier_sha256']==audit['frontier_sha256']
# The frozen source packet identifies its actual inheritance, independent of handoff prose.
packet=ROOT/'.runtime/act_continuation_20261027/recovery351/deployment003/launch002/input/RECOVERY351_PACKET.tar.bin'
with tarfile.open(packet) as tf:
 plan=json.load(tf.extractfile('DEPLOYMENT003.json'))
inheritance=ROOT/plan['inheritance']['path']; checked(inheritance,plan['inheritance']); inherited=read(inheritance)
rows=[]
for e in inherited['inherited']:
 path=ROOT/e['original']['path']; checked(path,e['original'])
 if e['kind']=='ORIGINAL_COMMIT':
  commit=read(path);result=read(path.parent/'RESULT.json'); trajectory=read(path.parent/'TRAJECTORY.json') if (path.parent/'TRAJECTORY.json').exists() else None
  assert commit['row']==e['row']
 else:
  data=archive(path);result=data['RESULT.json'];trajectory=data['TRAJECTORY.json']
 assert result['id']==e['unit'] and result['success']==e['row']['success']
 rows.append((result,trajectory,str(path.relative_to(ROOT))))
for e in frontier['committed']:
 path=base/e['result']['object']['path'];checked(path,e['result']['object']);data=archive(path)
 assert data['RESULT.json']['id']==e['unit']
 rows.append((data['RESULT.json'],data['TRAJECTORY.json'],str(path.relative_to(ROOT))))
assert len(rows)==48 and len({r['id'] for r,t,p in rows})==48
metrics=[]
for r,t,p in rows:
 if t is None:
  metrics.append(dict(id=r['id'],model=r['model_id'],condition=r['condition'],root=r['root'],success=r['success'],steps=r['steps'],outcome=r['outcome'],trajectory_available=False,source=p));continue
 states=t['states'];assert len(states)==r['steps']+1 and len(t['actions'])==r['steps']
 reached=[i for i,s in enumerate(states) if s['dxy']<=.015 and s['yaw_error_deg']<=5]
 assert bool(reached)==r['success']
 initial=states[0];final=states[-1]
 block_move=max(math.dist(s['block_xy'],initial['block_xy']) for s in states)
 best=min(states,key=lambda s:s['dxy'])
 metrics.append(dict(id=r['id'],model=r['model_id'],condition=r['condition'],root=r['root'],success=r['success'],steps=r['steps'],outcome=r['outcome'],truncated=r.get('truncated'),trajectory_available=True,initial_dxy=initial['dxy'],min_dxy=best['dxy'],yaw_at_min_dxy=best['yaw_error_deg'],final_dxy=final['dxy'],initial_yaw=initial['yaw_error_deg'],final_yaw=final['yaw_error_deg'],position_reached=any(s['dxy']<=.015 for s in states),orientation_reached=any(s['yaw_error_deg']<=5 for s in states),max_block_displacement=block_move,source=p))
groups={}
for label,key in [('model',lambda r:r['model']),('condition',lambda r:r['condition'])]:
 for name in sorted({key(r) for r in metrics}):
  all_subset=[r for r in metrics if key(r)==name];subset=[r for r in all_subset if r['trajectory_available']]
  groups[label+':'+name]=dict(n=len(all_subset),success=sum(r['success'] for r in all_subset),trajectory_n=len(subset),position_reached=sum(r['position_reached'] for r in subset),orientation_reached=sum(r['orientation_reached'] for r in subset),median_min_dxy=statistics.median(r['min_dxy'] for r in subset),median_final_dxy=statistics.median(r['final_dxy'] for r in subset),median_max_block_displacement=statistics.median(r['max_block_displacement'] for r in subset))
# Verify transport029 without mutating its existing preparation directory.
legacy=ROOT/'reports/three_lines_completion_20261031/act/recovery026_native/input_visibility_diagnosis'
sys.path.insert(0,str(legacy/'transport029'))
import dataset_version029 as successor
f,_=successor.verify()
result=dict(status='RAW48_AND_TRANSPORT029_REHASH_VERIFIED',inherited31_ref=plan['inheritance'],partition=dict(accepted=48,unknown_no_replay=2,known_unexecuted=334),unknown=inherited['unknown'],groups=groups,episodes=metrics,all_success=sum(r['success'] for r in metrics),transport029=dict(status=f['status'],input_files=len(f['input_files']),input_bytes=sum(r['bytes'] for r in f['input_files'].values()),verification_exists=(successor.P/'VERIFICATION.json').exists(),dispatch_exists=successor.TX.exists(),selected=f['selected'],provider_seconds=f['provider_seconds'],outer_filename_change=f['outer_filename_change']),provider_mutations=0,new_scientific_calls=0)
(H/'RAW48_ANALYSIS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:v for k,v in result.items() if k!='episodes'},indent=2))

