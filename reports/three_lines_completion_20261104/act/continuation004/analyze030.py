"""Source-bound ACT030 four-unit analysis. No runtime/provider calls."""
import hashlib,json,math,sys
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;ROOT=H.parents[3]
ACC=H.parent/'continuation003'/'ACCEPTANCE030.json'
PREV_SCIENCE=H.parent/'continuation003'/'SCIENCE029.json'
def read(p):return json.loads(Path(p).read_bytes())
def row(p):return dict(bytes=Path(p).stat().st_size,sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
a=read(ACC);out=Path(a['collection']['path']).parent;assert row(out/'ROOT_COLLECTION.json')=={k:a['collection'][k] for k in ('bytes','sha256')}
for n,p in a['raw_files'].items():assert row(out/n)==p
home=Path(a['source_output_root']);contract=read(home/'formal_work/evaluation/CONTRACT.json');units=[u['id'] for u in contract['units']];completed=a['completed_units'];previous=read(home/'FORMAL_SCOPE.json')['formal_batch']['previous_committed'];eligible=units[33:]
assert len(previous)==21 and completed==eligible[len(previous):len(previous)+4]
next4=eligible[len(previous)+4:len(previous)+8];results=[]
for u in completed:
 d=home/'formal_work/evaluation/episodes'/hashlib.sha256(json.dumps(u,sort_keys=True,allow_nan=False).encode()).hexdigest();r=read(d/'RESULT.json');t=read(d/'TRAJECTORY.json');assert r['id']==u
 for s in t['states']:
  assert math.isclose(s['dxy'],math.dist(s['block_xy'],s['target_xy']),abs_tol=1e-12)
  delta=s['block_yaw']-s['target_yaw'];assert math.isclose(s['yaw_error_deg'],abs(math.degrees(math.atan2(math.sin(delta),math.cos(delta)))),abs_tol=1e-10)
 reached=[i for i,s in enumerate(t['states']) if s['dxy']<=.015 and s['yaw_error_deg']<=5];assert bool(reached)==r['success']
 assert len(t['states'])==r['steps']+1 and len(t['actions'])==r['steps']
 results.append(dict(id=u,success=r['success'],outcome=r['outcome'],controls=r['steps'],queries=r['counters']['query_entered'],initial_dxy_mm=t['states'][0]['dxy']*1000,initial_yaw_deg=t['states'][0]['yaw_error_deg'],min_dxy_mm=min(s['dxy'] for s in t['states'])*1000,final_dxy_mm=t['states'][-1]['dxy']*1000,final_yaw_deg=t['states'][-1]['yaw_error_deg'],position_ever=any(s['dxy']<=.015 for s in t['states']),orientation_ever=any(s['yaw_error_deg']<=5 for s in t['states'])))
assert a['next_units']==[] # Remainder of this completed four-unit batch, not global completion.
prior=read(PREV_SCIENCE);assert prior['cumulative_accepted']==52 and prior['qualification_after']==56 and prior['global_next_four']==completed
new_success=sum(r['success'] for r in results)
q=read(home/'formal_work/qualification/RESULT.json');assert q['counts']==dict(query_entered=4,query_returned=4,served_action=4)
r=dict(status='ACT030_FOUR_ORIGINAL_RESULTS_REHASH_GEOMETRY_PASS',acceptance=row(ACC),new_results=results,new_success=new_success,cumulative_success=prior['cumulative_success']+new_success,cumulative_accepted=56,unknown_no_replay=2,known_unexecuted=326,qualification_before=56,qualification_increment=4,qualification_after=60,costs_new=a['costs_new'],batch_local_next_units=a['next_units'],global_next_four=next4,source_030=a['identity'],provider_mutations=0,new_scientific_calls=0)
(H/'SCIENCE030.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
