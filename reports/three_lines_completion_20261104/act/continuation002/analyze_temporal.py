"""Read-only temporal audit of all 41 available ACT trajectories, retaining all 10 failures."""
import csv,hashlib,json,math,struct,sys,tarfile
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent; ROOT=H.parents[3]
INDEX=H.parent/'RAW48_ANALYSIS.json'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def f32(x):return struct.unpack('f',struct.pack('f',x))[0]
def intervals(indices,states):
 spans=[]
 for i in indices:
  if spans and i==spans[-1][1]+1:spans[-1][1]=i
  else:spans.append([i,i])
 return [dict(start_control=a,last_inside_control=b,inside_states=b-a+1,start_sim_time=states[a]['time'],last_inside_sim_time=states[b]['time'],first_outside_control=b+1 if b+1<len(states) else None,first_outside_sim_time=states[b+1]['time'] if b+1<len(states) else None) for a,b in spans]
allrows=read(INDEX)['episodes']; available=[e for e in allrows if e['trajectory_available']]; assert len(available)==41
cases=[];audit=[]
for e in available:
 p=ROOT/e['source']
 with tarfile.open(p) as archive:
  t=json.load(archive.extractfile('TRAJECTORY.json'));r=json.load(archive.extractfile('RESULT.json'))
 assert r['id']==e['id'] and r['success']==e['success']
 s=t['states'];n=r['steps'];assert len(s)==n+1 and len(t['actions'])==len(t['trace'])==n
 assert all(x['current_step']==i for i,x in enumerate(s))
 assert all(s[i+1]['time']>s[i]['time'] for i in range(n))
 for x in s:
  d=math.dist(x['block_xy'],x['target_xy']);angle=abs(math.degrees(math.atan2(math.sin(x['block_yaw']-x['target_yaw']),math.cos(x['block_yaw']-x['target_yaw']))))
  assert math.isclose(x['dxy'],d,rel_tol=1e-12,abs_tol=1e-12)
  assert math.isclose(x['yaw_error_deg'],angle,rel_tol=1e-12,abs_tol=1e-10)
 position=[i for i,x in enumerate(s) if x['dxy']<=.015];orientation=[i for i,x in enumerate(s) if x['yaw_error_deg']<=5];both=sorted(set(position)&set(orientation))
 assert bool(both)==r['success']
 actions=t['actions'];assert all(len(a)==2 and all(math.isfinite(v) and abs(v)<=1 for v in a) for a in actions)
 assert all(a==[f32(v) for v in trace['action_xy_m']] and trace['t']==i for i,(a,trace) in enumerate(zip(actions,t['trace'])))
 assert t['counters']==r['counters']; c=r['counters']
 assert all(c[k]==n for k in ('control_entered','control_returned','post_action_state','served_action'))
 assert c['physics_reserved']==c['physics_returned']==n*50
 assert c['query_entered']==c['query_returned']==len(t['predictions'])
 audit.append(dict(id=e['id'],source=e['source'],source_sha256=sha(p),controls=n,states=len(s),sim_duration=s[-1]['time']-s[0]['time'],actions_finite2_and_native_abs_le1=True,trace_float32_actions_match=True,geometry_recomputed=True,success=r['success']))
 if not position or r['success']:continue
 assert n==1000 and r['truncated'] is True
 fp=position[0];fo=orientation[0] if orientation else None;spans=intervals(position,s);exit=spans[0]['first_outside_control'];later=list(range(exit,len(s))) if exit is not None else []
 best_after=min(later,key=lambda i:s[i]['dxy']) if later else None
 best_yaw=min(range(len(s)),key=lambda i:s[i]['yaw_error_deg'])
 min_d_when_yaw=min((s[i]['dxy'] for i in orientation),default=None)
 row=dict(id=e['id'],model=e['model'],condition=e['condition'],controls=n,states=len(s),physics_steps=c['physics_returned'],neural_queries=c['query_returned'],first_position_control=fp,first_position_elapsed_sim_s=s[fp]['time']-s[0]['time'],yaw_at_first_position_deg=s[fp]['yaw_error_deg'],first_orientation_control=fo,first_orientation_elapsed_sim_s=s[fo]['time']-s[0]['time'] if fo is not None else None,dxy_at_first_orientation_mm=s[fo]['dxy']*1000 if fo is not None else None,first_position_exit_control=exit,first_position_exit_elapsed_sim_s=s[exit]['time']-s[0]['time'] if exit is not None else None,position_intervals=len(spans),position_states=len(position),orientation_states=len(orientation),later_min_dxy_mm=s[best_after]['dxy']*1000 if best_after is not None else None,later_min_control=best_after,yaw_at_later_min_deg=s[best_after]['yaw_error_deg'] if best_after is not None else None,min_dxy_while_orientation_good_mm=min_d_when_yaw*1000 if min_d_when_yaw is not None else None,min_yaw_deg=s[best_yaw]['yaw_error_deg'],dxy_at_min_yaw_mm=s[best_yaw]['dxy']*1000,final_dxy_mm=s[-1]['dxy']*1000,final_yaw_deg=s[-1]['yaw_error_deg'],physical_action_min=min(v for a in actions for v in a),physical_action_max=max(v for a in actions for v in a),both_thresholds_ever_separately=bool(orientation),first_threshold_order='position_then_orientation' if fo is not None and fp<fo else 'orientation_then_position' if fo is not None else 'position_only',source=e['source'])
 cases.append(dict(summary=row,position_intervals=spans,orientation_intervals=intervals(orientation,s)))
assert len(cases)==10 and sum(c['summary']['both_thresholds_ever_separately'] for c in cases)==7
(H/'CASES10.json').write_text(json.dumps(cases,indent=2)+'\n',encoding='utf8')
with (H/'CASES10.csv').open('w',newline='',encoding='utf8') as f:
 writer=csv.DictWriter(f,fieldnames=list(cases[0]['summary']));writer.writeheader();writer.writerows(c['summary'] for c in cases)
result=dict(status='ALL41_GEOMETRY_ACTION_CONTROL_COUNTS_VALIDATED_ALL10_FAILURES_RETAINED',input_index_sha256=sha(INDEX),position_m=.015,yaw_degrees=5,missing_original_trajectories_excluded=7,provider_calls=0,new_scientific_calls=0,available41=audit,case_count=10,separate_thresholds_without_simultaneous_success=7,order_counts={label:sum(c['summary']['first_threshold_order']==label for c in cases) for label in ('position_then_orientation','orientation_then_position','position_only')},source_code_hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'research/act_time_20261021/formal_native.py',ROOT/'research/act_time_20261021/serving.py',Path(__file__))})
(H/'VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:v for k,v in result.items() if k!='available41'},indent=2))
for case in cases:
 r=case['summary'];print(r['id'], 'firstP',r['first_position_control'],'yaw',round(r['yaw_at_first_position_deg'],2),'firstO',r['first_orientation_control'],'dxyMM',round(r['dxy_at_first_orientation_mm'],2) if r['dxy_at_first_orientation_mm'] is not None else None,'exit',r['first_position_exit_control'],'reentries',r['position_intervals']-1,'bestDwhileO',r['min_dxy_while_orientation_good_mm'])
