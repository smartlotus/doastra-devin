"""Offline endpoint-contact interpretation; no native/model/provider imports."""
import argparse,collections,hashlib,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/project_status_20261028/act_contact_interpret054'
GEOMETRY=ROOT/'reports/project_status_20261028/act_execution_geometry049'
ORDER=(0,3,4,2,5,1);LENGTHS={i:169 if i==5 else 180 for i in range(6)}
SAMPLE='AFTER_50TH_MJ_STEP_NO_EXTRA_FORWARD'
LIMITATIONS=['Endpoint sample only: absent jaw-block contact does not establish no contact during the control.','Forces belong to final solver substep, whereas geometry motion spans the whole control; association is not instantaneous causal transmission.','Small translation/yaw-error change is descriptive; yaw-error change is not signed block rotation and and cannot establish inadequate force or a controller defect.','Fresh replay measurements are not original039 contact records; exact replay acceptance and provider identity remain separately required.','Summed force magnitudes are not a net world-frame wrench, impulse or work.']
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def finite(v):
 if not isinstance(v,(float,int)) or isinstance(v,bool) or not math.isfinite(v):raise ValueError('NONFINITE_OR_NONNUMERIC')
 return v
def magnitude(v):return math.sqrt(sum(finite(x)**2 for x in v))
def transition(g):
 lost_position=g['distance_before_mm']<=15<g['distance_after_mm'];lost_yaw=g['yaw_before_deg']<=5<g['yaw_after_deg']
 return dict(position_lost=lost_position,yaw_lost=lost_yaw,position_lost_while_yaw_improved=lost_position and g['yaw_after_deg']<g['yaw_before_deg'],yaw_lost_while_position_improved=lost_yaw and g['distance_after_mm']<g['distance_before_mm'])
def classify(row,g,translation_mm=.1,rotation_deg=.1):
 if row['sample']!=SAMPLE or row['exact_recorded_state_match'] is not True:raise ValueError('UNACCEPTED_SAMPLE')
 if abs(finite(row['post_integration_time_s'])-finite(row['solver_substep_nominal_start_s'])-.002)>1e-9:raise ValueError('SAMPLING_TIME_DIFFERS')
 jaw=[];ids=set()
 for c in row['contacts']:
  if c['contact_index'] in ids:raise ValueError('DUPLICATE_CONTACT_ID')
  ids.add(c['contact_index'])
  for field,n in [('geom_ids',2),('geom_names',2),('body_ids',2),('body_names',2),('position_world_m',3),('frame_rowmajor',9),('force_torque_contact_frame',6)]:
   if len(c[field])!=n:raise ValueError('CONTACT_SHAPE:'+field)
  for x in c['position_world_m']+c['frame_rowmajor']+[c['distance_m']]:finite(x)
  names=c['body_names'];is_pair='T_block' in names and any(x in ('Fixed_Jaw','Moving_Jaw') for x in names)
  if c['jaw_block'] is not is_pair:raise ValueError('PAIR_LABEL_DIFFERS_FROM_BODY_IDENTITY')
  force=magnitude(c['force_torque_contact_frame'][:3]);torque=magnitude(c['force_torque_contact_frame'][3:])
  if is_pair:jaw.append(dict(active=c['constraint_address']>=0,force_n=force,torque_nm=torque,distance_m=c['distance_m'],contact_index=c['contact_index']))
 loaded=[x for x in jaw if x['active'] and (x['force_n']>0 or x['torque_nm']>0)]
 motion_small=g['block_motion_mm']<=translation_mm and abs(g['yaw_after_deg']-g['yaw_before_deg'])<=rotation_deg
 category=('NO_JAW_BLOCK_CONTACT_AT_ENDPOINT' if not jaw else 'DETECTED_NO_NONZERO_ACTIVE_WRENCH' if not loaded else 'LOADED_ENDPOINT_SMALL_TRANSLATION_AND_YAW_ERROR_CHANGE' if motion_small else 'LOADED_ENDPOINT_BLOCK_MOTION_PRESENT')
 return dict(case=row['case'],t=row['t'],state=row['t']+1,category=category,jaw_block_contacts=len(jaw),loaded_jaw_block_contacts=len(loaded),sum_loaded_force_magnitudes_n=sum(x['force_n'] for x in loaded),sum_loaded_torque_magnitudes_nm=sum(x['torque_nm'] for x in loaded),block_motion_mm=g['block_motion_mm'],yaw_error_change_deg=g['yaw_after_deg']-g['yaw_before_deg'],distance_after_mm=g['distance_after_mm'],yaw_after_deg=g['yaw_after_deg'],target_ee_after_mm=g['target_ee_after_mm'],phase=('JOINT_TOLERANCE' if g['distance_after_mm']<=15 and g['yaw_after_deg']<=5 else 'POSITION_ONLY' if g['distance_after_mm']<=15 else 'YAW_ONLY' if g['yaw_after_deg']<=5 else 'NEITHER_TOLERANCE'),**transition(g))
def interpret(rows,result,geometry,events,translation_mm=.1,rotation_deg=.1,synthetic=False):
 if finite(translation_mm)<0 or finite(rotation_deg)<0:raise ValueError('NEGATIVE_THRESHOLD')
 if result.get('new_model_forwards',0)!=0:raise ValueError('MODEL_SCOPE_CHANGED')
 if result['accepted_controls']!=len(rows):raise ValueError('ROW_RECEIPT_COUNT_DIFFERS')
 sequence=[(i,t) for i in ORDER for t in range(LENGTHS[i])]
 if [(x['case'],x['t']) for x in rows]!=sequence[:len(rows)] or len(rows)>1069:raise ValueError('NONPREFIX_OR_DUPLICATE_ROWS')
 if result['status']=='EXACT_REPLAY_COMPLETE' and (len(rows)!=1069 or result.get('completed_cases')!=list(ORDER) or result.get('native_forward_confirmed')!={'reset_forward':6,'restore_forward':6}):raise ValueError('INCOMPLETE_COMPLETE_RECEIPT')
 if result['status'] not in ('EXACT_REPLAY_COMPLETE','STOPPED_NO_FURTHER_REPLAY','NOT_EXECUTED_RUNTIME_OR_PREFLIGHT'):raise ValueError('UNKNOWN_OR_RUNNING_STATUS')
 if result['status']=='NOT_EXECUTED_RUNTIME_OR_PREFLIGHT' and rows:raise ValueError('PREFLIGHT_WITH_ROWS')
 details=[classify(x,geometry[x['case'],x['t']],translation_mm,rotation_deg) for x in rows];cases=[]
 for i in range(6):
  data=[x for x in details if x['case']==i];indexed={x['t']:x for x in data};windows=[]
  for event in events[i]:
   t=event['control'];observed=[indexed[j] for j in range(max(0,t-6),min(LENGTHS[i]-1,t+6)+1) if j in indexed]
   windows.append(dict(kind=event['kind'],direction=event['direction'],state=event['state'],available=len(observed),expected=min(LENGTHS[i]-1,t+6)-max(0,t-6)+1,category_counts=dict(collections.Counter(x['category'] for x in observed)),event_control=indexed.get(t)))
  cases.append(dict(case=i,coverage_controls=len(data),expected_controls=LENGTHS[i],coverage='NONE' if not data else 'COMPLETE_WINDOW' if len(data)==LENGTHS[i] else 'PREFIX_ONLY',category_counts=dict(collections.Counter(x['category'] for x in data)),phase_counts=dict(collections.Counter(x['phase'] for x in data)),position_loss_while_yaw_improved=sum(x['position_lost_while_yaw_improved'] for x in data),yaw_loss_while_position_improved=sum(x['yaw_lost_while_position_improved'] for x in data),loaded_force_magnitude_sum_n_max=max([x['sum_loaded_force_magnitudes_n'] for x in data],default=None),events=windows))
 return dict(status='SYNTHETIC_COMPUTATION_TEST_ONLY' if synthetic else 'ACTUAL_REPLAY_ENDPOINT_INTERPRETATION' if details else 'NO_ACCEPTED_CONTACT_SAMPLES',source_replay_status=result['status'],coverage_controls=len(details),thresholds=dict(translation_mm=translation_mm,yaw_error_change_deg=rotation_deg,meaning='Descriptive posthoc thresholds, not force adequacy or success gates'),cases=cases,limitations=LIMITATIONS),details

def report(summary):
 lines=['# Contact054 endpoint interpretation', '', '**'+summary['status']+'**; replay status '+summary['source_replay_status']+'; accepted controls '+str(summary['coverage_controls'])+'/1069.', '', '| Case | Observed / expected | Endpoint categories |','|---|---:|---|']
 for c in summary['cases']:lines.append('| '+str(c['case'])+' | '+str(c['coverage_controls'])+'/'+str(c['expected_controls'])+' | '+(str(c['category_counts']) if c['coverage_controls'] else 'NOT OBSERVED')+' |')
 lines+=['','## Tolerance-transition context','']
 for c in summary['cases']:
  for e in c['events']:
   sample=e['event_control']
   lines.append('Case '+str(c['case'])+', '+e['kind']+' '+e['direction']+' at state '+str(e['state'])+': '+(sample['category']+', block step '+format(sample['block_motion_mm'],'.3f')+' mm, yaw-error change '+format(sample['yaw_error_change_deg'],'.3f')+' deg, target–EE residual '+format(sample['target_ee_after_mm'],'.3f')+' mm.' if sample else 'CONTACT SAMPLE NOT OBSERVED.')+' Neighborhood coverage '+str(e['available'])+'/'+str(e['expected'])+'.')
 lines+=['','The loaded-endpoint/small-motion category is a candidate for further transmission diagnosis, not evidence that contact force is insufficient. Pose-coordination events describe the recorded trajectory, with endpoint contact attached only where observed.','']+['- '+x for x in summary['limitations']]
 return '\n'.join(lines)+'\n'
def main():
 p=argparse.ArgumentParser();p.add_argument('--actual',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);p.add_argument('--translation-mm',type=float,default=.1);p.add_argument('--yaw-error-change-deg',dest='rotation_deg',type=float,default=.1);a=p.parse_args()
 destination=a.destination.resolve();destination.relative_to(OUT.resolve())
 for item in read(GEOMETRY/'VERIFICATION_RECEIPT.json')['files']:
  if Path(item['path']).name in ('RESULT.json','METRICS.jsonl') and sha(ROOT/item['path'])!=item['sha256']:raise ValueError('GEOMETRY049_CHANGED')
 result=read(a.actual/'RESULT.json');path=a.actual/'CONTACTS.jsonl'
 if path.exists() and path.stat().st_size>10485760:raise ValueError('INPUT_CAP')
 rows=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
 geometry={(x['case'],x['t']):x for x in [json.loads(l) for l in (GEOMETRY/'METRICS.jsonl').read_text().splitlines()]};events={x['case']:x['events'] for x in read(GEOMETRY/'RESULT.json')['cases']}
 summary,details=interpret(rows,result,geometry,events,a.translation_mm,a.rotation_deg)
 summary['source_sha256']={str(p):sha(p) for p in [a.actual/'RESULT.json',GEOMETRY/'METRICS.jsonl',GEOMETRY/'RESULT.json']+([path] if path.exists() else [])}
 destination.mkdir(exist_ok=False)
 for name,value in [('SUMMARY.json',summary),('DETAILS.json',details)]:
  with (destination/name).open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,allow_nan=False)
 with (destination/'REPORT.md').open('x',encoding='utf8',newline='\n') as f:f.write(report(summary))
 print(json.dumps(dict(status=summary['status'],coverage=len(rows),destination=str(destination))))
if __name__=='__main__':main()
