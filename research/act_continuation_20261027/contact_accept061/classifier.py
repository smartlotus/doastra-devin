"""Offline endpoint-contact interpretation; no native/model/provider imports."""
import argparse,collections,hashlib,json,math,statistics
from pathlib import Path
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
def classify(row,g,translation_mm=.1,rotation_deg=.1,*,admission):
 if row['sample']!=SAMPLE:raise ValueError('UNACCEPTED_SAMPLE')
 if admission=='original057_exact':
  if row['exact_recorded_state_match'] is not True:raise ValueError('PRIOR_NOT_EXACT')
 elif admission=='suffix060_bounded':
  if row.get('primary_state_exact') is not True or row.get('derived_dxy_bounded') is not True or row.get('acceptance_contract')!='SUFFIX060_PRIMARY_EXACT_DXY059' or type(row.get('exact_recorded_state_match')) is not bool:raise ValueError('SUFFIX_ADMISSION_DIFFERS')
 else:raise ValueError('UNKNOWN_ADMISSION')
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