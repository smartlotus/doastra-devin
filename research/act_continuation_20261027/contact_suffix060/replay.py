"""Suffix060 recorded-action replay under separate primary-exact/dxy059 rule. No model, render, install or provider path."""
import argparse,hashlib,importlib.util,json,os,platform,signal,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/project_status_20261028/act_contact_suffix060'
SOURCE=ROOT/'reports/project_status_20261028/act_feedback_deploy039/actual047'
NATIVE=ROOT/'.runtime/act_eval_suffix_20261024/inputs001/native'
WORLD_SHA='3b99763c42cf0352d1d27f7db49b5d68e7bf050974a2488581f10e7ae390107e'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def differences(actual,expected):
 from research.act_continuation_20261027.contact_numeric059.equivalence import compare
 result=compare(actual,expected)
 return {} if result['accepted'] else dict(verifier=result,actual=actual,expected=expected)
def plain(v):return {k:(x.tolist() if hasattr(x,'tolist') else x) for k,x in v.items()}
def enforce_plan(p):
 if p.get('status')!='FROZEN_SUFFIX060_PRIMARY_EXACT_DXY059':raise ValueError('SUCCESSOR_NOT_FROZEN')
 if p['cases']!=[0,3,4,2,5,1] or p['max_controls']!=942 or p.get('accepted_prefix_controls')!=127 or p.get('prior_executed_controls')!=128 or p['cpu_seconds']!=120 or p['wall_seconds']!=180 or p['output_bytes']!=10485760:raise ValueError('FROZEN_SCOPE_DIFFERS')
 if p['native_forward_caps']!={'reset_forward':6,'restore_forward':6}:raise ValueError('FORWARD_SCOPE_DIFFERS')
 for x in p['files']:
  if sha(ROOT/x['path'])!=x['sha256']:raise ValueError('INPUT_IDENTITY_DIFFERS:'+x['path'])
class Writer:
 def __init__(self,root,cap):self.root=root;self.cap=cap;self.used=0
 def write(self,name,value,append=False):
  b=(json.dumps(value,allow_nan=False,separators=(',',':'))+'\n').encode()
  # Leave1MiB for terminal receipt even if contact rows are dense.
  limit=self.cap if name=='RESULT.json' else self.cap-1048576
  if self.used+len(b)>limit:raise RuntimeError('OUTPUT_CAP')
  with (self.root/name).open('ab' if append else 'xb') as f:f.write(b)
  self.used+=len(b)
class Ledger:
 def __init__(self):self.completed_physics={'live':0};self.trial_pending=None;self.counts={};self.forward_confirmed={}
 def charge(self,key,n=1):
  # The immutable World.reset charges forward_calls immediately before mj_forward.
  if key=='forward_calls':key='reset_forward'
  self.reserve(**{key:n})
 def reserve(self,**values):
  for k,v in values.items():
   cap={'live_controls':942,'live_physics':47100,'model_constructors':6,'data_constructors':12,'scientific_reset':6,'reset_forward':6,'restore_forward':6}.get(k)
   if cap is None or self.counts.get(k,0)+v>cap:raise RuntimeError('UNEXPECTED_NATIVE_BUDGET:'+k)
   self.counts[k]=self.counts.get(k,0)+v
 def confirm_call(self,key):pass
 def confirm_forward(self,key):
  n=self.forward_confirmed.get(key,0)
  if key not in ('reset_forward','restore_forward') or n>=self.counts.get(key,0):raise RuntimeError('UNRESERVED_FORWARD:'+key)
  self.forward_confirmed[key]=n+1

def restore_forward(ledger,mj,model,data):
 ledger.charge('restore_forward')
 mj.mj_forward(model,data)
 ledger.confirm_forward('restore_forward')

def contact_rows(mj,np,world):
 m=world.model;d=world.trial;block=world.block
 jaw={int(m.body(n).id) for n in ('Fixed_Jaw','Moving_Jaw')}
 result=[]
 for i in range(d.ncon):
  c=d.contact[i];geoms=[int(c.geom1),int(c.geom2)];bodies=[int(m.geom_bodyid[g]) for g in geoms]
  if not any(b==block or b in jaw for b in bodies):continue
  force=np.zeros(6,np.float64);mj.mj_contactForce(m,d,i,force)
  result.append(dict(contact_index=i,geom_ids=geoms,geom_names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g) for g in geoms],body_ids=bodies,body_names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,b) for b in bodies],jaw_block=(block in bodies and any(b in jaw for b in bodies)),distance_m=float(c.dist),position_world_m=c.pos.tolist(),frame_rowmajor=c.frame.tolist(),constraint_address=int(c.efc_address),dimension=int(c.dim),force_torque_contact_frame=force.tolist()))
 return result

def worker(plan,dest):
 # Strict source uses Linux ABI in its unmodified constructor.
 if platform.system()!='Linux':raise RuntimeError('QUALIFIED_LINUX_RUNTIME_REQUIRED')
 import resource
 resource.setrlimit(resource.RLIMIT_CPU,(120,120))
 signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('WALL_CAP')))
 signal.alarm(180)
 start=time.monotonic();cpu=time.process_time();p=read(plan);enforce_plan(p)
 import numpy as np
 import mujoco as mj
 import ctypes
 if ctypes.CDLL('libc.so.6').fegetround()!=0:raise RuntimeError('ROUND_TO_NEAREST_REQUIRED')
 if mj.__version__!='3.3.7':raise RuntimeError('MUJOCO_VERSION_DIFFERS')
 manifest=read(NATIVE/'MANIFEST.json')
 for name,digest in manifest['files'].items():
  if sha(NATIVE/name)!=digest:raise RuntimeError('NATIVE_ASSET_DIFFERS:'+name)
 entry=NATIVE/manifest['entry']
 if sha(entry)!=WORLD_SHA:raise RuntimeError('WORLD_SOURCE_DIFFERS')
 spec=importlib.util.spec_from_file_location('contact052_pinned_world',entry);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 writer=Writer(dest,p['output_bytes']-4096);ledger=Ledger();accepted=0;completed=[];world=None
 result=dict(status='RUNNING',new_model_forwards=0,training_updates=0,render_calls=0,accepted_controls=0,original_contact_record=False)
 try:
  for i in p['cases']:
   rows=[json.loads(x) for x in (SOURCE/f'measurement/case{i:02}/STEPS.jsonl').read_text().splitlines()]
   case=read(SOURCE/f'measurement/case{i:02}/OPEN.json')['case'];expected=rows[0]['state_before'];start_index=127 if i==0 else 0
   world=module.World({'scene':str(NATIVE/manifest['scene'])},ledger)
   # Retain original target placement/reset semantics; reset itself is verified.
   world.reset(case['root'],[.03,0.] if case['condition']=='target_x_p030' else [0.,0.])
   ledger.confirm_forward('reset_forward')
   initial=plain(world.record(world.live));initial['current_step']=0
   diff=differences(initial,expected)
   if diff:raise ValueError(json.dumps(dict(reason='RESET_STATE_MISMATCH',case=i,differences=diff)))
   # Restore the complete8191 integration mask into a separate persistent MjData.
   expected=rows[start_index]['state_before']
   saved=np.asarray(expected['integration'],np.float64)
   if saved.shape!=(world.size,):raise ValueError('INTEGRATION_SIZE_DIFFERS')
   mj.mj_setState(world.model,world.trial,saved,world.spec)
   restore_forward(ledger,mj,world.model,world.trial) # accounted derived-state restoration
   restored=plain(world.record(world.trial));restored['current_step']=start_index
   diff=differences(restored,expected)
   if diff:raise ValueError(json.dumps(dict(reason='FULL_STATE_RESTORE_MISMATCH',case=i,differences=diff)))
   for t,row in enumerate(rows[start_index:],start=start_index):
    if time.monotonic()-start>=180 or time.process_time()-cpu>=120:raise TimeoutError('BUDGET_CAP')
    before=plain(world.record(world.trial));before['current_step']=t
    diff=differences(before,row['state_before'])
    if diff:raise ValueError(json.dumps(dict(reason='PRE_STATE_MISMATCH',case=i,t=t,differences=diff)))
    integration_before=world.integration(world.trial).copy()
    after=plain(world.step(world.trial,np.asarray(row['applied_float32_xy_m'],np.float32),'live'));after['current_step']=t+1
    diff=differences(after,row['state_after'])
    if diff:raise ValueError(json.dumps(dict(reason='POST_STATE_MISMATCH',case=i,t=t,differences=diff)))
    state_before_read=world.integration(world.trial).copy();contacts=contact_rows(mj,np,world)
    if not np.array_equal(state_before_read,world.integration(world.trial)):raise ValueError('CONTACT_READ_MUTATED_STATE')
    # Solver/contact values from final physics substep; no extra forward at endpoint.
    writer.write('CONTACTS.jsonl',dict(case=i,t=t,post_integration_time_s=float(world.trial.time),solver_substep_nominal_start_s=float(world.trial.time-world.model.opt.timestep),sample='AFTER_50TH_MJ_STEP_NO_EXTRA_FORWARD',exact_recorded_state_match=(before==row['state_before'] and after==row['state_after']),primary_state_exact=True,derived_dxy_bounded=True,acceptance_contract='SUFFIX060_PRIMARY_EXACT_DXY059',contacts=contacts),append=True)
    accepted+=1
   completed.append(i);world.close();world=None
  result['status']='BOUNDED_DERIVED_REPLAY_COMPLETE'
 except Exception as e:result.update(status='STOPPED_NO_FURTHER_REPLAY',reason=str(e))
 finally:
  if world is not None:world.close()
  result.update(accepted_controls=accepted,prior_accepted_controls=127,prior_executed_controls=128,cumulative_executed_controls=128+ledger.counts.get('live_controls',0),completed_cases=completed,native_counts=ledger.counts,native_forward_confirmed=ledger.forward_confirmed,native_forward_total_reserved=sum(ledger.counts.get(k,0) for k in ('reset_forward','restore_forward')),native_forward_total_confirmed=sum(ledger.forward_confirmed.values()),cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start)
  writer.write('RESULT.json',result);signal.alarm(0)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,default=OUT/'PLAN.json');p.add_argument('--destination',type=Path,required=True);args=p.parse_args()
 dest=args.destination.resolve();dest.relative_to(OUT.resolve());dest.mkdir(exist_ok=False)
 try:result=worker(args.plan,dest)
 except Exception as e:
  result=dict(status='NOT_EXECUTED_RUNTIME_OR_PREFLIGHT',reason=str(e),accepted_controls=0,new_model_forwards=0)
  with (dest/'RESULT.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(result));return 0 if result['status']=='BOUNDED_DERIVED_REPLAY_COMPLETE' else 2
if __name__=='__main__':sys.exit(main())
