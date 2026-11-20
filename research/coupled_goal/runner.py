from pathlib import Path
import hashlib,numpy as np
from research.skill_recovery import common,rollout
from research.banked_rotation.runner import PairServer
from research.banked_rotation import config as n26
from research.baseline_stability.compute import SeededServer
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.perception_lifecycle.probe import bound_release,camera_stats
from research.angular_supervision.runtime import Budget,progress
from research.angular_supervision.evaluation import forbidden_teacher
from research import lane_provenance
from . import config

def arrays_digest(a):
 h=hashlib.sha256()
 for k,v in sorted(a.items()):h.update(k.encode());h.update(str(v.dtype).encode());h.update(repr(v.shape).encode());h.update(np.ascontiguousarray(v).tobytes())
 return h.hexdigest()
def seed_for(cell,step):
 cfg=config.load() if (config.PLAN/'CONTRACT.json').exists() else config.build()
 t=f"{cfg['teacher_weights_sha256']}|{cell['seed']}|{cell['cut_step']}|{step}";return int.from_bytes(hashlib.sha256(t.encode()).digest()[:8],'little')%(2**31-1)

def bank(cfg,run):
 from spatial.backend import RealBackend
 run=Path(run);b=Budget(run,cfg['cap_hours']['bank']);b.tick();backend=RealBackend('cuda');src=common.episode_unit(cfg['cell']['source_run'],cfg['cell']['source_stage'],cfg['cell']['source_key'])[1];cell=cfg['cell'];captured=None
 class Saved:
  calls=0
  def synchronize(self):pass
  def chunk(self,w):
   step=self.calls*6;self.calls+=1;b.tick();return src['action_xy'][step:step+6]
 def cb(e):
  nonlocal captured
  b.tick()
  if e['step']==cell['cut_step']:
   raw={k:np.stack([f[k] for f in e['window']]).copy() for k in ('cam_top','cam_side')};raw['joint_state']=np.asarray([[f[k] for k in common.STATE_NAMES] for f in e['window']],np.float32);sha,phys=physical_initial_state(backend);captured={'cell_id':cell['id'],'cut_step':cell['cut_step'],'physical_sha256':sha,'input_sha256':arrays_digest(raw),'camera_sha256':[{c:camera_stats(f[c],cfg['camera_health'])['sha256'] for c in ('cam_top','cam_side')} for f in e['window']],'source_initial_sha256':cell['initial_state_sha256']};common.episode_unit(run,'bank',cell['bank_key'],row=captured,arrays={**raw,**{'physical__'+k:v for k,v in phys.items()}})
 try:
  rollout.trajectory(ResetGuard(backend,cell['initial_state_sha256']),Saved(),condition=common.condition_for_cell('home'),reset_seed=cell['seed'],inference_seed=1000000+cell['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cell['cut_step']+6,record_images=False,on_replan=cb)
 except Exception as e:
  if captured is None:raise
 finally:bound_release(backend)
 b.account();common.write_json(run/'RESULT.json',{'status':'COMPLETE','contract_digest':cfg['digest'],'units':[captured],'teacher_action_queries':0,'policy_queries':0})

def evaluate(cfg,run):
 from spatial.backend import RealBackend
 run=Path(run);b=Budget(run,cfg['cap_hours']['evaluation']);b.tick();cell=cfg['cell'];src=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1];bank=common.episode_unit(run.parent/'bank','bank',cell['bank_key']);backend=RealBackend('cuda');teacher=None;server=None
 try:
  def get_teacher():
   nonlocal teacher
   if teacher is None:teacher=rollout.TeacherSixServer('cuda')
   return teacher
  server=PairServer(cfg,run,cell,'teacher',src,backend,b,bank,get_teacher,lambda:None)
  def cb(e):b.tick();progress(run,'N29 coupled teacher reachability',episode_step=e['step'])
  cb,capture=lane_provenance.instrument(cb)
  row,a=rollout.trajectory(ResetGuard(backend,cell['initial_state_sha256']),server,condition=common.condition_for_cell('home'),reset_seed=cell['seed'],inference_seed=1000000+cell['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cell['cut_step']+cfg['continuation_steps'],record_images=False,on_replan=cb)
  a,proof=lane_provenance.finalize(capture,a);a.update({'initial_physical__'+k:v for k,v in physical_initial_state(backend)[1].items()});a.update({'cut_physical__'+k:v for k,v in server.cut['physical'].items()});row.update(cell_id=cell['id'],arm='teacher',cut_step=cell['cut_step'],camera_health_all_valid=True,provenance=proof,teacher_action_queries=server.calls,queries=server.queries,camera_receipts=server.receipts,input_source='bank then genuine live')
  common.episode_unit(run,'evaluation',cell['id']+'|teacher',row=row,arrays=a);result={'status':'COMPLETE','contract_digest':cfg['digest'],'rows':[row],'episodes':1,'reading':config.decide(cfg,row),'teacher_action_queries':server.calls,'training_updates':0,'new_reset_states':0,'scope':cfg['scope']};common.write_json(run/'RESULT.json',result);return result
 finally:
  if teacher is not None and teacher.server.backend is not None:bound_release(teacher.server.backend)
  bound_release(backend);b.account()
