from pathlib import Path
from copy import deepcopy
import hashlib
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.initial_block import config as n28
from research.banked_rotation import config as n26

ROOT=common.ROOT;PLAN=ROOT/'plans/202612_coupled_goal_reachability';RUN=ROOT/'runs/coupled_goal_20261012';NATIVE=ROOT/'reports/coupled_goal_20261012/NATIVE_ACCEPTANCE.json'

def sources():
 out=dict(n28.sources())
 for folder in ('research/coupled_goal','operations/coupled_goal'):
  for p in (ROOT/folder).glob('*'):
   if p.suffix in ('.py','.ps1'):out[str(p.relative_to(ROOT))]=common.sha256_file(p)
 for p in ROOT.glob('*N29耦合目标*.bat'):out[p.name]=common.sha256_file(p)
 return out

def build():
 old=n28.load();n28.validate(old);sel=common.read_json(ROOT/'reports/initial_block_20261012/COUPLED_GOAL_SELECTION.json')
 if len(sel['selection'])!=1:raise ValueError('N29 selection must contain one fixed state')
 src=sel['selection'][0];row,a=common.episode_unit(src['source_run'],src['source_stage'],src['source_key']);
 if row['success'] or src['cut_step']!=870:raise ValueError('selected N28 anchor drift')
 inputs=dict(old['inputs']);inputs[str(ROOT/'reports/initial_block_20261012/COUPLED_GOAL_SELECTION.json')]=common.sha256_file(ROOT/'reports/initial_block_20261012/COUPLED_GOAL_SELECTION.json');inputs[str(PLAN/'RESEARCH_PLAN.md')]=common.sha256_file(PLAN/'RESEARCH_PLAN.md')
 for ext in ('.json','.npz'):
  p=Path(src['source_run'])/'units'/src['source_stage']/(hashlib.sha256(src['source_key'].encode()).hexdigest()+ext);inputs[str(p)]=common.sha256_file(p)
 cell={'id':'coupled_6102_20292018_870','model':'candidate_6102','seed':src['seed'],'source_run':src['source_run'],'source_stage':src['source_stage'],'source_key':src['source_key'],'cut_step':src['cut_step'],'continuation_steps':src['remaining_steps'],'initial_state_sha256':src['initial_state_sha256'],'source_prefix_action_sha256':src['prefix_action_sha256'],'expected_camera_sha256':src['expected_camera_sha256'],'bank_key':'coupled_6102_20292018_870'}
 old26=n26.load();cfg=dict(schema='n29-coupled-goal-v1',run=str(RUN),sources=sources(),inputs=inputs,cell=cell,teacher_weights_sha256=old26['teacher_weights_sha256'],teacher_scheduler='DDPMScheduler',teacher_nfe=100,raw_slice=[1,7],camera_health=old26['camera_health'],prefix_tolerance=1e-8,max_teacher_calls=42,scheduled_max_calls=22,technical_replay_allowance=20,cap_hours={'bank':1/30,'evaluation':.1},episodes=1,continuation_steps=130,training_updates=0,new_reset_states=0,teacher_action_queries=0,elapsed_time_policy='advisory',scope='one reused N28 oracle-assisted state at first aligned/position-displaced boundary; bounded DDPM100 teacher reachability, no learning/confirmation/novelty',reading_rules={'coupled_reference_recovery_demonstrated':'complete healthy teacher reaches both goals within remaining130 actions','bounded_coupled_recovery_not_demonstrated':'complete healthy teacher fails within remaining130 actions'})
 return cfg

def prepare():
 if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N29 launched identity immutable')
 cfg=build();proof=common.read_json(NATIVE)
 if proof['status']!='PASS' or proof['runtime_sources']!=cfg['sources']:raise ValueError('N29 native mismatch')
 cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE);cfg['digest']=digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg
def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
 if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N29 contract drift')
 if sources()!=cfg['sources']:raise ValueError('N29 source drift')
 for p,s in cfg['inputs'].items():
  if common.sha256_file(p)!=s:raise ValueError('N29 input drift:'+p)
def decide(cfg,row):return {'reading':'coupled_reference_recovery_demonstrated' if row['success'] else 'bounded_coupled_recovery_not_demonstrated','rule':cfg['reading_rules']['coupled_reference_recovery_demonstrated' if row['success'] else 'bounded_coupled_recovery_not_demonstrated']}
