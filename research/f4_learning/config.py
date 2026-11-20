"""F4 preparation contract: dense temporal supervision, no launch."""
from pathlib import Path
import copy
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.p1_closeout import contract as p1_contract
from research.ensemble_split import config as f3

ROOT=common.ROOT;PLAN=ROOT/'plans/20261010_f4_learning';RUN=ROOT/'runs/f4_learning_20261010'
ARMS=('uniform_dense','execution_aligned');SEEDS=(6101,6102)


def sources():
    paths=list((ROOT/'research/f4_learning').glob('*.py'))
    paths += list((ROOT/'operations/f4_learning').glob('*.ps1'))
    paths += list(ROOT.glob('*F4执行对齐学习试点.bat'))
    return {str(p.relative_to(ROOT)):common.sha256_file(p) for p in paths}


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('F4 run already launched')
    old=common.read_json(f3.PLAN/'CONTRACT.json'); bridge_cfg_path=p1_contract.FTE_RUNS[0] / 'BRIDGE_CONFIG.json'
    receipt_path=Path(common.read_json(bridge_cfg_path)['source']['receipt'])
    cfg={'schema':'f4-execution-aligned-learning-v1','phase':'F4_P0_P1_PREPARED',
      'run':str(RUN),'runtime_sources':sources(),'source_f3_contract':str(f3.PLAN/'CONTRACT.json'),
      'source_teacher_split':str(ROOT/'runs/fte_bridge_20261007/FTE_SPLIT.json'),
      'receipt':str(receipt_path),
      'action_stats':str(p1_contract.FTE_RUNS[0] / 'ACTION_STATS.json'),
      'fte_bridge':{'head':{'hidden':256},'train_updates':3000,'horizon':6},
      'train':{'updates':3000,'batch':64,'head_lr':0.0003,'beta':0.02,'decay':0.01,'execution_lambda':1.0,'checkpoint_every':100},
      'caps':{'cache_hours':2.,'train_hours':.5,'evaluation_hours':3.},
      'evaluation':{'new_base_seed':20287001,'max_probe':900,'states':20,'models':8,'episodes':200,'modes':['h6','h1_te']},
      'dense_cache':str(RUN/'dense_cache'),'arms':list(ARMS),'seeds':list(SEEDS),
      'inputs':{'f3_contract':common.sha256_file(f3.PLAN/'CONTRACT.json'),'split':common.sha256_file(ROOT/'runs/fte_bridge_20261007/FTE_SPLIT.json'),
                'action_stats':common.sha256_file(p1_contract.FTE_RUNS[0] / 'ACTION_STATS.json'),
                'receipt':common.sha256_file(receipt_path)},
      'scientific_scope':'training-stage test of execution-aligned supervision; no novelty, no independent confirmation, no robot'}
    cfg['digest']=digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);common.write_json(PLAN/'READINESS.json',{'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest'],'new_training_updates':0,'run_created':False});return cfg


def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('F4 contract drift')
    if sources()!=cfg['runtime_sources']:raise ValueError('F4 source drift')
    if common.sha256_file(cfg['source_f3_contract'])!=cfg['inputs']['f3_contract']:raise ValueError('F3 input drift')
    if common.sha256_file(cfg['source_teacher_split'])!=cfg['inputs']['split']:raise ValueError('split drift')
    if common.sha256_file(cfg['action_stats'])!=cfg['inputs']['action_stats']:raise ValueError('action statistics drift')
    if common.sha256_file(cfg['receipt'])!=cfg['inputs']['receipt']:raise ValueError('teacher receipt drift')
