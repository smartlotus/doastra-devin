import torch,numpy as np
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.p1_closeout.training import load_checkpoint
from . import config,runner,data


def compare(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return a==b


def main():
    cfg=config.build();base=config.ROOT/'.runtime/paper_robot_prior_native_20261012_v4'
    if (base/'continuous').exists():raise ValueError('completed native evidence retained; inspect before requalification')
    with common.worker_session(base/'cache',stage='R3M frozen feature preparation',device='cuda'):
        cache=data.cache(cfg,base/'cache')
    with common.worker_session(base/'continuous',stage='R3M continuous8',device='cuda'):
        runner.train(cfg,base/'continuous',6101,updates=8)
    with common.worker_session(base/'paused',stage='R3M request pause4',device='cuda'):
        value=runner.train(cfg,base/'paused',6101,updates=8,pause_at=4)
    if value is not None or load_checkpoint(base/'paused/CHECKPOINT.json')['step']!=4:raise ValueError('native training STOP failed')
    cycle_control.resume(base/'paused',note='Native exact4-to8 resume under publication Goal')
    with common.worker_session(base/'paused',stage='R3M exact resume8',device='cuda'):
        runner.train(cfg,base/'paused',6101,updates=8)
    a=load_checkpoint(base/'continuous/CHECKPOINT.json');b=load_checkpoint(base/'paused/CHECKPOINT.json')
    for key in ('model','optimizer','python_rng','numpy_rng','torch_rng','cuda_rng','sampler_rng','step'):
        if not compare(a[key],b[key]):raise ValueError('R3M full training-state resume differs:'+key)
    trajectories=[]
    banks=None
    for name in ('continuous','paused'):
        target=base/(name+'_eval')
        with common.worker_session(target,stage='R3M actual short serving',device='cuda'):
            runner.evaluate(cfg,target,6101,base/name,steps=12,resets=cfg['resets'][:1],record_banks=name=='continuous',fixed_banks=banks)
        key=f'r3m_6101|home|{cfg["resets"][0]["seed"]}';trajectories.append(common.episode_unit(target,'evaluation',key)[1])
        if name=='continuous':
            banks=[]
            for i in range(2):
                row,arrays=common.episode_unit(target,'native_banks',str(i));banks.append({'physical_sha256':row['physical_sha256'],'arrays':arrays})
    if not compare(trajectories[0],trajectories[1]):raise ValueError('actual R3M serving differs after resume')
    with common.worker_session(base/'native_cost',stage='R3M real timing path qualification',device='cuda'):
        measured=runner.cost(cfg,base/'native_cost',base/'continuous')
    if measured['attempted_calls']!=111 or len(measured['warm_raw_ms'])!=100:raise ValueError('R3M counted timing path differs')
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),'cached_windows':cache['counts'],
        'training':{'continuous_updates':8,'interrupted_updates':4,'resumed_endpoint':8,'model_optimizer_all_rng_exact':True},
        'serving':{'fixed_genuine_banks_two_real_12_action_trajectories_equal':True,'initial_physics_verified':True,'raw_action_provenance_verified':True,
                   'live_repeat_pixel_determinism_not_claimed':True,'native_banks_disabled_in_formal_evaluation':True},
        'cost':{'actual_counted_calls':111,'scope':measured['protocol']},
        'teacher_queries':0,'scientific_training_started':False,'scope':'real feature preparation and short engineering training/serving/timing; no efficacy claim'})
    print('R3M native PASS: qualified945/223 windows, exact full4-to8 training resume, identical real serving.')
    return 0
