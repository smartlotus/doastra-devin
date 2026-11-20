from copy import deepcopy
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from research.p1_closeout.contract import digest
from . import config,runner,audit

def main():
    cfg=config.build();cfg.pop('digest');cfg.update(engineering_only=True,max_steps=12,episodes=4,max_forward_attempts=20,replay_allowance=4,
        resets=common.read_json(config.ROOT/'runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json')['resets'][:2]);cfg['digest']=digest(cfg)
    base=config.ROOT/'.runtime/g1_fte_reference_native_20261013'
    if (base/'continuous/RESULT.json').exists():raise ValueError('completed native retained;inspect before requalification')
    proofs=[]
    for name in ('continuous','paused'):
        target=base/name
        if name=='paused':
            try:
                with common.worker_session(target,stage='reference committed-unit pause',device='cuda'):runner.execute(cfg,target,pause_after=1)
                raise ValueError('reference STOP not honored')
            except Paused:pass
            saved={str(p):common.sha256_file(p) for p in (target/'units/evaluation').glob('*')}
            if len(saved)!=2:raise ValueError('one complete unit required at pause')
            cycle_control.resume(target,note='User-authorized reference native exact resume')
        with common.worker_session(target,stage='reference native serving',device='cuda'):runner.execute(cfg,target)
        if name=='paused' and any(common.sha256_file(p)!=h for p,h in saved.items()):raise ValueError('committed native unit changed')
        proof=audit.audit(cfg,target);proofs.append(proof)
        if proof['attempted_calls']!=8 or proof['committed_calls']!=8:raise ValueError('native repeated committed calls')
    config.REPORT.mkdir(parents=True,exist_ok=True)
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),'proofs':proofs,
        'pause_resume':'4 actual continuous episodes versus1+3 resumed;8 calls each;first unit bytes unchanged',
        'live_pixel_bit_equality_not_claimed':True,'formal_episodes_started':False,'optimizer_updates':0,'teacher_queries':0})
    print('Reference native PASS:both endpoints/live NVIDIA,4 continuous versus1+3 resumed,8 calls each.')
