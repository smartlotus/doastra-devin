from copy import deepcopy
import numpy as np
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from research.shared_cut import config as old
from . import config,runner

def main():
    root=config.ROOT/'.runtime/paired_action_terminal_repair_20261013'
    if (root/'continuous/RESULT.json').exists():raise ValueError('existing native evidence retained')
    cfg=deepcopy(config.build());cell=deepcopy(next(c for c in cfg['cells'] if c['id']=='20310019_6102_48'))
    cfg.update(cells=[cell],states=[cell],episodes=2,engineering_only=True)
    cfg['digest']=config.digest({k:v for k,v in cfg.items() if k!='digest'})
    with common.worker_session(root/'continuous',stage='paired-action native continuous',device='cuda'):
        runner.execute(cfg,root/'continuous')
    bank=common.episode_unit(root/'continuous/banks'/cell['id'],'bank',cell['id'])
    common.episode_unit(root/'paused/banks'/cell['id'],'bank',cell['id'],row=bank[0],arrays=bank[1])
    cache=common.episode_unit(root/'continuous','proposals',cell['id'])
    common.episode_unit(root/'paused','proposals',cell['id'],row=cache[0],arrays=cache[1])
    common.write_json(root/'paused/CALLS.json',{'attempted':0,'native_imported_common_prediction':True})
    try:
        with common.worker_session(root/'paused',stage='paired-action native STOP',device='cuda'):runner.execute(cfg,root/'paused',pause_after=1)
    except Paused:pass
    else:raise ValueError('STOP not honored')
    before=common.episode_unit(root/'paused','paired',cell['id']+'|base')
    cycle_control.resume(root/'paused',note='Active Goal authorizes exact native paired-action resume')
    with common.worker_session(root/'paused',stage='paired-action native exact resume',device='cuda'):runner.execute(cfg,root/'paused')
    if common.episode_unit(root/'paused','paired',cell['id']+'|base')[0]!=before[0]:raise ValueError('committed branch rewritten')
    checks={}
    for arm in cfg['arms']:
        _,a=common.episode_unit(root/'continuous','paired',cell['id']+'|'+arm)
        _,b=common.episode_unit(root/'paused','paired',cell['id']+'|'+arm)
        checks[arm]={k:bool(np.array_equal(a[k],b[k])) for k in ('action_xy','block_xy','signed_yaw_error_deg','conditioning','proposal_normalized')}
    if not all(v for c in checks.values() for v in c.values()):raise ValueError('native paired physics/actions changed')
    if common.read_json(root/'paused/budget_ledger.json')['branch_attempts']!=2:raise ValueError('committed native branch repeated')
    common.write_json(config.REPORT/'TERMINAL_REPAIR_NATIVE.json',{'status':'PASS','sources':config.sources(),'native_run':str(root),
        'continuous_vs_resumed_array_equality':checks,'branch_attempts_after_resume':2,'gpu':cache[0]['gpu'],
        'scope':'actual NVIDIA bank capture at cut48 of53-control archive;no synthetic action executed;continuous versus STOP/resume branch equality;engineering replay excluded from training'})

if __name__=='__main__':main()
