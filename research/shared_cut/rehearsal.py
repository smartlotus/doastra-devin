from copy import deepcopy
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from research.local_policy_edit import config as original
from . import config,runner


def main():
    cfg=deepcopy(config.build());state=deepcopy(original.load()['states'][2])
    root=config.ROOT/'.runtime/shared_cut_native_20261013'
    if (root/'continuous/RESULT.json').exists():raise ValueError('completed native proof retained')
    bank=common.episode_unit(state['bank_run'],'bank',state['bank_key'])
    state.update(bank_run=str(root/'bank'),continuation_steps=12)
    cfg.update(states=[state],cells=[state],models=['base_6102','one_6102'],episodes=2,engineering_only=True)
    cfg['digest']=config.digest({k:v for k,v in cfg.items() if k!='digest'})
    common.episode_unit(root/'bank','bank',state['bank_key'],row=bank[0],arrays=bank[1])
    with common.worker_session(root/'bank',stage='old-state common-cache qualification',device='cuda'):
        with runner.dedicated_backends():runner.cache_first(cfg,root/'bank')
    with common.worker_session(root/'continuous',stage='common-cut native continuous',device='cuda'):runner.execute(cfg,root/'continuous')
    try:
        with common.worker_session(root/'paused',stage='common-cut native STOP',device='cuda'):runner.execute(cfg,root/'paused',pause_after=1)
    except Paused:pass
    else:raise ValueError('native STOP not observed')
    committed=common.episode_unit(root/'paused','evaluation','base_6102|'+state['id'])[0]
    before=common.read_json(root/'paused/CALLS.json')['attempted']
    cycle_control.resume(root/'paused',note='Active publication Goal authorizes exact native branch resume')
    with common.worker_session(root/'paused',stage='common-cut native exact resume',device='cuda'):runner.execute(cfg,root/'paused')
    rows=[]
    for name in cfg['models']:
        for target in (root/'continuous',root/'paused'):
            row,a=common.episode_unit(target,'evaluation',name+'|'+state['id'])
            if row['cut_physical_sha256']!=bank[0]['physical_sha256'] or row['first_policy_input_sha256']!=bank[0]['input_sha256']:raise ValueError('native cut/first input pairing')
            rows.append(row)
    if common.episode_unit(root/'paused','evaluation','base_6102|'+state['id'])[0]!=committed:raise ValueError('committed native unit rewritten')
    attempts=common.read_json(root/'paused/CALLS.json')['attempted']
    if attempts!=sum(r['policy_generations'] for r in rows[1::2]):raise ValueError('native committed query repeated')
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),'old_known_state':state['id'],
        'common_cut_sha256':bank[0]['physical_sha256'],'first_input_sha256':bank[0]['input_sha256'],
        'first_prediction_requests':common.read_json(root/'bank/CALLS.json')['attempted'],'resume_before_requests':before,'resume_after_requests':attempts,
        'scope':'actual NVIDIA serving/common first-cache/committed branch STOP-resume;not bitwise later-render equality or scientific efficacy'})
