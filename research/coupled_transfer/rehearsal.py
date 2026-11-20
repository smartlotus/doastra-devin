from copy import deepcopy
from pathlib import Path
import hashlib
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused
from . import config,runner

def main():
    c=config.phase_cfg(config.build(),'screen');c.update(digest='n31-engineering-only',max_steps=12,episodes=4)
    c['pool']={'low':20287007,'high':20287007,'count':1}
    run=config.ROOT/'.runtime/n31_native_20261012'
    if (run/'NATIVE_RESULT.json').exists():raise ValueError('native evidence already committed')
    pointers={m:common.sha256_file(Path(v['run'])/'CHECKPOINT.json') for m,v in c['endpoints'].items()}
    with common.worker_session(run/'pool',stage='N31 native old reset',device='cuda'):runner.materialize(c,run/'pool')
    try:
        with common.worker_session(run/'evaluation',stage='N31 actual committed episode STOP',device='cuda'):runner.evaluate(c,run/'evaluation',stop_after=1)
    except Paused:pass
    else:raise ValueError('actual STOP did not pause')
    if not (run/'STOP').exists():raise ValueError('real STOP missing')
    unit=run/'evaluation/units/evaluation'/(hashlib.sha256((c['models'][0]+'|20287007').encode()).hexdigest()+'.npz')
    first=common.sha256_file(unit)
    spent=common.read_json(run/'evaluation/budget_ledger.json')['spent_seconds']
    cycle_control.resume(run,note='engineering-only explicit N31 resume')
    cycle_control.resume(run/'evaluation',note='engineering-only explicit N31 stage resume')
    with common.worker_session(run/'evaluation',stage='N31 resume four matched endpoints',device='cuda'):r=runner.evaluate(c,run/'evaluation')
    if common.sha256_file(unit)!=first:raise ValueError('committed unit changed')
    if r['episodes']!=4 or any(v[0]['steps']!=12 for v in [common.episode_unit(run/'evaluation','evaluation',m+'|20287007') for m in c['models']]):raise ValueError('native serving incomplete')
    if common.read_json(run/'evaluation/budget_ledger.json')['spent_seconds']<spent:raise ValueError('elapsed budget reset')
    for m,v in c['endpoints'].items():
        if common.sha256_file(Path(v['run'])/'CHECKPOINT.json')!=pointers[m]:raise ValueError('N30 source changed')
    report={'status':'PASS','runtime_sources':config.sources(),'run':str(run),'native_episodes':4,'actions_per_episode':12,
        'old_reset':20287007,'actual_STOP_resume':True,'committed_unit_preserved':True,'source_pointers_unchanged':True,
        'new_training':0,'teacher_sampling':0,'scope':'engineering full-reset serving only; scientific pools untouched'}
    common.write_json(run/'NATIVE_RESULT.json',report);common.write_json(config.NATIVE,report);print('N31 NATIVE STOP/RESUME FOUR-ENDPOINT PASS')
if __name__=='__main__':main()
