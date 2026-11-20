from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import hashlib
import numpy as np
from research.skill_recovery import common,cycle_control
from research.coupled_goal import config as old
from research.rotation_reference.runner import seed_for
from research.angular_supervision.runtime import Paused
from . import config,runner

def main():
    cfg=deepcopy(config.build());g=old.load();cell=deepcopy(g['cell']);cell.update(id='native_old_bank',model='candidate_6101')
    cfg.update(digest='n32-native-engineering-only',engineering_only=True,cells=[cell],episodes=2,continuation_steps=12,max_teacher_calls=2,max_student_calls=4)
    run=config.ROOT/'.runtime/n32_native_20261012'
    if (run/'NATIVE_RESULT.json').exists():raise ValueError('native evidence already committed')
    with common.worker_session(run/'bank',stage='N32 native old zero-query bank',device='cuda'):runner.bank(cfg,run/'bank')
    raw_by_seed={}
    for step in (cell['cut_step'],cell['cut_step']+6):
        raw=common.episode_unit(old.RUN/'evaluation','teacher_queries',g['cell']['id']+'|teacher|'+str(step))[1]['teacher_raw_chunk']
        raw_by_seed[seed_for(cfg,cell,step)]=raw.copy()
    class DDPMScheduler:
        timesteps=list(range(100))
    class Fixture:
        def __init__(self):self.server=SimpleNamespace(backend=None,policy=SimpleNamespace(diffusion=SimpleNamespace(noise_scheduler=DDPMScheduler())),chunk=self.chunk)
        def chunk(self,window,seed):return raw_by_seed[seed].copy()
    target=run/'evaluation'
    try:
        with common.worker_session(target,stage='N32 native archived-query STOP',device='cuda'):runner.evaluate(cfg,target,teacher_factory=Fixture,request_stop_after_query=1)
    except Paused:pass
    else:raise ValueError('actual fixture-query STOP did not pause')
    first=common.episode_unit(target,'evaluation',cell['id']+'|student')
    path=target/'units/evaluation'/(hashlib.sha256((cell['id']+'|student').encode()).hexdigest()+'.npz');sha=common.sha256_file(path)
    if common.read_json(target/'teacher_query_ledger.json')['attempted_calls']!=1:raise ValueError('query not saved before STOP')
    cycle_control.resume(target,note='explicit engineering N32 fixture resume')
    with common.worker_session(target,stage='N32 native query cache re-entry',device='cuda'):r=runner.evaluate(cfg,target,teacher_factory=Fixture)
    if common.sha256_file(path)!=sha or r['teacher_query_ledger']['attempted_calls']!=2:raise ValueError('duplicate cached query or unit rewrite')
    teacher_row=next(v for v in r['rows'] if v['arm']=='teacher')
    if not teacher_row['queries'][0]['archived_query_replayed']:raise ValueError('committed fixture query not reused')
    c2=deepcopy(cfg);c2['cells'][0]['model']='candidate_6102';c2['arms']=['student'];c2['episodes']=1
    branch=run/'second_endpoint';br,ba=common.episode_unit(run/'bank','bank',cell['id'])
    common.episode_unit(branch/'bank','bank',cell['id'],row=br,arrays=ba)
    common.write_json(branch/'evaluation/teacher_query_ledger.json',{'attempted_calls':0,'cap_calls':2})
    with common.worker_session(branch/'evaluation',stage='N32 native second unchanged endpoint',device='cuda'):r2=runner.evaluate(c2,branch/'evaluation')
    if r2['rows'][0]['steps']!=cell['cut_step']+12:raise ValueError('second endpoint serving incomplete')
    proof={'status':'PASS','runtime_sources':config.sources(),'run':str(run),'old_reset':cell['seed'],'old_cut':cell['cut_step'],
        'native_student_continuations':2,'native_archive_fixture_continuations':1,'continuation_steps':12,
        'actual_STOP_after_fixture_commit':True,'cache_reused_without_attempt':True,'committed_student_unit_preserved':True,
        'genuine_banked_inputs':True,'new_teacher_denoising':0,'new_training':0,'new_scientific_reset':0,
        'scope':'native state bank/student serving and archived raw fixture resume only; not real new teacher inference or scientific outcomes'}
    common.write_json(run/'NATIVE_RESULT.json',proof);common.write_json(config.NATIVE,proof);print('N32 NATIVE BANK/STUDENT/ARCHIVED-QUERY RESUME PASS')
if __name__=='__main__':main()
