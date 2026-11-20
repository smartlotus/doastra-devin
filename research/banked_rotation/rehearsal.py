from copy import deepcopy
import hashlib
import numpy as np
from research.skill_recovery import common,cycle_control
from research.p1_closeout.runtime import Paused
from . import config,runner

def main():
    cfg=deepcopy(config.build());cfg.update(digest='n26-native-engineering-only',engineering_only=True)
    old=common.read_json(config.ROOT/'plans/20261012_matched_terminal_repair/CONTRACT.json')['selection'][0]
    a=common.episode_unit(old['source_run'],'relabel',old['source_key'])[1]
    cell={'id':'old20287007|late','model':'candidate_6101','seed':20287007,'source_run':old['source_run'],
        'source_stage':'relabel','source_key':old['source_key'],'cut_step':600,'cut_name':'late',
        'initial_state_sha256':old['initial_state_sha256'],'expected_camera_sha256':old['late_camera_sha256']}
    cfg.update(cells=[cell],episodes=2,continuation_steps=6,max_teacher_calls=2)
    cfg['caps_hours']={'bank':1/30,'evaluation':.1}
    root=config.ROOT/'.runtime/n26_native_20261012'
    if (root/'NATIVE_RESULT.json').exists():raise ValueError('completed N26 native evidence retained')
    with common.worker_session(root/'bank',stage='N26 native genuine bank',device='cuda'):runner.bank(cfg,root/'bank')
    try:
        with common.worker_session(root/'evaluation',stage='N26 native query STOP',device='cuda'):runner.evaluate(cfg,root/'evaluation',request_stop_after_query=1)
    except Paused:pass
    else:raise ValueError('real query STOP not observed')
    child=root/'evaluation';ledger=common.read_json(child/'teacher_query_ledger.json')
    if ledger['attempted_calls']!=1:raise ValueError('native query attempt count differs')
    query_key=cell['id']+'|teacher|600';p=child/'units/teacher_queries'/(hashlib.sha256(query_key.encode()).hexdigest()+'.npz');sha=common.sha256_file(p)
    cycle_control.resume(child,note='explicit engineering banked-query resume')
    with common.worker_session(child,stage='N26 native paired replay',device='cuda'):result=runner.evaluate(cfg,child)
    if common.sha256_file(p)!=sha or result['teacher_query_ledger']['attempted_calls']!=1:raise ValueError('query replay added attempt or rewrote bytes')
    student,teacher=[next(r for r in result['rows'] if r['arm']==arm) for arm in ('student','teacher')]
    if student['first_policy_input_sha256']!=teacher['first_policy_input_sha256'] or student['cut_physical_sha256']!=teacher['cut_physical_sha256']:raise ValueError('native policies not paired')
    row,data=common.episode_unit(child,'teacher_queries',query_key);_,trace=common.episode_unit(child,'evaluation',cell['id']+'|teacher')
    if not np.array_equal(data['label'],trace['action_xy'][600:606]):raise ValueError('teacher cached label execution differs')
    report={'status':'PASS','runtime_sources':config.sources(),'engineering_teacher_action_calls':1,'query_bytes_preserved':True,
        'resume_without_extra_attempt':True,'paired_first_input_and_full_physics':True,'old_reset_seed':20287007,
        'run':str(root),'scope':'six-tail-step paired native admission and real query STOP/archive replay; not scientific recovery'}
    common.write_json(root/'NATIVE_RESULT.json',report);common.write_json(config.NATIVE,report);print('N26 NATIVE BANK/PAIR/QUERY STOP-RESUME PASS')

if __name__=='__main__':main()
