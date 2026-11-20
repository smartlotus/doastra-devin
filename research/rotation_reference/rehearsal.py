from copy import deepcopy
from pathlib import Path
import hashlib
import numpy as np
from research.skill_recovery import common,cycle_control
from research.p1_closeout.runtime import Paused
from . import config,runner

def main():
    cfg=deepcopy(config.build());cfg.update(digest='n25-native-engineering-only',engineering_only=True)
    base=config.ROOT/'.runtime/n25_native_20261012'
    if (base/'NATIVE_RESULT.json').exists():raise ValueError('preserve completed native evidence')
    admissions=[]
    # Admit all four actual source cuts without teacher calls or fabricated labels.
    for index,cell in enumerate(cfg['cells']):
        probe=deepcopy(cfg);probe['cells']=[cell];path=base/f'prefix_{index}'
        if index==0 and (path/'BUDGET_EXHAUSTED.json').exists():
            # The exhausted interruption-era run is never resumed/reset. Use the
            # independent completed zero-query window diagnostic as evidence.
            proof_path=config.ROOT/'.runtime/n25_two_frame_probe_20261012/PREFIX_ACCEPTANCE.json'
            proof=common.read_json(proof_path)
            if proof['status']!='PASS' or proof['cell']!=cell['id'] or proof['cut_step']!=cell['cut_step'] or proof['camera_sha256']!=cell['expected_camera_sha256'] or proof['teacher_action_queries']!=0:
                raise ValueError('independent cut-zero diagnostic cannot admit this source')
            admissions.append({'path':str(proof_path),'sha256':common.sha256_file(proof_path),'exhausted_original_retained':str(path)})
            continue
        try:
            with common.worker_session(path,stage='N25 native exact source-cut admission',device='cuda'):runner.execute(probe,path,prefix_only=True)
        except Paused:pass
        else:raise ValueError('prefix admission boundary not reached')
        if common.read_json(path/'PREFIX_ACCEPTANCE.json')['status']!='PASS' or (path/'teacher_query_ledger.json').exists():raise ValueError('native prefix consumed teacher query')
        admissions.append({'path':str(path/'PREFIX_ACCEPTANCE.json'),'sha256':common.sha256_file(path/'PREFIX_ACCEPTANCE.json')})
    # One real teacher action call on an already used old state, STOP before execution.
    original=common.read_json(config.ROOT/'plans/20261012_matched_terminal_repair/CONTRACT.json')['selection'][0]
    a=common.episode_unit(original['source_run'],'relabel',original['source_key'])[1]
    cell={'id':'native-old-20287007|600','model':'native-old-student','seed':20287007,'source_run':original['source_run'],
        'source_stage':'relabel','source_key':original['source_key'],'initial_state_sha256':original['initial_state_sha256'],
        'cut_name':'late','cut_step':600,'expected_camera_sha256':original['late_camera_sha256'],
        'source_prefix_action_sha256':hashlib.sha256(a['action_xy'][:600].tobytes()).hexdigest()}
    cfg.update(cells=[cell],episodes=1,continuation_steps=6,max_teacher_calls=2,cap_hours=.1)
    path=base/'query_replay'
    try:
        with common.worker_session(path,stage='N25 native committed-query STOP',device='cuda'):runner.execute(cfg,path,request_stop_after_query=1)
    except Paused:pass
    else:raise ValueError('query STOP boundary not reached')
    ledger=common.read_json(path/'teacher_query_ledger.json')
    if ledger['attempted_calls']!=1:raise ValueError('native teacher attempt count not one')
    query_key=cell['id']+'|600';stem=hashlib.sha256(query_key.encode()).hexdigest();query_path=path/'units/teacher_queries'/(stem+'.npz');sha=common.sha256_file(query_path)
    cycle_control.resume(path,note='explicit engineering resume after saved teacher-query STOP')
    with common.worker_session(path,stage='N25 native cached-query replay',device='cuda'):result=runner.execute(cfg,path)
    if common.sha256_file(query_path)!=sha or result['teacher_query_ledger']['attempted_calls']!=1:raise ValueError('resume resampled or rewrote committed teacher query')
    row=result['rows'][0]
    if row['steps']!=606 or row['queries'][0]['valid_lanes']!=6:raise ValueError('cached teacher label was not fully executed')
    qraw=common.episode_unit(path,'teacher_queries',query_key)[1];actual=common.episode_unit(path,'collection',cell['id'])[1]
    if not np.array_equal(qraw['label'],actual['action_xy'][600:606]):raise ValueError('saved label execution mismatch')
    report={'status':'PASS','runtime_sources':config.sources(),'actual_source_cuts_admitted':4,'prefix_teacher_queries':0,
        'cut_admission_evidence':admissions,
        'engineering_teacher_action_calls':1,'native_query_cap':2,'resumed_without_extra_query':True,'query_bytes_preserved':True,
        'executed_teacher_lanes':6,'run':str(base),'scope':'native source-cut and lossless query reuse acceptance; no new formal outcome'}
    common.write_json(base/'NATIVE_RESULT.json',report);common.write_json(config.NATIVE,report)
    print('N25 NATIVE FOUR CUTS AND COMMITTED QUERY STOP/RESUME PASS')

if __name__=='__main__':main()
