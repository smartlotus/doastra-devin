"""Q2 fixed student-branch physical-effect diagnostic.

Requires a completed Q1 teacher-only qualification. No model forward, training,
teacher query, or new reset ID is used; the known reset is reconstructed once
and each saved student H6 proposal runs from an independent native snapshot.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from research.skill_recovery import common
from research.teacher_state_effect import branch
from research.teacher_state_effect.qualify import (
    assert_close, check_cut_physical, input_data, truth, TOLERANCES)
from research.prospective_pair.native import dedicated_backends

ROOT=common.ROOT
PLAN=ROOT/'plans/20261014_teacher_state_effect'
REPORT=ROOT/'reports/teacher_state_effect_20261014'
CONTRACT=PLAN/'Q2_CONTRACT_R3.json'
Q1_RUN=ROOT/'runs/teacher_state_effect_20261014_r6'
RUN_DEFAULT=ROOT/'runs/teacher_state_effect_q2_20261014_r3'
CUT=636
RESET_SEED=20300005
ARMS=('control_6101','candidate_6101','candidate_6102','control_6102')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def load_contract():
    if not CONTRACT.is_file():raise SystemExit(f'missing Q2 contract: {CONTRACT}')
    c=read(CONTRACT)
    if c.get('status')!='FROZEN_Q2_STUDENT_BRANCHES':
        raise SystemExit('Q2 contract is not frozen')
    if c.get('launch_authorized') is not True:
        raise SystemExit('Q2 launch_authorized is false')
    if c.get('student_arms') != list(ARMS):
        raise SystemExit('Q2 student arms drift')
    for rel,expected in c.get('source_hashes',{}).items():
        if sha(ROOT/rel)!=expected:raise SystemExit(f'Q2 source drift: {rel}')
    return c

def load_q1():
    result=read(Q1_RUN/'RESULT.json')
    audit=read(REPORT/'Q1_INDEPENDENT_AUDIT.json')
    if result.get('status')!='PASS_Q1_TEACHER_REPLAY' or audit.get('status')!='PASS_Q1_SAVED_ARRAY_AUDIT':
        raise SystemExit('Q1 teacher qualification is not PASS')
    return result,audit

def replay_common_state(backend,arrays,proof,budget):
    observation=backend.reset(common.condition_for_cell('home'),RESET_SEED)
    backend.env.max_steps=1000
    for index,action in enumerate(arrays['prefix_action_xy'][:CUT]):
        observation,_,terminated,truncated,_=backend.env.step(np.asarray(action,dtype=np.float32))
        if terminated or truncated:raise ValueError(f'common prefix terminated at {index+1}')
        if (index+1)%6==0:budget.tick()
    qpath=Path(proof['teacher_query_file'])
    with np.load(qpath,allow_pickle=False) as qz:q={k:qz[k].copy() for k in qz.files}
    check_cut_physical(backend,q,observation)
    current=truth(backend,observation)
    for key,tol in TOLERANCES.items():
        assert_close('q2_cut_'+key,current[key],arrays['expected_teacher__'+key][CUT],tol)
    for index,action in enumerate(arrays['prefix_action_xy'][CUT:]):
        observation,_,terminated,truncated,_=backend.env.step(np.asarray(action,dtype=np.float32))
        if terminated or truncated:raise ValueError(f'teacher prefix terminated at {CUT+index+1}')
        budget.tick()
    current=truth(backend,observation)
    for key,tol in TOLERANCES.items():
        assert_close('q2_state636_'+key,current[key],arrays['expected_teacher__'+key][CUT],tol)
    return observation

def run_q2(run):
    run=Path(run).resolve();run.relative_to(ROOT.resolve())
    if run.exists():raise SystemExit(f'Q2 run path already exists: {run}')
    contract=load_contract();q1_result,q1_audit=load_q1();proof,arrays=input_data()
    run.mkdir(parents=True,exist_ok=False)
    common.write_json(run/'MANIFEST.json',{
        'schema':'teacher-state-effect-q2-v1','run':str(run.relative_to(ROOT)),
        'contract_sha256':sha(CONTRACT),'q1_result_sha256':sha(Q1_RUN/'RESULT.json'),
        'q1_audit_sha256':sha(REPORT/'Q1_INDEPENDENT_AUDIT.json'),
        'saved_inputs_sha256':sha(PLAN/'SAVED_INPUTS.npz'),
        'student_arms':list(ARMS),'launch_authorized':True,
        'authorization_source':contract['authorization_source']})
    from research.angular_supervision.runtime import Budget
    with common.worker_session(run,stage='Q2 fixed student physical-effect branches',device='cuda:0'):
        budget=Budget(run,float(contract['budget']['cap_hours']))
        backend=None; result={'status':'RUNNING','run':str(run.relative_to(ROOT)),
            'qualification':'Q2_STUDENT_BRANCHES','new_training':0,
            'new_teacher_queries':0,'new_reset_ids':0,'new_model_forward':0,
            'student_branches_executed':0}
        try:
            with dedicated_backends() as gpu_receipts:
                from spatial.backend import RealBackend
                backend=RealBackend('cuda:0')
                observation=replay_common_state(backend,arrays,proof,budget)
                saved=branch.snapshot(backend)
                rows=[]
                names=list(ARMS)
                # proposals index 0 is the Q1 teacher reference; Q2 uses 1..4.
                for offset,arm in enumerate(names,1):
                    row,trace=branch.execute_branch(
                        backend,saved,arrays['proposals_physical_xy'][offset],budget.tick)
                    common.episode_unit(run,'branches',arm,row=row,arrays=trace)
                    rows.append({'arm':arm,**row})
                result.update({'status':'COMPLETE','gpu_receipts':gpu_receipts,
                    'student_branches_executed':len(rows),'rows':rows,
                    'q1_teacher_result_sha256':sha(Q1_RUN/'RESULT.json'),
                    'q1_teacher_audit_sha256':sha(REPORT/'Q1_INDEPENDENT_AUDIT.json')})
                common.write_json(run/'RESULT.json',result)
                common.write_json(run/'PIPELINE_STATE.json',{
                    'status':'COMPLETE','phase':'Q2_STUDENT_BRANCHES',
                    'student_branches_executed':len(rows),'new_simulations':1,
                    'new_reset_ids':0,'new_training':0,'new_teacher_queries':0})
        except BaseException as exc:
            result.update({'status':'FAILED_Q2_TECHNICAL','error':str(exc)})
            if not (run/'RESULT.json').exists():common.write_json(run/'RESULT.json',result)
            common.write_json(run/'PIPELINE_STATE.json',{
                'status':'FAILED','phase':'Q2_STUDENT_BRANCHES',
                'student_branches_executed':result.get('student_branches_executed',0),
                'error':str(exc)})
            raise
        finally:
            if backend is not None:
                from research.perception_lifecycle.probe import bound_release
                bound_release(backend)

def status(run):
    p=Path(run)
    for name in ('PIPELINE_STATE.json','RESULT.json','heartbeat.json'):
        q=p/name
        if q.exists():print(q.read_text(encoding='utf-8'))
    if not any((p/n).exists() for n in ('PIPELINE_STATE.json','RESULT.json','heartbeat.json')):
        print('Q2 run not started')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('launch','status'))
    parser.add_argument('--run',default=str(RUN_DEFAULT))
    parser.add_argument('--confirm',default='')
    args=parser.parse_args()
    if args.action=='status':status(args.run);return
    if args.confirm!='Q2_TEACHER_STATE_20261014':
        raise SystemExit('explicit Q2 confirmation token required')
    run_q2(args.run)

if __name__=='__main__':main()

