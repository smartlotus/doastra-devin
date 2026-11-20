"""Independent saved-array audit for the completed Q1 teacher-only run."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/teacher_state_effect_20261014_r6'
PLAN=ROOT/'plans/20261014_teacher_state_effect'
REPORT=ROOT/'reports/teacher_state_effect_20261014'
OUT=REPORT/'Q1_INDEPENDENT_AUDIT.json'
TOL={'block_xy':1e-6,'target_xy':1e-6,'ee_xy':1e-6,'joint_state':1e-6,
     'dxy':1e-7,'yaw_error_deg':1e-5,'signed_yaw_error_deg':1e-5}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    if OUT.exists(): raise SystemExit('audit receipt already exists')
    result=json.loads((RUN/'RESULT.json').read_text(encoding='utf-8'))
    manifest=json.loads((RUN/'MANIFEST.json').read_text(encoding='utf-8'))
    contract=PLAN/'CONTRACT_R6.json'
    assert result['status']=='PASS_Q1_TEACHER_REPLAY'
    assert result['student_branches_executed']==0
    assert result['new_training']==result['new_teacher_queries']==result['new_reset_ids']==0
    assert manifest['contract_sha256']==sha(contract)
    with np.load(PLAN/'SAVED_INPUTS.npz',allow_pickle=False) as expected, np.load(RUN/'TEACHER_Q1_TRACE.npz',allow_pickle=False) as trace:
        max_errors={}
        for key,tol in TOL.items():
            a=trace['teacher__'+key]
            e=expected['expected_teacher__'+key][636:643]
            assert a.shape==e.shape
            err=float(np.max(np.abs(a.astype(float)-e.astype(float))))
            max_errors[key]=err
            assert err<=tol,(key,err,tol)
        assert np.array_equal(trace['teacher__action_xy'],expected['proposals_physical_xy'][0])
        assert np.array_equal(trace['teacher__mocap_xy'],trace['teacher__action_xy'])
        assert np.isfinite(trace['teacher__integration']).all()
    receipt={'status':'PASS_Q1_SAVED_ARRAY_AUDIT','run':'runs/teacher_state_effect_20261014_r6',
        'result_sha256':sha(RUN/'RESULT.json'),'trace_sha256':sha(RUN/'TEACHER_Q1_TRACE.npz'),
        'contract_sha256':sha(contract),'saved_inputs_sha256':sha(PLAN/'SAVED_INPUTS.npz'),
        'max_abs_errors':max_errors,'student_branches_executed':0,
        'new_training':0,'new_teacher_queries':0,'new_reset_ids':0,
        'scope':'independent saved-array audit of teacher-only Q1 technical qualification; no student efficacy claim'}
    OUT.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()

