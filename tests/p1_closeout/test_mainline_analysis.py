import numpy as np
import pytest
from research import mainline_result_analysis as analysis
from research.skill_recovery import common

def unit():
    chunk=np.full((1,6,2),.2,dtype='float32')
    arrays={'dxy':np.linspace(.03,.014,7),'yaw_error_deg':np.linspace(9,4,7),
            'action_xy':chunk[0].copy(),'ee_block_contact':np.ones(6,dtype=bool),
            'captured_replan_steps':np.array([0]),'captured_predicted_chunks':chunk}
    row={'model':'seeded_6101','pool':'F3','reset_seed':1,'initial_state_sha256':'fixed','valid':True,
         'success':True,'steps':6,'stage':'complete','final_dxy':.014,'final_yaw_error_deg':4}
    return row,arrays

def verify(row,arrays):return analysis.verify_row(row,arrays,model='seeded_6101',pool='F3',entry={'seed':1,'initial_state_sha256':'fixed'})

def test_raw_truth_and_lane_accounting():
    row,arrays=unit();stats=verify(row,arrays)
    assert stats['action_chunk_calls']==1 and stats['ever_contact'] and stats['min_dxy_m']==.014

@pytest.mark.parametrize('tamper',['success','stage','fingerprint','action'])
def test_tampering_must_be_rejected(tamper):
    row,arrays=unit()
    if tamper=='success':row['success']=False
    if tamper=='stage':row['stage']='approach'
    if tamper=='fingerprint':row['initial_state_sha256']='wrong'
    if tamper=='action':arrays['action_xy'][1,0]+=.02
    with pytest.raises(ValueError):verify(row,arrays)

def test_partial_run_is_not_completed_result(tmp_path,monkeypatch):
    common.write_json(tmp_path/'PIPELINE_STATE.json',{'status':'RUNNING'})
    monkeypatch.setattr(analysis.config,'RUN',tmp_path)
    monkeypatch.setattr(analysis.config,'load',lambda:{})
    with pytest.raises(ValueError,match='not terminal'):analysis.audit(tmp_path)
