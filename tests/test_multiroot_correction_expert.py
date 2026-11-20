from copy import deepcopy
import numpy as np
import pytest
from research.multiroot_correction import config,expert
from research.multiroot_correction.runtime import Ledger,UnknownWork
from research.skill_recovery import common

def parent_cfg():
    return dict(digest='fixture',caps=deepcopy(config.CAPS),phase_caps=deepcopy(config.PHASE_CAPS),
        phase_seconds=dict(config.PHASE_SECONDS),seconds_cap=15000,models=list(config.MODELS),optimizer_attempts_per_model=225,
        expert={},run='unused',camera_health=dict(min_std_uint8=1,max_zero_fraction=.99),parity_atol=1e-10,truth_atol=1e-8,scope='fixture')

@pytest.mark.parametrize('length',[1,6])
def test_native_qualification_uses_only_actually_executed_successors(tmp_path,monkeypatch,length):
    case=dict(key='6101|visit|1',cut_step=72);n=72+length
    a=dict(action_xy=np.full((n,2),.15,np.float32),integration=np.zeros((n+1,130)),
        block_xy=np.zeros((n+1,2)),target_xy=np.zeros((n+1,2)),ee_xy=np.zeros((n+1,2)),joint_state=np.zeros((n+1,5)),
        dxy=np.ones(n+1),yaw_error_deg=np.ones(n+1),signed_yaw_error_deg=np.ones(n+1))
    common.episode_unit(tmp_path,'sources',case['key'],row={},arrays=a);seen=[]
    def trial(run,c,case,world,history,ledger,key,path,qualification=False):
        seen.append((len(path),qualification))
        return dict(status='COMPLETE',completed_controls=len(path)),{k:v[72:73+length] for k,v in a.items() if k!='action_xy'}
    monkeypatch.setattr(expert.search,'trial',trial)
    c=parent_cfg();expert.qualify(tmp_path,c,case,None,None,None)
    row,_=common.episode_unit(tmp_path,'qualification',case['key'])
    assert seen==[(length,True)] and row['actual_source_controls']==length

def specialist(tmp_path):
    c=parent_cfg();p=Ledger(tmp_path,c);p.phase('expert')
    case=dict(key='6101|visit|1',cut_step=72,source_seed=6101,root_seed=1)
    child=expert.SpecialistLedger(tmp_path,expert.specialist_config(c,[case]),p);child.activate(case['key'])
    return p,child,case

def test_unknown_specialist_trial_is_retained_without_replay(tmp_path):
    parent,child,case=specialist(tmp_path)
    identity=dict(contract_digest='fixture',case_key=case['key'])
    child.begin_trial('trial',identity,6,qualification=True)
    with pytest.raises(UnknownWork):child.reconcile_pending()
    assert parent.state['used']['trial_controls']==child.state['used']['trial_controls']==6
    assert parent.state['pending_external'] is not None
    child.close();parent.close()

def test_trial_commit_reconciles_both_ledgers_without_second_charge(tmp_path):
    parent,child,case=specialist(tmp_path)
    identity=dict(contract_digest='fixture',case_key=case['key'])
    child.begin_trial('trial',identity,6)
    row=dict(child.state['pending_trial']['row'],completed_controls=6,completed_substeps=300)
    common.episode_unit(tmp_path,'trials','trial',row=row,arrays={})
    child.reconcile_pending()
    assert child.state['pending_trial'] is None and parent.state['pending_external'] is None
    assert child.state['actual_trial_controls']==6 and parent.state['used']['candidate_attempts']==1
    with pytest.raises(UnknownWork):child.begin_trial('trial',identity,6)
    assert parent.state['used']['trial_controls']==6
    child.close();parent.close()
