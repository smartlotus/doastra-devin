from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from research.multiroot_correction.runtime import Ledger,UnknownWork,Exhausted,Paused
from research.multiroot_correction import config,selection
from research.skill_recovery import common

def cfg():
    return dict(digest='fixture',caps=deepcopy(config.CAPS),phase_caps=deepcopy(config.PHASE_CAPS),
        phase_seconds={p:2. for p in config.PHASE_SECONDS},seconds_cap=100.,models=list(config.MODELS),optimizer_attempts_per_model=225)

def test_committed_short_chunk_reconciles_preserving_full_reservation(tmp_path):
    l=Ledger(tmp_path,cfg());l.begin_live('x',72,6,'chunks')
    common.episode_unit(tmp_path,'chunks','x',row=dict(contract_digest='fixture',controls=3,start_step=72),arrays={})
    l.reconcile()
    assert l.state['actual_live_controls']==3 and l.state['used']['live_controls']==6
    assert l.state['pending_live'] is None
    l.close()

def test_unknown_live_chunk_cannot_replay(tmp_path):
    l=Ledger(tmp_path,cfg());l.begin_live('x',72,6,'chunks');l.close()
    resumed=Ledger(tmp_path,cfg())
    with pytest.raises(UnknownWork):resumed.reconcile()
    assert resumed.state['used']['live_controls']==6
    resumed.close()

def test_returning_to_phase_does_not_refill_its_time_cap(tmp_path):
    now=[0.];l=Ledger(tmp_path,cfg(),clock=lambda:now[0],wall=lambda:now[0])
    now[0]=1.5;l.phase('pool');now[0]=1.6;l.phase('source');now[0]=2.2
    with pytest.raises(Exhausted,match='phase'):l.boundary()
    l.close()

def test_pause_before_work_does_not_reserve_actions(tmp_path):
    l=Ledger(tmp_path,cfg());(tmp_path/'STOP').write_text('stop')
    with pytest.raises(Paused):l.begin_live('x',0,6,'chunks')
    assert l.state['used']['live_controls']==0
    l.close()

def test_forward_unknown_and_phase_resource_ceiling(tmp_path):
    l=Ledger(tmp_path,cfg());l.begin_forward('queries','x','student_calls',dict(contract_digest='fixture'))
    with pytest.raises(UnknownWork):l.finish_forward()
    l.state['pending_forward']=None;l.state['phase_used']['source']['student_calls']=312
    with pytest.raises(Exhausted,match='phase'):l.reserve(student_calls=1)
    assert l.state['used']['student_calls']==1
    l.close()

def source_configuration():
    return dict(training_root_ids={'6101':list(range(1,13)),'6102':list(range(13,25))},source_cut=72,expert_attempts_per_source_seed=6)

def test_selection_ignores_later_student_and_expert_outcomes():
    c=source_configuration();rows=[]
    for seed,roots in c['training_root_ids'].items():
        for root in roots:rows.append(dict(key=config.source_key(int(seed),root),source_seed=int(seed),root_seed=root,
            initial_valid=True,entry_available=True,entry_step=72,later_success=False,expert_success=False,lookahead_controls=6))
    before=selection.source_pool(c,rows)
    for r in rows:r.update(later_success=True,expert_success=True,lookahead_controls=1)
    assert selection.source_pool(c,rows)==before and len(before)==12
    assert [r['root_seed'] for r in before]==list(range(1,7))+list(range(13,19))

def test_supplement_root_counts_remain_balanced_across_unequal_pools():
    groups=np.repeat(np.arange(7),np.arange(1,8));rng=np.random.default_rng(6101);cursor=0;counts=np.zeros(7,int)
    for _ in range(200):
        ix,cursor=selection.balanced_indices(groups,96,cursor,rng.random(96),rng.permutation(96))
        counts+=np.bincount(groups[ix],minlength=7)
    assert counts.sum()==19200 and counts.max()-counts.min()<=1

def test_short_successes_cannot_fill_root_gate():
    c=dict(minimum_corrective_actions=6,minimum_corrective_roots=6,optimization_seeds=[6101,6102])
    rows=[dict(key=str(i),root_seed=i,source_seed=6101 if i<3 else 6102,outcome='FIRST_JOINT_SUCCESS_WITNESSED',
        controls=6,synchronized_rgb_valid=True,executed_h6_labels_valid=True) for i in range(6)]
    assert selection.corrective_gate(c,rows)['admitted']
    rows[0]['controls']=5
    assert not selection.corrective_gate(c,rows)['admitted']

def test_h6_timeline_has_no_padding():
    data=dict(action_xy=np.arange(16,dtype=np.float32).reshape(8,2),cam_top=np.arange(10)[:,None],
        cam_side=np.arange(10)[:,None],joint_state=np.zeros((10,5),np.float32))
    rows=list(selection.h6_windows(data));assert len(rows)==3
    np.testing.assert_array_equal(rows[-1][2][-1],data['action_xy'][-1])
    np.testing.assert_array_equal(rows[-1][1]['cam_top'][:,0],[2,3])
