from copy import deepcopy
from unittest.mock import patch
import pytest
from research.coupled_transfer import config,control,runner
from research.skill_recovery import common
from research.angular_supervision.runtime import Paused

def fixture():
    c={'models':['control_6101','candidate_6101','candidate_6102','control_6102'],'seeds':[6101,6102],
       'pool':{'count':20},'gate':{'minimum_control_rate':.2,'minimum_difference_pp':10},'phase':'screen'}
    summary={m:{'count':20,'successes':5,'invalid':0} for m in c['models']}
    e={str(s):{'difference_pp':15,'paired_bootstrap_95_percent_interval_pp':[5,25]} for s in c['seeds']}
    return c,summary,e

def test_one_seed_or_zero_lower_bound_never_admits_confirmation():
    c,s,e=fixture();assert config.decide(c,s,e)['admit_confirmation']
    e['6102']['paired_bootstrap_95_percent_interval_pp'][0]=0
    assert not config.decide(c,s,e)['admit_confirmation']
    e['6102']['paired_bootstrap_95_percent_interval_pp'][0]=5;e['6101']['difference_pp']=5
    assert not config.decide(c,s,e)['admit_confirmation']

def test_incomplete_or_invalid_is_technical():
    c,s,e=fixture();s['control_6101']['count']=19
    with pytest.raises(ValueError):config.decide(c,s,e)
    s['control_6101']['count']=20;s['candidate_6102']['invalid']=1
    with pytest.raises(ValueError):config.decide(c,s,e)

def test_low_control_does_not_trigger_more_samples():
    c,s,e=fixture();s['control_6102']['successes']=3
    r=config.decide(c,s,e);assert r['reading']=='baseline_limited' and not r['admit_confirmation']

def test_confirmation_has_no_recursive_budget():
    c,s,e=fixture();c['phase']='confirmation'
    r=config.decide(c,s,e);assert r['reading']=='independent_reset_improvement_supported' and not r['admit_confirmation']

def test_inventory_detects_seed_and_spanning_interval(tmp_path,monkeypatch):
    monkeypatch.setattr(config,'ROOT',tmp_path);monkeypatch.setattr(config,'PLAN',tmp_path/'plans/own')
    p=tmp_path/'plans/old/CONTRACT.json';p.parent.mkdir(parents=True)
    for payload in ({'resets':[{'seed':20300010}]},{'pool':{'low':20299900,'high':20302000}},{'pool':{'base_seed':20299999,'max_probe':5}},{'seed_window':[20299000,20303000]}):
        common.write_json(p,payload)
        with pytest.raises(ValueError):config.inventory()
    common.write_json(p,{'pool':{'low':20290000,'high':20290020}})
    assert config.inventory()['files_checked']==1

def test_attempted_work_is_cumulative_and_refuses_overrun(tmp_path):
    b=runner.WorkBudget(tmp_path,1);b.charge('student_forwards',2)
    c=runner.WorkBudget(tmp_path,1);c.charge('student_forwards',2)
    with pytest.raises(Paused):c.charge('student_forwards',2)
    assert common.read_json(tmp_path/'budget_ledger.json')['student_forwards']==2
    assert (tmp_path/'BUDGET_EXHAUSTED.json').exists()

def test_automatic_resume_retains_scoped_manual_stop(tmp_path,monkeypatch):
    monkeypatch.setattr(config,'RUN',tmp_path/'run');monkeypatch.setattr(common,'ROOT',tmp_path)
    common.write_json(config.RUN/'screen/STOP',{'reason':'user'})
    monkeypatch.setattr(control.shared,'status',lambda _:dict(status='PAUSED',owner_alive=False,dispatch_alive=False,launcher_alive=False))
    with pytest.raises(ValueError,match='manual pause retained'):control.check_resume(False)
    assert (config.RUN/'screen/STOP').exists()

def test_unhealthy_input_never_spends_forward_or_queries_model(tmp_path):
    class Inner:
        def chunk(self,_):raise AssertionError('must not run')
    b=runner.WorkBudget(tmp_path,1);s=runner.HealthyServer(Inner(),{},b,8)
    with patch.object(runner,'camera_stats',return_value={'healthy':False}):
        with pytest.raises(ValueError):s.chunk([{'cam_top':None,'cam_side':None}])
    assert b.state.get('student_forwards',0)==0
