"""Pool timeline, paired exposure and charged interruption regressions."""
from copy import deepcopy
import numpy as np
import pytest
from research import partial_recovery_fit as fit
from research.skill_recovery import common


def test_samples_use_previous_current_and_executed_h6(monkeypatch):
    n=8
    a=dict(action_xy=np.arange(n*2,dtype=np.float32).reshape(n,2),
        cam_top=np.arange(n+2)[:,None],cam_side=(100+np.arange(n+2))[:,None],
        joint_state=np.repeat(np.arange(n+2,dtype=np.float32)[:,None],5,axis=1))
    monkeypatch.setattr(common,'episode_unit',lambda *args:(dict(),a))
    rows=list(fit.samples(dict(capture_run='unused',cases=[dict(key='case',controls=n)])))
    assert len(rows)==n-5
    for _,_,i,raw,label in rows:
        np.testing.assert_array_equal(raw['cam_top'][:,0],[i,i+1])
        np.testing.assert_array_equal(label,a['action_xy'][i:i+6])
    np.testing.assert_array_equal(rows[-1][-1][-1],a['action_xy'][-1])


def test_append_preserves_all_original_exposure_and_rng(monkeypatch):
    import torch
    def original(z,y,old,angular,coupled,recovery,rng,cfg,arm):
        rng.original.integers(20,size=5)
        return torch.ones(384,266),torch.ones(384,6,2)*2,torch.ones(384,6,2)
    monkeypatch.setattr(fit.historical,'compose',original)
    z=torch.ones(2,6,266)*3;y=torch.ones(2,6,6,2)*4
    pool=dict(z=torch.cat([torch.ones(3,266)*10,torch.ones(2,266)*20]),
        labels=torch.zeros(5,6,2),masks=torch.ones(5,6,2),cases=np.array([0,0,0,1,1]))
    a,b=fit.PointSamplers(6101),fit.PointSamplers(6101)
    ca=fit.compose(z,y,None,None,None,None,pool,a,{},'candidate')
    co=fit.compose(z,y,None,None,None,None,pool,b,{},'control')
    for x,v in zip(ca,co):
        assert len(x)==480
        torch.testing.assert_close(x[:384],v[:384],rtol=0,atol=0)
    assert int((ca[0][384:,0]==10).sum())==48
    assert int((ca[0][384:,0]==20).sum())==48
    assert a.state==b.state


def test_full_extra_rng_roundtrip():
    r=fit.PointSamplers(6101);r.points.random(19);state=deepcopy(r.state)
    expected=r.points.integers(99,size=24)
    r.state=state
    np.testing.assert_array_equal(r.points.integers(99,size=24),expected)


def test_unknown_forward_refuses_free_repeat(tmp_path):
    c=dict(digest='d',caps=fit.CAPS,cap_seconds=1800)
    ledger=fit.Ledger(tmp_path,c)
    ledger.forward('features','x','features')
    ledger.close()
    other=fit.Ledger(tmp_path,c)
    with pytest.raises(ValueError,match='unknown forward'):other.reconcile()
    assert other.state['features']==1
    other.close()


def test_committed_forward_reconciles_without_recharge(tmp_path):
    c=dict(digest='d',caps=fit.CAPS,cap_seconds=1800)
    ledger=fit.Ledger(tmp_path,c)
    ledger.forward('features','x','features')
    common.episode_unit(tmp_path,'features','x',row=dict(contract_digest='d'),arrays=dict(z=np.ones(266)))
    ledger.reconcile()
    assert ledger.state['pending'] is None and ledger.state['features']==1
    ledger.close()


def test_optimizer_replay_remains_charged_and_bounded(tmp_path):
    c=dict(digest='d',caps=fit.CAPS,cap_seconds=1800)
    ledger=fit.Ledger(tmp_path,c)
    ledger.state['model_attempts']['control_6101']=225
    with pytest.raises(fit.Exhausted):ledger.update('control_6101')
    assert ledger.state['optimizer']==0
    ledger.close()


def test_stop_is_observed_at_boundary(tmp_path):
    c=dict(digest='d',caps=fit.CAPS,cap_seconds=1800)
    ledger=fit.Ledger(tmp_path,c)
    (tmp_path/'STOP').write_text('stop')
    with pytest.raises(fit.Paused):ledger.boundary()
    ledger.close()


def test_936_head_contexts_cannot_be_exceeded(tmp_path):
    c=dict(digest='d',caps=fit.CAPS,cap_seconds=1800)
    ledger=fit.Ledger(tmp_path,c);ledger.state['head_contexts']=936
    with pytest.raises(fit.Exhausted):ledger.forward('fit','x','head_contexts',156)
    assert ledger.state['pending'] is None
    ledger.close()
