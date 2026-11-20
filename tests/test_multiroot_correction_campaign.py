"""No simulation/models: phase gates, paired matrix and exact lifecycle controls."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from research.skill_recovery import common
from research.multiroot_correction import config,campaign,control,evaluation
from research.multiroot_correction.runtime import Ledger,Paused
from test_multiroot_correction_rollouts import case_fixture


def test_failed_data_gate_cannot_construct_features_or_train(tmp_path,monkeypatch):
    c,l,_=case_fixture(tmp_path,'source',0,78)
    monkeypatch.setattr(campaign.acquisition,'collect_sources',lambda c,l:dict(selected=[]))
    monkeypatch.setattr(campaign.expert,'collect',lambda c,l,s:dict(admitted=False,reading='CORRECTIVE_SOURCE_SHORTAGE_CLOSE_VERSION'))
    monkeypatch.setattr(campaign.features,'extract',lambda *a:pytest.fail('data shortage must stop'))
    result=campaign.stages(c,l)
    assert result['training_models']==result['evaluation_episodes']==0 and not result['development_signal']
    l.close()


def test_pool_shortage_stops_before_training(tmp_path,monkeypatch):
    c,l,_=case_fixture(tmp_path,'source',0,78)
    monkeypatch.setattr(campaign.acquisition,'collect_sources',lambda c,l:dict(selected=[]))
    monkeypatch.setattr(campaign.expert,'collect',lambda c,l,s:dict(admitted=True,reading='CORRECTIVE_DATA_FEASIBLE'))
    monkeypatch.setattr(campaign.acquisition,'development_pool',lambda c,l:dict(status='POOL_SHORTAGE_CLOSE_VERSION'))
    monkeypatch.setattr(campaign.features,'extract',lambda *a:pytest.fail('pool shortage must stop'))
    assert campaign.stages(c,l)['reading']=='POOL_SHORTAGE_CLOSE_VERSION'
    l.close()


def test_stop_between_phases_blocks_downstream(tmp_path,monkeypatch):
    c,l,_=case_fixture(tmp_path,'source',0,78)
    monkeypatch.setattr(campaign.acquisition,'collect_sources',lambda c,l:dict(selected=[]))
    def expert(c,l,s):
        (tmp_path/'STOP').write_text('fixture STOP');return dict(admitted=True)
    monkeypatch.setattr(campaign.expert,'collect',expert)
    monkeypatch.setattr(campaign.features,'extract',lambda *a:pytest.fail('STOP cannot permit downstream'))
    with pytest.raises(Paused):campaign.stages(c,l)
    l.close()


def matrix(control_count=8,candidate_count=10):
    rows={}
    for model in config.MODELS:
        count=candidate_count if model.startswith('candidate') else control_count
        rows[model]=[dict(root_seed=i,reset_seed=i,valid=True,success=i<count) for i in range(20)]
    return rows,{m:dict(success=True) for m in config.MODELS}


def test_paired_statistics_complete_matrix_and_retention():
    c=dict(models=list(config.MODELS),bootstrap_seed=7301)
    rows,retention=matrix();r=evaluation.statistics(c,rows,retention)
    assert r['development_signal'] and r['effects']['6101']['difference_pp']==10
    rows,retention=matrix(3,8)
    assert evaluation.statistics(c,rows,retention)['reading']=='BASELINE_LIMITED'
    rows,retention=matrix();retention['candidate_6101']['success']=False
    assert evaluation.statistics(c,rows,retention)['reading']=='KNOWN_RETENTION_DAMAGE'
    rows,retention=matrix(8,9)
    assert not evaluation.statistics(c,rows,retention)['development_signal']
    rows['control_6101'].pop()
    with pytest.raises(ValueError,match='complete80'):evaluation.statistics(c,rows,retention)


def test_preparation_rejects_execution_before_creating_run(tmp_path,monkeypatch):
    c=dict(digest='fixture')
    def validate(c,execution=False):
        assert execution;raise ValueError('C002 is preparation only')
    monkeypatch.setattr(config,'validate',validate)
    with pytest.raises(ValueError,match='preparation only'):control.dispatch(c,'launch',tmp_path/'absent')
    assert not (tmp_path/'absent').exists()


def test_exact_dispatch_repeat_and_clean_scoped_resume(tmp_path,monkeypatch):
    # Exercise the real ownership lock/control protocol, only the process creation is fake.
    monkeypatch.setattr(config,'ROOT',tmp_path);monkeypatch.setattr(common,'ROOT',tmp_path)
    monkeypatch.setattr(config,'validate',lambda c,execution=False:c)
    run=tmp_path/'runs/fixture';c=dict(run='runs/fixture',digest='fixture',authorization_source='fixture')
    monkeypatch.setattr(common,'runtime_source_identity',lambda:{})
    calls=[]
    def launcher(request):calls.append(str(request));return dict(pid=99999999,created=1.)
    control.dispatch(c,'launch',run,launcher)
    assert len(calls)==1
    # pending launcher is the test's still-living process, preventing a second writer.
    with pytest.raises(ValueError,match='owner/dispatcher'):control.dispatch(c,'launch',run,launcher)
    common.write_json(run/'PIPELINE_STATE.json',dict(status='PAUSED',contract_digest='fixture'))
    common.write_json(run/'PAUSE_REQUEST.json',dict(reason='fixture'))
    (run/'STOP').write_text('pause')
    # A resumed partial run does not need space for a second complete matrix.
    c.update(storage=dict(free_floor_bytes=512,safe_unit_write_bytes=256),
        storage_planning=dict(estimated_required_free_bytes=10**30))
    monkeypatch.setattr(control.codec,'anchor',lambda *a,**k:b'fixture anchor already published')
    control.dispatch(c,'resume',run,launcher)
    assert len(calls)==2 and not (run/'STOP').exists()
    assert list((run/'pause_history').glob('*STOP'))
    # Global STOP is retained and never consumed by the scoped resume.
    (tmp_path/'STOP').write_text('global')
    with pytest.raises(ValueError,match='global STOP'):control.dispatch(c,'resume',run,launcher)
    assert (tmp_path/'STOP').read_text()=='global'


def test_monitor_quit_logic_is_observation_only():
    from research.p1_closeout.monitor import key_is_quit
    for first in (b'\x00',b'\xe0'):
        keys=iter([first,b'P']);assert not key_is_quit(lambda:next(keys))
        with pytest.raises(StopIteration):next(keys)
    for key in (b'f',b'F',b'p',b'P',b'r',b'R'):assert not key_is_quit(lambda:key)
    assert key_is_quit(lambda:b'Q')
