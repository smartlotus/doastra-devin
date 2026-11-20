from pathlib import Path
import pytest
from research.p1_closeout import contract
from research.skill_recovery import common


def setup_run(tmp_path, monkeypatch, include_long_term=False):
    monkeypatch.setattr(contract, 'ROOT', tmp_path)
    relevant = tmp_path / 'teacher.pt'; relevant.write_bytes(b'teacher-original')
    cube = tmp_path / 'extensions/manipulation_lab/src/manipulation_lab/dataset.py'
    cube.parent.mkdir(parents=True);cube.write_bytes(b'cube-old')
    cfg = {'schema':'test', 'inputs':{str(relevant):common.sha256_file(relevant), str(cube):common.sha256_file(cube)}}
    cfg['digest'] = contract.digest(cfg)
    cube.write_bytes(b'cube-concurrent-development')
    run = tmp_path / 'run';run.mkdir()
    original = {'original.py':'old'};current = {'original.py':'new'}
    monkeypatch.setattr(contract, 'source_identity', lambda:current)
    common.write_json(run/'PIPELINE_STATE.json', {'contract_digest':cfg['digest'],
        'sources':original,'include_long_term':include_long_term})
    ticket=tmp_path/'VERIFICATION.json';common.write_json(ticket, {'status':'PASS'})
    revision={'old_sources':original,'original_sources':original,'new_sources':current,
        'contract_digest':cfg['digest'],'user_authorization':'user asked to repair and resume',
        'scientific_contract_changed':False,'budget_changed':False,
        'verification_file':str(ticket),'verification_sha256':common.sha256_file(ticket),
        'p1_only_dependency_scope':True}
    return cfg,run,revision,relevant,ticket


def test_p1_only_repair_accepts_unrelated_cube_drift_without_repin(tmp_path,monkeypatch):
    cfg,run,revision,relevant,ticket=setup_run(tmp_path,monkeypatch)
    original_digest=cfg['digest'];original_inputs=dict(cfg['inputs'])
    with pytest.raises(ValueError,match='input drift'):contract.validate(cfg,run=run)
    common.write_json(run/'p1_runtime_revisions/001.json',revision)
    contract.validate(cfg,run=run)
    assert cfg['digest']==original_digest and cfg['inputs']==original_inputs
    relevant.write_bytes(b'changed-training-input')
    with pytest.raises(ValueError,match='input drift'):contract.validate(cfg,run=run)


def test_full_plan_still_checks_cubeplace_identity(tmp_path,monkeypatch):
    cfg,run,revision,*_=setup_run(tmp_path,monkeypatch,include_long_term=True)
    common.write_json(run/'p1_runtime_revisions/001.json',revision)
    with pytest.raises(ValueError,match='input drift'):contract.validate(cfg,run=run)


def test_operational_revision_rejects_budget_and_verification_drift(tmp_path,monkeypatch):
    cfg,run,revision,relevant,ticket=setup_run(tmp_path,monkeypatch)
    revision['budget_changed']=True
    common.write_json(run/'p1_runtime_revisions/001.json',revision)
    with pytest.raises(ValueError,match='revision chain'):contract.validate(cfg,run=run)
    revision['budget_changed']=False
    common.write_json(run/'p1_runtime_revisions/001.json',revision)
    common.write_json(ticket,{'status':'FAIL'})
    with pytest.raises(ValueError,match='verification drift'):contract.validate(cfg,run=run)


def test_operational_repair_retains_source_drift_guard(tmp_path,monkeypatch):
    cfg,run,revision,*_=setup_run(tmp_path,monkeypatch)
    common.write_json(run/'p1_runtime_revisions/001.json',revision)
    monkeypatch.setattr(contract,'source_identity',lambda:{'unexpected.py':'different'})
    with pytest.raises(ValueError,match='source drift'):contract.validate(cfg,run=run)
