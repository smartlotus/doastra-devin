import pytest
from research import mainline_matched_audit as audit
from research.skill_recovery import common

def test_running_trial_is_not_read_as_completed_result(tmp_path,monkeypatch):
    common.write_json(tmp_path/'PIPELINE_STATE.json',{'status':'RUNNING'})
    monkeypatch.setattr(audit.config,'RUN',tmp_path)
    monkeypatch.setattr(audit.config,'load',lambda:{})
    with pytest.raises(ValueError,match='not complete'):audit.audit()
