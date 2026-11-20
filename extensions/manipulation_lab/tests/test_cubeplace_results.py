import pytest
from manipulation_lab.cubeplace_results import paired_results
from manipulation_lab.storage import ROOT


def test_foreign_stage_and_incomplete_model_set_are_rejected():
    freeze = ROOT / 'configs/cubeplace_memory_20261009/INITIAL_STATES.json'
    with pytest.raises(ValueError, match='registered home'):
        paired_results({}, freeze, stage='spatial')
    with pytest.raises(ValueError, match='four fixed'):
        paired_results({}, freeze)
