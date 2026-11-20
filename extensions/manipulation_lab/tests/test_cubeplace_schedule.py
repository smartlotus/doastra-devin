import pytest
from manipulation_lab.cubeplace_schedule import schedule, remaining_budget


def test_registered_budget_and_episode_totals():
    dev, confirmation = schedule(), schedule('confirmation')
    assert dev['reserved_unit_seconds'] == 13200
    assert dev['episode_cap'] == 108
    assert confirmation['reserved_unit_seconds'] == 6000
    assert confirmation['episode_cap'] == 200
    assert remaining_budget(dev, {'CP1': 600})['remaining_seconds'] == 13800
    assert remaining_budget(dev, {'CP1': 14400})['exhausted']
    with pytest.raises(ValueError, match='invalid'):
        remaining_budget(dev, {'CP1': float('nan')})
    with pytest.raises(ValueError, match='Foreign'):
        remaining_budget(dev, {'other': 1})
