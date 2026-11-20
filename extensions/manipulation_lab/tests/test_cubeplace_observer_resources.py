from manipulation_lab.runtime import is_observer


def test_only_read_only_cubeplace_commands_are_observers():
    assert is_observer(['python', '-m', 'manipulation_lab.cubeplace_monitor', '--operation', 'run'])
    assert is_observer(['python', '-m', 'manipulation_lab.cubeplace_control', 'preview'])
    assert not is_observer(['python', '-m', 'manipulation_lab.cubeplace_control', 'resume'])
    assert not is_observer(['python', '-m', 'manipulation_lab.cubeplace_unit', '--unit', 'CP1'])
    assert is_observer(['python', '-m', 'manipulation_lab', 'cubeplace-observe', '--operation', 'run'])
    assert is_observer(['python', '-m', 'manipulation_lab', 'cubeplace-control', 'preview'])
    assert not is_observer(['python', '-m', 'manipulation_lab', 'cubeplace-control', 'resume'])
