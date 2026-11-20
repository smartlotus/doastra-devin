import unicodedata

from manipulation_lab import cubeplace_monitor as m


def test_read_only_keys_consume_scancodes():
    for chars in [('F',), ('R',), ('P',), ('\xe0', 'P'), ('\x00', ';')]:
        keys = iter(chars)
        assert not m.observe_key(lambda: next(keys))
        assert list(keys) == []
    assert m.observe_key(lambda: 'Q')


def test_terminal_failure_overrides_old_running_progress_and_wraps():
    d = {'state': {'status': 'FAILED', 'error': 'unit failed'}, 'progress': {'status': 'RUNNING'},
         'pause_requested': False, 'units': [], 'operation': 'C:/' + 'long/path/' * 20, 'log': 'log'}
    for width in [48, 72, 112]:
        result = m.render(d, width)
        assert '失败' in result and 'unit failed' in result and '预计剩余' in result
        assert all(sum(2 if unicodedata.east_asian_width(c) in ('F', 'W') else 1 for c in line) <= width for line in result.splitlines())
    d['state'] = {'status': 'STARTING'}
    d['pause_requested'] = True
    assert '暂停请求中' in m.render(d)


def test_missing_horizon_rate_does_not_invent_eta():
    d = {'pause_requested': False, 'operation': 'fixture', 'log': 'fixture', 'units': [
        {'label': 'H4', 'kind': 'evaluation', 'execution_steps': 4, 'total': 20,
         'progress': {'status': 'COMPLETE', 'done': 20, 'elapsed_seconds': 100}},
        {'label': 'H1', 'kind': 'evaluation', 'execution_steps': 1, 'total': 20, 'progress': None}]}
    assert '未知（需同类H1/H4单元实测速率）' in m.render(d)
