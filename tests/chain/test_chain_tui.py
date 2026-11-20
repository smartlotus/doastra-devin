"""CPU tests for the read-only chain TUI: the screen must report, never decorate.

Each test breaks the evidence on purpose and asserts the picture changes with it.  A monitor that
prints a remembered or defaulted number is worse than no monitor, because it looks like progress.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import l1_chain_monitor as monitor  # noqa: E402


def base_snapshot():
    return {'clock': '12:00:00', 'observed_utc': 'x', 'stop_present': False, 'disk_free_gib': 100.0,
            'gpu': {'memory': '1/2 MiB', 'util': 5, 'temp': 40}, 'power': '电源：外接电源 100%',
            'alive': {}, 'root': 'r', 'digest12': 'abcd', 'cap_hours': 15.0, 'ledger': 1.0,
            'stages': [], 'totals': {'train_done': 0, 'train_total': 8, 'eval_done': 0,
                                     'eval_total': 40},
            'current': None, 'eta': None, 'events': [], 'conditions': ['home'],
            'model_order': [], 'analysis': None, 'integrity': {'checked': True, 'files': 56,
                                                               'drift_count': 0, 'drift': []},
            'chain': {'present': False, 'outcome': None, 'running': False, 'steps': []},
            's2': {'title': 'S2', 'present': False, 'record': None},
            's3': {'title': 'S3', 'present': False, 'record': None},
            's3_admission': None}


def test_success_count_comes_from_the_gate_not_a_default():
    snap = base_snapshot()
    snap['conditions'] = ['home']
    snap['model_order'] = [('queue_a', 'ABS', 4421)]
    snap['stages'] = [{'kind': 'evaluation', 'models': {('queue_a', 'ABS', 4421): [
        {'cell': {'condition': 'home', 'run': 'x'}, 'id': 'q', 'state': 'GATE PASS',
         'gate': {'successes': 17, 'verdict': 'PASS'}, 'done': 50, 'expected': 50,
         'seconds': 300, 'rate': 0.17}]}}, {'kind': 'training', 'rows': []}]
    text = monitor.render_text(snap, 112, 40)
    assert '✔ 17' in text
    snap['stages'][0]['models'][('queue_a', 'ABS', 4421)][0]['gate'] = {'successes': 3}
    assert '✔ 17' not in monitor.render_text(snap, 112, 40)
    assert '✔ 3' in monitor.render_text(snap, 112, 40)


def test_pause_requested_and_pause_acknowledged_are_different_lines():
    snap = base_snapshot()
    snap['stop_present'] = True
    snap['current'] = {'label': '训练 x', 'done': 1, 'expected': 5000, 'loss': None, 'rate': 3.0,
                       'remaining': 10, 'age': 1}
    assert '请求中，尚未落停' in monitor.render_text(snap, 112, 40)
    snap['current'] = None
    text = monitor.render_text(snap, 112, 40)
    assert '请求中，尚未落停' not in text
    assert '已暂停：没有活跃作业' in text


def test_missing_cost_basis_refuses_to_print_a_fake_eta():
    snap = base_snapshot()
    snap['eta'] = {'models_left': 6, 'cells_left': 40, 'model_seconds_basis': None,
                   'cell_seconds_basis': None, 'cell_basis_label': '历史收据口径',
                   'hours': None, 'unknown': ['训练或评测单格秒数缺实测，不给虚假 ETA']}
    text = monitor.render_text(snap, 112, 40)
    assert '无法给出' in text
    assert '预计   剩余' not in text


def test_closed_source_closure_drift_is_shown_as_drift():
    snap = base_snapshot()
    text = monitor.render_text(snap, 112, 40)
    assert '56/56 逐字节一致' in text
    snap['integrity'] = {'checked': True, 'files': 56, 'drift_count': 2,
                         'drift': ['src/spatial/a.py', 'src/spatial/b.py']}
    text = monitor.render_text(snap, 112, 40)
    assert '54/56' in text and 'src/spatial/a.py' in text


def test_dispatch_log_with_back_to_back_pretty_json_yields_events_not_braces():
    """Regression: line-by-line parsing of the trainer log printed '{' and lost every real event."""
    text = ('=== 2026-10-01T09:58:23Z python train.py ===\n'
            + json.dumps({'status': 'COMPLETE', 'run': 'runs/x/train_a', 'recorded_utc':
                          '2026-10-01T10:00:00+00:00', 'pruned': ['step_000000']}, indent=2)
            + '\n'
            + json.dumps({'status': 'HALTED', 'job': 'eval_b', 'detail': 'gate unreadable'},
                         indent=2)
            + '\n')
    events = monitor.parse_dispatch_log(text, limit=10)
    assert len(events) == 3, events
    assert any('train_a' in line and 'COMPLETE' in line for line in events)
    assert any('HALTED' in line and 'gate unreadable' in line for line in events)
    assert not any(line.strip() == '{' for line in events)


def test_unparseable_log_block_is_kept_not_swallowed():
    events = monitor.parse_dispatch_log('{ this is not json\nsecond line\n', limit=5)
    assert events and 'this is not json' in events[0]


def test_condition_columns_follow_the_snapshot_not_a_hardcoded_five():
    snap = base_snapshot()
    snap['conditions'] = ['home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020']
    snap['stages'] = [{'kind': 'evaluation', 'models': {}}, {'kind': 'training', 'rows': []}]
    header = [line for line in monitor.render_text(snap, 140, 40).splitlines()
              if line.strip().startswith('模型')][0]
    assert header.count('home') == 1 and 'x−2cm' in header and 'y+2cm' in header
    snap['conditions'] = ['home', 'joint_x_m020']
    header2 = [line for line in monitor.render_text(snap, 140, 40).splitlines()
               if line.strip().startswith('模型')][0]
    assert 'y+2cm' not in header2


def test_live_snapshot_reports_the_real_campaign_and_no_drift():
    """The shipped picture against the run that is actually on disk right now."""
    snap = monitor.snapshot()
    if not snap['root']:
        pytest.skip('no frozen campaign on this machine')
    assert len(snap['conditions']) == 5, snap['conditions']
    assert snap['integrity']['drift_count'] == 0
    assert snap['totals']['train_total'] == 8 and snap['totals']['eval_total'] == 40
    text = monitor.render_text(snap)
    assert snap['digest12'] in text
    assert '总进度' in text


def test_a_terminal_report_left_by_a_pause_is_called_stale_on_screen(tmp_path, monkeypatch):
    """CHAIN_FINAL is written on ABORTED_STOP too, so its existence must not read as 'finished'.

    Both directions are pinned: a terminal report whose outcome differs from the live chain outcome is
    stale and the screen says so in words, and a matching one is not - a monitor that only ever says
    'stale' would be as misleading as one that never says it.
    """
    chain_dir = tmp_path / 'chain'
    chain_dir.mkdir()
    monkeypatch.setattr(monitor, 'CHAIN_DIR', chain_dir)
    (chain_dir / 'CHAIN_FINAL.json').write_text(json.dumps(
        {'chain_outcome': 'ABORTED_STOP', 'chain_outcome_utc': '2026-10-01T16:15:52Z',
         'chain_complete': False}), encoding='utf-8')
    (chain_dir / 'CHAIN_STATE.json').write_text(json.dumps(
        {'chain_outcome': 'WAITING_PREDECESSOR'}), encoding='utf-8')
    state = monitor.chain_final_state()
    assert state['present'] and state['stale'] and state['live_outcome'] == 'WAITING_PREDECESSOR'
    snap = base_snapshot()
    snap['chain_final'] = state
    text = monitor.render_text(snap)
    assert '陈旧' in text and 'ABORTED_STOP' in text
    (chain_dir / 'CHAIN_STATE.json').write_text(json.dumps(
        {'chain_outcome': 'ABORTED_STOP'}), encoding='utf-8')
    current = monitor.chain_final_state()
    assert current['present'] and not current['stale']
    snap['chain_final'] = current
    assert '陈旧' not in monitor.render_text(snap)


def test_no_terminal_report_yet_is_stated_rather_than_left_blank(tmp_path, monkeypatch):
    chain_dir = tmp_path / 'chain'
    chain_dir.mkdir()
    (chain_dir / 'CHAIN_STATE.json').write_text(json.dumps(
        {'chain_outcome': 'WAITING_GPU'}), encoding='utf-8')
    monkeypatch.setattr(monitor, 'CHAIN_DIR', chain_dir)
    state = monitor.chain_final_state()
    assert state == {'present': False, 'outcome': None, 'written_utc': None,
                     'chain_complete': None, 'live_outcome': 'WAITING_GPU', 'stale': False}
    snap = base_snapshot()
    snap['chain_final'] = state
    assert '未写入' in monitor.render_text(snap)


def test_the_screen_reads_the_same_decision_files_the_chain_hands_off_on():
    """Two consumers of one rule: the step table names the artifact, and so must the monitor."""
    steps = {step['id']: step for step in json.loads(
        monitor.STEPS_PATH.read_text(encoding='utf-8'))['steps']}
    for step_id, constant in (('s2_cost_probe_and_campaign', 'S2_DECISION'),
                              ('s3_method_pilot_campaign', 'S3_DECISION')):
        expected = monitor.ROOT / steps[step_id]['done_when']['path']
        assert getattr(monitor, constant) == expected, (
            f"{constant} points somewhere the chain never writes, so the stage would look undecided")
