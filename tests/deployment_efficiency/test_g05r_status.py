"""Tests for the live status dashboard.

The dashboard is the thing a human reads while a multi-hour round runs, so what
matters is that it never lies: the bar matches the counts, the width fits an
80-column console, a stalled heartbeat is called out, and an ETA that no longer
fits the authorization says so. All of those are asserted here on a synthetic round
directory, so no real run is needed and nothing under runs/ is touched.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g05r_status as status  # noqa: E402


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')


def build_round(root, *, done=2, expected=10, success=1, quiet_seconds=0,
                cap_hours=8.0, wall_s=60.0, paused=False):
    run = Path(root) / 'g05r_test_round'
    (run / 'receipts').mkdir(parents=True, exist_ok=True)
    write(run / 'authorization.json', {
        'schema': 'deployment-efficiency-authorization-v1', 'execution_enabled': True,
        'authorized_by_user': 'test', 'protocol_digest': 'a' * 64, 'cap_hours': cap_hours,
        'authorized_actions': ['evaluate-fixed-models', 'evaluate-compact-student']})
    write(run / 'DISPATCH_ORDER.json', {'models': ['teacher_ddpm100',
                                                  'BC_ONLY_seed5101']})
    write(run / 'DISPATCH_STATE.json', {'round': 'forensic', 'finished': False})
    stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    write(run / 'heartbeat.json', {'status': 'RUNNING', 'completed': done,
                                   'expected': expected, 'model': 'teacher_ddpm100',
                                   'updated_utc': stamp})
    write(run / 'budget_ledger.json', {'spent_seconds': done * wall_s, 'entries': []})
    for index in range(done):
        receipt = run / 'receipts' / f'u{index}.json'
        conditions = ['home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020',
                      'joint_y_p020']
        write(receipt, {
            'kind': 'quality', 'protocol_id': 'p', 'model_id': 'teacher_ddpm100',
            'condition': conditions[index % len(conditions)],
            'reset_seed': 20261201 + index, 'wall_s': wall_s,
            'success': index < success})
        if quiet_seconds:
            # the monitor judges progress by the newest committed unit, not by a
            # timestamp field, so the silence has to be real
            when = time.time() - quiet_seconds
            os.utime(receipt, (when, when))
    if paused:
        (run / 'STOP').write_text('test pause', encoding='utf-8')
    return run


class Rendering(unittest.TestCase):
    def test_progress_bar_endpoints(self):
        self.assertEqual(status.bar(0, 10, 10), '[' + '-' * 10 + ']')
        self.assertEqual(status.bar(10, 10, 10), '[' + '#' * 10 + ']')
        self.assertEqual(status.bar(5, 10, 10), '[' + '#' * 5 + '-' * 5 + ']')

    def test_human_scales(self):
        self.assertEqual(status.human(30), '30s')
        self.assertEqual(status.human(600), '10.0min')
        self.assertEqual(status.human(7200), '2.00h')

    def test_the_condition_strip_reports_where_the_time_goes(self):
        rows = [{'body': {'model_id': 'teacher_ddpm100', 'condition': 'home',
                          'success': True, 'wall_s': 90.0}},
                {'body': {'model_id': 'teacher_ddpm100', 'condition': 'home',
                          'success': False, 'wall_s': 210.0}},
                {'body': {'model_id': 'teacher_ddpm100', 'condition': 'joint_x_p020',
                          'success': False, 'wall_s': 200.0}}]
        text = '\n'.join(status.condition_strip(rows, 'teacher_ddpm100'))
        self.assertIn('home 1/2 50% 150s', text)
        self.assertIn('x_p020 0/1 0% 200s', text)

    def test_short_model_names_are_compact(self):
        self.assertEqual(status.short_model('teacher_ddpm100'), 'teacher')
        self.assertEqual(status.short_model('BC_ONLY_seed5101'), 'BC5101')
        self.assertEqual(status.short_model('DISTILLED_seed5102'), 'KD5102')


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.runs = Path(self.tmp.name) / 'runs'

    def test_every_line_fits_an_eighty_column_console(self):
        build_round(self.runs)
        for line in status.dashboard(runs_root=self.runs):
            self.assertLessEqual(len(line), 80, line)

    def test_counts_bar_and_table_agree(self):
        build_round(self.runs, done=2, expected=10)
        text = '\n'.join(status.dashboard(runs_root=self.runs))
        self.assertIn('2/10', text)
        self.assertIn('teacher_ddpm100', text)
        self.assertIn('BC_ONLY_seed5101', text)
        self.assertIn('success', text)

    def test_a_stalled_round_is_called_out(self):
        build_round(self.runs, quiet_seconds=3600)
        text = '\n'.join(status.dashboard(runs_root=self.runs))
        self.assertIn('WARNING', text)
        self.assertIn('may have been killed', text)
        self.assertIn('nothing is lost', text)
        self.assertIn('threshold', text)

    def test_recent_activity_has_no_warning(self):
        build_round(self.runs, quiet_seconds=5)
        text = '\n'.join(status.dashboard(runs_root=self.runs))
        self.assertNotIn('WARNING', text)

    def test_a_slow_but_healthy_unit_does_not_warn(self):
        # A teacher failure runs the full 1000 steps and has been observed at ~5 min,
        # which is why the threshold is a floor of ten minutes rather than five.
        build_round(self.runs, quiet_seconds=400)
        text = '\n'.join(status.dashboard(runs_root=self.runs))
        self.assertNotIn('WARNING', text)

    def test_an_eta_over_the_cap_is_called_out(self):
        build_round(self.runs, done=1, expected=1000, cap_hours=0.1, wall_s=600.0)
        text = '\n'.join(status.dashboard(runs_root=self.runs))
        self.assertIn('BUDGET_EXHAUSTED', text)

    def test_an_empty_runs_root_says_so(self):
        (self.runs).mkdir(parents=True, exist_ok=True)
        text = '\n'.join(status.dashboard(runs_root=self.runs))
        self.assertIn('nothing dispatched', text)

    def test_a_paused_round_says_so_and_does_not_cry_stall(self):
        # A pause is a deliberate stop, so the stall warning must stay silent however
        # long the round has been quiet.
        build_round(self.runs, quiet_seconds=7200, paused=True)
        text = '\n'.join(status.dashboard(runs_root=self.runs))
        self.assertIn('paused', text)
        self.assertIn('PAUSED', text)
        self.assertIn('恢复G05R取证重放.bat', text)
        self.assertNotIn('WARNING', text)

    def test_the_next_step_line_is_present(self):
        build_round(self.runs)
        text = '\n'.join(status.dashboard(runs_root=self.runs))
        self.assertIn('next', text)
        self.assertIn('G06', text)

    def test_the_real_project_renders(self):
        text = '\n'.join(status.dashboard())
        self.assertIn('G05R', text)
        for line in text.splitlines():
            self.assertLessEqual(len(line), 80, line)


if __name__ == '__main__':
    unittest.main()
