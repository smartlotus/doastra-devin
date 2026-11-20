"""N9 battery guard decision logic: scripted power readings against a scratch STOP marker.

Every test drives run_guard with an injected power source and a scratch control root, so the
project-root STOP that a real campaign answers to is never created or deleted by a test - the
same separation resolve_control_root enforces for development runs.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'tests')]
import n9_battery_guard as guard  # noqa: E402


def reading(ac='battery', percent=95):
    return {'ac': ac, 'percent': percent, 'seconds_left': 3600}


class GuardTests(unittest.TestCase):
    def run_scripted(self, readings, **kwargs):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        stop, state = base / 'STOP', base / 'guard'
        feed = iter(readings)
        kwargs.setdefault('power_fn', lambda: next(feed))
        kwargs.setdefault('sleep_fn', lambda s: None)
        kwargs.setdefault('max_polls', len(readings))
        kwargs.setdefault('log_fn', lambda *a, **k: None)
        result = guard.run_guard(stop, state, **kwargs)
        heartbeat = json.loads((state / 'heartbeat.json').read_text(encoding='utf-8'))
        return stop, result, heartbeat

    def test_sustained_low_battery_requests_pause_once_then_latches(self):
        stop, result, heartbeat = self.run_scripted(
            [reading(percent=41), reading(percent=39), reading(percent=38), reading(percent=20)])
        marker = json.loads(stop.read_text(encoding='utf-8'))
        self.assertIn('38%', marker['reason'])
        self.assertEqual(marker['battery_percent'], 38)
        self.assertEqual(marker['stage'], 'n9')
        self.assertEqual(result['pauses_requested'], 1)
        self.assertTrue(result['latched'])
        self.assertFalse(heartbeat['armed'])

    def test_ac_power_never_pauses_even_when_nearly_empty(self):
        stop, result, _ = self.run_scripted([reading(ac='ac', percent=5)] * 4)
        self.assertFalse(stop.exists())
        self.assertEqual(result['pauses_requested'], 0)

    def test_unknown_readings_never_pause(self):
        stop, result, _ = self.run_scripted(
            [reading(percent=None), reading(ac='unknown', percent=30)] * 3)
        self.assertFalse(stop.exists())
        self.assertEqual(result['pauses_requested'], 0)

    def test_debounce_streak_resets_on_a_good_reading(self):
        stop, result, _ = self.run_scripted(
            [reading(percent=39), reading(percent=60), reading(percent=39)])
        self.assertFalse(stop.exists())
        self.assertEqual(result['pauses_requested'], 0)

    def test_an_existing_operator_marker_is_not_clobbered(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.addCleanup(tmp.cleanup)
        stop, state = Path(tmp.name) / 'STOP', Path(tmp.name) / 'guard'
        stop.write_text(json.dumps({'requested': '2026-09-22', 'stage': 'n9',
                                    'reason': 'operator pause'}), encoding='utf-8')
        result = guard.run_guard(stop, state, power_fn=iter([reading(percent=30)] * 3).__next__,
                                 sleep_fn=lambda s: None, max_polls=3, log_fn=lambda *a, **k: None)
        self.assertEqual(result['pauses_requested'], 1)
        self.assertEqual(json.loads(stop.read_text(encoding='utf-8'))['reason'], 'operator pause')

    def test_rearm_needs_ac_and_charge_then_a_new_low_streak_pauses_again(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.addCleanup(tmp.cleanup)
        stop, state = Path(tmp.name) / 'STOP', Path(tmp.name) / 'guard'
        feed = iter([reading(percent=39), reading(percent=38),   # pause, latch
                     reading(ac='ac', percent=60)])              # re-arm
        result = guard.run_guard(stop, state, power_fn=lambda: next(feed), sleep_fn=lambda s: None,
                                 max_polls=3, log_fn=lambda *a, **k: None)
        self.assertEqual(result['pauses_requested'], 1)
        self.assertEqual(json.loads(stop.read_text(encoding='utf-8'))['battery_percent'], 38)
        # The operator resumes: the designed resume path deletes STOP, so the next battery
        # event writes a fresh marker of its own rather than inheriting the stale one.
        stop.unlink()
        feed = iter([reading(percent=35), reading(percent=34)])
        result = guard.run_guard(stop, state, power_fn=lambda: next(feed), sleep_fn=lambda s: None,
                                 max_polls=2, log_fn=lambda *a, **k: None)
        self.assertEqual(result['pauses_requested'], 1)
        self.assertEqual(json.loads(stop.read_text(encoding='utf-8'))['battery_percent'], 34)

    def test_rearm_refused_while_still_on_battery(self):
        stop, result, _ = self.run_scripted(
            [reading(percent=39), reading(percent=38),          # pause, latch
             reading(percent=90), reading(percent=20),          # battery: stay latched
             reading(ac='ac', percent=40)])                     # AC but below reset: stay latched
        self.assertEqual(result['pauses_requested'], 1)

    def test_guard_stop_marker_exits_without_touching_the_campaign(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.addCleanup(tmp.cleanup)
        stop, state = Path(tmp.name) / 'STOP', Path(tmp.name) / 'guard'
        state.mkdir(parents=True)
        (state / 'STOP').write_text('stop the guard', encoding='utf-8')
        result = guard.run_guard(stop, state, power_fn=lambda: reading(percent=10),
                                 sleep_fn=lambda s: None, log_fn=lambda *a, **k: None)
        self.assertEqual(result['polls'], 1)
        self.assertFalse(stop.exists())

    @unittest.skipUnless(os.name == 'nt', 'the execution-state hold is Windows-only')
    def test_guard_holds_a_system_awake_request_for_its_lifetime(self):
        # Modern Standby (S0) laptops enter standby on screen-off regardless of the
        # 'sleep after = never' timeout unless a process holds ES_SYSTEM_REQUIRED - the
        # overnight 2026-09-23 campaign freeze was exactly that (Kernel-Power 506,
        # 'AC/DC Display Burst'), so the guard must hold the request start to finish.
        calls = []
        with patch.object(guard.ctypes.windll.kernel32, 'SetThreadExecutionState',
                          side_effect=lambda flags: calls.append(flags) or 1):
            _, _, heartbeat = self.run_scripted([reading(percent=95)] * 2)
        self.assertEqual(calls, [guard.ES_CONTINUOUS | guard.ES_SYSTEM_REQUIRED,
                                 guard.ES_CONTINUOUS])
        self.assertTrue(heartbeat['keep_awake'])

    @unittest.skipUnless(os.name == 'nt', 'the execution-state hold is Windows-only')
    def test_awake_hold_is_released_while_paused_on_battery(self):
        # 2026-09-24 lesson: the guard paused the campaign at 40% as designed, but the held
        # awake request kept the machine burning battery until Windows force-slept it at
        # 03:01. While the campaign is paused on battery the guard must let the machine
        # sleep, and re-acquire the request once AC returns or the campaign is active again.
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.runtime')
        self.addCleanup(tmp.cleanup)
        stop, state = Path(tmp.name) / 'STOP', Path(tmp.name) / 'guard'
        poll = {'n': 0}

        def power():
            poll['n'] += 1
            if poll['n'] == 2:
                stop.write_text(json.dumps({'reason': 'operator pause'}), encoding='utf-8')
                return reading(percent=80)           # paused on battery: release the hold
            if poll['n'] == 3:
                return reading(ac='ac', percent=80)  # AC back while still paused: re-acquire
            return reading(percent=80)

        calls = []
        with patch.object(guard.ctypes.windll.kernel32, 'SetThreadExecutionState',
                          side_effect=lambda flags: calls.append(flags) or 1):
            guard.run_guard(stop, state, power_fn=power, sleep_fn=lambda s: None,
                            max_polls=3, log_fn=lambda *a, **k: None)
        hold = guard.ES_CONTINUOUS | guard.ES_SYSTEM_REQUIRED
        release = guard.ES_CONTINUOUS
        self.assertEqual(calls, [hold, release, hold, release])
        self.assertTrue(json.loads((state / 'heartbeat.json').read_text(encoding='utf-8'))
                        ['keep_awake'])

    def test_once_mode_prints_a_reading_and_never_writes(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as folder:
            stop = Path(folder) / 'STOP'
            with patch.object(guard, 'read_power', return_value=reading(percent=0)):
                self.assertEqual(guard.main(['--once', '--stop-path', str(stop),
                                             '--state-dir', str(Path(folder) / 'guard')]), 0)
            self.assertFalse(stop.exists())


if __name__ == '__main__':
    unittest.main()
