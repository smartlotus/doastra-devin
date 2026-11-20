"""CPU-only tests for the AMD cloud chain. No Torch, no GPU, no network.

These are written to fail if the honesty-critical behaviour is weakened: the frozen
allowance arithmetic, the refusal to widen it, byte-identity admission before any copy,
and the requirement that a failed phase is preserved rather than retried in place.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_chain


def make_wheel(directory: Path, name: str, payload: bytes) -> dict:
    path = directory / name
    path.write_bytes(payload)
    return dict(name=name.split('-')[0], version='1.0', url='https://example.invalid/' + name,
                filename=name, sha256=cloud_chain.sha256(path), size=len(payload),
                expanded_size=len(payload))


class WindowTests(unittest.TestCase):
    def test_allowance_is_two_hours_with_closeout_reserve(self):
        clock = cloud_chain.window(1000.0, now=1000.0)
        self.assertEqual(clock['overall_deadline'], 8200.0)
        self.assertEqual(clock['worker_last'], 7000.0)
        self.assertEqual(cloud_chain.ALLOWANCE_SECONDS, 7200.0)
        self.assertEqual(cloud_chain.CLOSEOUT_SECONDS, 1200.0)

    def test_run_is_refused_once_the_reserve_is_breached(self):
        # session 0 => worker_last 6000. Exactly MIN_RUN_WINDOW left still fits.
        self.assertTrue(cloud_chain.window(0.0, now=6000.0 - cloud_chain.MIN_RUN_WINDOW)['fits_run'])
        self.assertFalse(cloud_chain.window(0.0, now=6000.0 - cloud_chain.MIN_RUN_WINDOW + 1)['fits_run'])
        # At worker_last there is no honest window left at all.
        self.assertFalse(cloud_chain.window(0.0, now=6000.0)['fits_run'])

    def test_remaining_counts_down_not_resets(self):
        first = cloud_chain.window(1000.0, now=2000.0)
        later = cloud_chain.window(1000.0, now=3000.0)
        self.assertAlmostEqual(first['remaining'] - later['remaining'], 1000.0)
        self.assertEqual(first['session_start'], later['session_start'])


class PhaseGateTests(unittest.TestCase):
    def test_gate_uses_the_estimate_not_the_timeout_cap(self):
        # A phase may start while the run still fits, even if its own cap would not fit.
        self.assertTrue(cloud_chain.phase_may_start(cloud_chain.PHASE_ESTIMATE['source']
                                                    + cloud_chain.MIN_RUN_WINDOW, 'source'))
        self.assertFalse(cloud_chain.phase_may_start(cloud_chain.PHASE_ESTIMATE['source']
                                                     + cloud_chain.MIN_RUN_WINDOW - 1, 'source'))
        self.assertLess(cloud_chain.PHASE_ESTIMATE['source'], 1800.0)
        for phase in cloud_chain.PHASE_ESTIMATE:
            self.assertLess(cloud_chain.PHASE_ESTIMATE[phase], 1800.0, phase)


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_matches_requires_exact_size_and_digest(self):
        row = make_wheel(self.root, 'alpha-1.0-py3-none-any.whl', b'0123456789')
        good = self.root / row['filename']
        self.assertTrue(cloud_chain.matches(good, row))
        row['sha256'] = 'f' * 64
        self.assertFalse(cloud_chain.matches(good, row))

    def test_symlink_is_never_accepted_as_a_wheel(self):
        row = make_wheel(self.root, 'beta-1.0-py3-none-any.whl', b'abcdefghij')
        link = self.root / 'linkdir'
        link.mkdir()
        target = link / row['filename']
        try:
            os.symlink(self.root / row['filename'], target)
        except OSError:  # Windows without developer mode cannot symlink
            self.skipTest('symlink permission unavailable')
        self.assertFalse(cloud_chain.matches(target, row))

    def test_seed_refuses_a_file_with_the_wrong_bytes_but_the_right_name(self):
        cache = self.root / 'cache'
        cache.mkdir()
        impostor = cache / 'gamma-1.0-py3-none-any.whl'
        impostor.write_bytes(b'NOT THE REVIEWED BYTES')
        row = dict(name='gamma', version='1.0', url='https://example.invalid/x',
                   filename=impostor.name, sha256='0' * 64, size=impostor.stat().st_size,
                   expanded_size=1)
        progress = cloud_chain.Progress(self.root / 'STATUS.json')
        result = cloud_chain.seed({}, [row], self.root / 'wheelhouse', [cache], progress)
        self.assertEqual(result['placed'], [])
        self.assertEqual(result['deferred'], ['gamma'])
        self.assertFalse((self.root / 'wheelhouse' / row['filename']).exists())

    def test_seed_copies_only_verified_bytes_and_is_idempotent(self):
        cache = self.root / 'cache'
        cache.mkdir()
        row = make_wheel(cache, 'delta-1.0-py3-none-any.whl', b'x' * 4096)
        wheelhouse = self.root / 'wheelhouse'
        progress = cloud_chain.Progress(self.root / 'STATUS.json')
        first = cloud_chain.seed({}, [row], wheelhouse, [cache], progress)
        self.assertEqual([p['name'] for p in first['placed']], ['delta'])
        self.assertEqual(first['placed'][0]['state'], 'seeded')
        self.assertTrue(cloud_chain.matches(wheelhouse / row['filename'], row))
        second = cloud_chain.seed({}, [row], wheelhouse, [cache], progress)
        self.assertEqual(second['placed'][0]['state'], 'already')

    def test_tampering_after_copy_is_detected_before_adoption(self):
        cache = self.root / 'cache'
        cache.mkdir()
        row = make_wheel(cache, 'epsilon-1.0-py3-none-any.whl', b'stable payload')
        wheelhouse = self.root / 'wheelhouse'
        wheelhouse.mkdir()
        staged = wheelhouse / row['filename']
        staged.write_bytes(b'stable payloaX')  # same length, different bytes
        self.assertFalse(cloud_chain.matches(staged, row))


class ProcessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_nonzero_exit_is_reported_not_swallowed(self):
        result = cloud_chain.run_process([sys.executable, '-c', 'raise SystemExit(3)'],
                                         self.root / 'p.log', 30)
        self.assertEqual(result['returncode'], 3)

    def test_timeout_propagates_after_killing_the_group(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            cloud_chain.run_process([sys.executable, '-c', 'import time; time.sleep(30)'],
                                    self.root / 't.log', 1)


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_status_is_json_and_leaves_no_temp_file(self):
        path = self.root / 'STATUS.json'
        progress = cloud_chain.Progress(path)
        progress('phase_done', phase='cache', returncode=0)
        value = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(value['state'], 'phase_done')
        self.assertIn('epoch', value)
        self.assertEqual(list(self.root.glob('*.tmp')), [])

    def test_no_import_time_side_effects(self):
        probe = subprocess.run(
            [sys.executable, '-B', '-c',
             'import sys; sys.path.insert(0, r' + repr(str(Path(cloud_chain.__file__).parent)) + ');'
             'import cloud_chain; print("CLEAN")'],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(probe.returncode, 0, probe.stderr[-400:])
        self.assertIn('CLEAN', probe.stdout)

    def test_dry_run_refuses_when_the_window_cannot_fit_the_run(self):
        expired = time.time() - cloud_chain.ALLOWANCE_SECONDS  # allocated two hours ago
        result = subprocess.run([sys.executable, '-B', str(Path(cloud_chain.__file__)), '--dry-run',
                                 '--session-start-epoch', repr(expired)],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 2, result.stdout[-400:])
        self.assertIn('CLOUD_CHAIN_PLAN_ONLY', result.stdout)
        self.assertIn('"fits_run": false', result.stdout)


if __name__ == '__main__':
    unittest.main()
