"""Drive the actual portability adapter through the previously blocked step."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_replay import Env, fixture, integration, pose_match, restore, PACKAGE, ROOT

HERE = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(f'{PACKAGE}.{name}', HERE/filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = load('recovery_replay_base', 'replay_002.py')
adapter = load('recovery_replay_portability', 'replay_portability.py')


class PortabilityReadyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, cls.raw, _ = fixture()

    def replay(self, *, corrupt=False, large=False):
        class MeasuredEnv(Env):
            def step(self, action):
                value = super().step(action)
                if self.current_step == 243:
                    value[-1]['dxy'] = .11 if large else math.nextafter(.1, 0.)
                return value
        env = MeasuredEnv()
        if corrupt:
            env.corrupt_at = 243
        guard = lambda: base.require(env.current_step < 243, 'synthetic next operation stop')
        policy = dict(self.spec, portability=adapter.PORTABILITY)
        comparator = base.compare
        with tempfile.TemporaryDirectory(prefix='portability-ready-', dir=ROOT.parent) as folder:
            output = Path(folder)
            with patch.multiple(base, SOURCE_BYTES=len(self.raw), SOURCE_SHA=base.proof(self.raw)['sha256'],
                                integration=integration, restore=restore):
                worker = adapter.run(policy, self.raw, output, env, None, pose_match, guard)
            readout = json.loads((output/adapter.READOUT_NAME).read_bytes())
            raw = (output/adapter.LOG_NAME).read_bytes()
            rows = [json.loads(line) for line in raw.splitlines()]
            self.assertEqual(readout['comparison_log'], dict(path=adapter.LOG_NAME, **base.proof(raw)))
            self.assertEqual(len(rows), 10)
            self.assertEqual(rows[-1]['step'], 243)
            self.assertEqual(worker['attempted_counts']['controls'], 9)
            self.assertEqual(worker['returned_counts']['controls'], 9)
            self.assertIs(base.compare, comparator)
            self.assertEqual(env.calls[-1], ('step', 243))
            return worker, readout, rows[-1]

    def test_one_ulp_passes_exact_comparison_and_honors_stop(self):
        worker, readout, step = self.replay()
        self.assertTrue(step['accepted'])
        self.assertTrue(step['exact_primary'])
        self.assertEqual(step['scalars']['dxy_m']['abs_error'], math.ulp(.1))
        self.assertEqual(worker['counts']['controls'], 9)
        self.assertEqual(readout['successful_comparisons'], 10)
        self.assertIsNone(worker['pending'])
        self.assertEqual(readout['status'], 'INCOMPLETE')

    def test_one_ulp_cannot_hide_observation_mismatch(self):
        worker, readout, step = self.replay(corrupt=True)
        self.assertFalse(step['accepted'])
        self.assertTrue(step['scalars']['dxy_m']['within_tolerance'])
        self.assertFalse(step['primary']['observation_sha256'])
        self.assertTrue(step['primary']['integration_sha256'])
        self.assertEqual(worker['counts']['controls'], 8)
        self.assertEqual(readout['failure']['comparison'], step)

    def test_large_scalar_mismatch_preserves_both_exact_hashes(self):
        worker, readout, step = self.replay(large=True)
        self.assertFalse(step['accepted'])
        self.assertTrue(step['exact_primary'])
        self.assertFalse(step['scalars']['dxy_m']['within_tolerance'])
        self.assertEqual(worker['counts']['controls'], 8)
        self.assertEqual(readout['failure']['comparison'], step)


if __name__ == '__main__':
    unittest.main(verbosity=2)
