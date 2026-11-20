"""Offline capsule regression; actual Store writes only disposable 075 fixtures."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from build_overlay import ROOT, OUT, OLD, source, build

sys.path.insert(0, str(ROOT/'research/b2_kaggle_20261026/predicate074'))
import test_regression as prior

REPORT = ROOT/'reports/b2_kaggle_20261026/predicate075'
SUPPORT = ROOT/'research/b2_kaggle_20261026/hold006/native_bundle/native_support.py'
namespace = dict(math=math, asdict=prior.asdict, predicates=prior.predicates, FIELDS=prior.FIELDS)
nodes = [n for n in ast.parse(source()).body if isinstance(n, ast.FunctionDef)
         and n.name in ('python_value', 'evidence_value', 'diagnostic', 'observed_diagnostic', 'execute')]
exec(compile(ast.Module(body=nodes, type_ignores=[]), '<capsule functions>', 'exec'), namespace)
store_namespace = dict(json=json, Path=Path, os=os, shutil=shutil)
store_nodes = [n for n in ast.parse(SUPPORT.read_text()).body
               if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ('encoded', 'Store')]
exec(compile(ast.Module(body=store_nodes, type_ignores=[]), str(SUPPORT), 'exec'), store_namespace)


class Overlay(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=REPORT, prefix='fixture_')
        self.addCleanup(self.temp.cleanup)
        self.store = store_namespace['Store'](self.temp.name, cap=65536, floor=0)

    def observe(self, history, step=0):
        return namespace['observed_diagnostic'](history, prior.spec, self.store, 'unit/', step)

    def rows(self):
        return [json.loads(line) for line in (Path(self.temp.name)/'unit/POST_STEP_TRUTH.jsonl').read_text().splitlines()]

    def test_finite_archived_frame0_and_byte_values(self):
        self.assertEqual(self.observe(prior.native_shaped_initial())['status'], 'VALID')
        self.assertEqual(self.rows()[0]['truth'], prior.before)

    def test_synthetic_poststep_invalid_values_saved_before_failure(self):
        for number, token in [(float('nan'), 'nan'), (float('inf'), '+inf'), (-float('inf'), '-inf')]:
            history = prior.native_shaped_initial()
            # Explicit injected step1 fixture; NOT archived or simulated post-step truth.
            for key in history:
                history[key].append(history[key][0])
            history['time'][1] = .1
            history['object_pose'][1] = [prior.np.float64(number), 0., 0.]
            with self.assertRaisesRegex(ValueError, 'MISSING_NONFINITE_TRUTH'):
                self.observe(history, 1)
            self.assertEqual(self.rows()[-1]['truth']['object_pose'][0], {'__nonfinite_float__': token})
            self.assertFalse(math.isfinite(history['object_pose'][1][0]))

    def test_missing_field_is_recorded_without_acceptance(self):
        history = prior.native_shaped_initial()
        del history['goal_pose']
        with self.assertRaises(KeyError):
            self.observe(history)
        self.assertEqual(self.rows()[0]['truth']['goal_pose'], {'__missing__': True})

    def test_invalid_string_retained_and_rejected(self):
        history = prior.native_shaped_initial()
        history['object_pose'][0] = ['nan', 0., 0.]
        with self.assertRaisesRegex(ValueError, 'MISSING_NONFINITE_TRUTH'):
            self.observe(history)
        self.assertEqual(self.rows()[0]['truth']['object_pose'][0], 'nan')

    def test_store_cap_is_not_bypassed(self):
        self.store.cap = 1
        with self.assertRaisesRegex(RuntimeError, 'STORAGE_CAP'):
            self.observe(prior.native_shaped_initial())

    def test_capsule_execute_refuses_before_any_run_write(self):
        for mode in ('native', 'synthetic'):
            with self.assertRaisesRegex(RuntimeError, 'OFFLINE_CAPSULE_NOT_LAUNCH_READY'):
                namespace['execute'](ROOT/'reports/b2_kaggle_20261026/hold006/native_run', mode=mode)

    def test_builder_refuses_existing_capsule(self):
        with self.assertRaises(FileExistsError):
            build()

    def test_capsule_equals_builder_and_commit_includes_evidence(self):
        self.assertEqual((OUT/'worker.py').read_text(), source())
        self.assertIn("'ACCEPTED_STEPS.jsonl', 'POST_STEP_TRUTH.jsonl']", source())


if __name__ == '__main__':
    before = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [*prior.paths.values(), SUPPORT]}
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Overlay))
    after = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in before}
    assert before == after
    report = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), old_source_and_evidence_unchanged=before == after,
        inputs_sha256=before, native_calls=0, model_calls=0, network_calls=0,
        poststep_cases='SYNTHETIC_INJECTED_ONLY_NOT_NATIVE_OBSERVATIONS',
        execution_ready=False, original_run='UNKNOWN_NO_REPLAY')
    (REPORT/'REGRESSION.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    sys.exit(not result.wasSuccessful())
