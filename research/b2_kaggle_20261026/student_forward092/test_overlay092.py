"""Gates for scope 006 and the 092 overlay: the plan-hash convention must be consistent.

v3 materialized and restored cleanly, then died on worker090's first assertion because the scope
carried the plan's raw-bytes hash in plan_sha256 while the worker compares the canonical document
hash. Scope 006 keeps both: plan_sha256 is canonical (what every consumer compares) and
plan_raw_sha256 pins the file bytes. These tests fail if either binding is lost or swapped.
"""
import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUNDLE = ROOT / 'reports/b2_kaggle_20261026/student_forward073/revision005/final001'
SCOPE6 = ROOT / 'reports/b2_kaggle_20261026/student_forward090/SCOPE_PREPARED_006.json'
SCOPE5 = ROOT / 'reports/b2_kaggle_20261026/student_forward090/SCOPE_PREPARED_005.json'
PLAN = ROOT / 'reports/b2_kaggle_20261026/student_fit063/analysis003/REQUESTS.json'
WORKER = ROOT / 'research/b2_kaggle_20261026/student_forward090/worker.py'
RECEIVE = ROOT / 'research/b2_kaggle_20261026/student_forward090/receive.py'

sys.path.insert(0, str(HERE))
import overlay as o  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Scope006Tests(unittest.TestCase):
    def setUp(self):
        self.scope = json.loads(SCOPE6.read_bytes())
        self.old = json.loads(SCOPE5.read_bytes())
        self.plan = json.loads(PLAN.read_bytes())

    def test_plan_sha256_is_the_canonical_document_hash(self):
        canonical = hashlib.sha256(json.dumps(self.plan, sort_keys=True, separators=(',', ':'),
                                              allow_nan=False).encode()).hexdigest()
        self.assertEqual(self.scope['plan_sha256'], canonical)
        self.assertEqual(self.scope['plan_document_sha256'], canonical)

    def test_plan_raw_sha256_pins_the_file_bytes(self):
        self.assertEqual(self.scope['plan_raw_sha256'],
                         hashlib.sha256(PLAN.read_bytes()).hexdigest())
        self.assertNotEqual(self.scope['plan_raw_sha256'], self.scope['plan_sha256'])

    def test_nothing_else_moved_relative_to_scope_005(self):
        for key in ('sources', 'identity', 'input_member_sha256', 'budget', 'environment'):
            self.assertEqual(self.scope[key], self.old[key], key)
        self.assertEqual(self.scope['plan_raw_sha256'], self.old['plan_sha256'])

    def test_the_workers_own_constants_agree_with_the_scope(self):
        worker = WORKER.read_text(encoding='utf-8')
        receive = RECEIVE.read_text(encoding='utf-8')
        self.assertIn("scope['plan_sha256'] == PLAN_HASH", worker)
        self.assertIn("s['plan_sha256']==w.PLAN_HASH", receive)
        canonical = self.scope['plan_sha256']
        self.assertIn(canonical, worker)

    def test_the_092_overlay_verifies_the_bundle_and_the_new_scope(self):
        manifest = o.verify_bundle(BUNDLE)
        self.assertEqual(manifest['scope_sha256'], o.SCOPE_SHA)
        self.assertEqual(o.SCOPE_SHA, hashlib.sha256(SCOPE6.read_bytes()).hexdigest())
        self.assertEqual(o.validate_scope(SCOPE6)['plan_sha256'], o.PLAN_SHA)
        self.assertEqual(o.PLAN_RAW_SHA, self.scope['plan_raw_sha256'])

    def test_a_scope_carrying_only_the_raw_hash_is_refused(self):
        scope = dict(self.scope)
        scope['plan_sha256'] = scope['plan_raw_sha256']
        path = Path(self.tmp_path())
        path.write_text(json.dumps(scope), encoding='utf-8')
        original = o.SCOPE_SHA
        try:
            o.SCOPE_SHA = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError) as caught:
                o.validate_scope(path)
        finally:
            o.SCOPE_SHA = original
        self.assertIn('Wrong scientific identity', str(caught.exception))

    def tmp_path(self):
        import tempfile
        if not hasattr(self, '_temp'):
            self._temp = tempfile.TemporaryDirectory()
            self.addCleanup(self._temp.cleanup)
        return Path(self._temp.name) / 'SCOPE006.json'


class WrapperCouplingTests(unittest.TestCase):
    def setUp(self):
        self.wrapper = load('execute091', ROOT / 'research/b2_kaggle_20261029/execution091/execute.py')
        self.plan = json.loads((BUNDLE / 'MATERIALIZATION.json').read_bytes())

    def test_copy_cost_matches_the_plan_it_is_admitted_against(self):
        self.assertEqual(self.wrapper.SOURCE_COPY_BYTES, self.plan['copy_bytes']['symlink'])

    def test_the_wrapper_binds_the_new_scope_and_helpers(self):
        self.assertEqual(self.wrapper.SCOPE_SHA, o.SCOPE_SHA)
        source = (ROOT / 'research/b2_kaggle_20261029/execution091/execute.py').read_text(
            encoding='utf-8')
        self.assertIn('student_forward092', source)
        self.assertIn('SCOPE_PREPARED_006.json', source)

    def test_the_forward_window_outlives_the_workers_lifetime(self):
        self.assertGreaterEqual(self.wrapper.FORWARD_WINDOW_SECONDS, 900)


if __name__ == '__main__':
    unittest.main()
