"""Gates for the 091 overlay revision and its coupling to the execution wrapper.

The 2026-10-30 kernel refused at `materialize` because the wrapper imported an overlay
whose constants still belonged to scope 004. Nothing compared the bundle against the
module that would verify it, so the mismatch only appeared inside a paid VM. These tests
make that comparison load-bearing: the positive control must pass, and each frozen
identity must still be able to fail.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUNDLE = ROOT / 'reports/b2_kaggle_20261026/student_forward073/revision003/final001'
SCOPE = ROOT / 'reports/b2_kaggle_20261026/student_forward090/SCOPE_PREPARED_005.json'
EXECUTE = ROOT / 'research/b2_kaggle_20261029/execution091/execute.py'

sys.path.insert(0, str(HERE))
import overlay as o  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Overlay091Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.bundle = Path(self.temp.name)
        manifest = json.loads((BUNDLE / 'OVERLAY.json').read_bytes())
        (self.bundle / 'OVERLAY.json').write_bytes(
            json.dumps(manifest, indent=2).encode('utf-8'))
        self.manifest = manifest

    def tearDown(self):
        self.temp.cleanup()

    def test_revision003_verifies_under_the_091_constants(self):
        # Positive control: without this, every refusal test below could pass vacuously.
        manifest = o.verify_bundle(BUNDLE)
        self.assertEqual(manifest['scope_sha256'], o.SCOPE_SHA)
        self.assertEqual(manifest['plan_sha256'], o.PLAN_SHA)
        self.assertEqual(len(manifest['small_sources']), 23)

    def test_a_bundle_bound_to_scope_004_is_refused(self):
        self.manifest['scope_sha256'] = '83f04b558421b9e75f9ae27abb7206b307836df68a324569246b562e6bfc4e00'
        (self.bundle / 'OVERLAY.json').write_text(json.dumps(self.manifest), encoding='utf-8')
        with self.assertRaises(ValueError) as caught:
            o.verify_bundle(self.bundle)
        self.assertIn('Wrong overlay scope', str(caught.exception))

    def test_a_bundle_bound_to_the_063_plan_is_refused(self):
        self.manifest['plan_sha256'] = 'fbb1b7020d52fda24729f29d492ae5d8a45be036a1de877548c1b051fc5433f0'
        (self.bundle / 'OVERLAY.json').write_text(json.dumps(self.manifest), encoding='utf-8')
        with self.assertRaises(ValueError) as caught:
            o.verify_bundle(self.bundle)
        self.assertIn('Wrong overlay scope', str(caught.exception))

    def test_scope_005_passes_and_a_different_budget_does_not(self):
        self.assertEqual(o.validate_scope(SCOPE)['budget'], o.EXPECTED_BUDGET)
        scope = json.loads(SCOPE.read_bytes())
        scope['budget'] = dict(scope['budget'], max_chunks=114, max_queries=114, wall_seconds=300)
        mutated = Path(self.temp.name) / 'SCOPE_PREPARED_005.json'
        mutated.write_text(json.dumps(scope), encoding='utf-8')
        original = o.SCOPE_SHA
        try:
            o.SCOPE_SHA = o.sha(mutated)  # the hash is the only thing that changed
            with self.assertRaises(ValueError) as caught:
                o.validate_scope(mutated)
        finally:
            o.SCOPE_SHA = original
        self.assertIn('Budget changed', str(caught.exception))

    def test_scope_binds_the_plan_by_raw_bytes_and_the_manifest_by_canonical(self):
        self.assertNotEqual(o.PLAN_RAW_SHA, o.PLAN_SHA)
        self.assertEqual(json.loads(SCOPE.read_bytes())['plan_sha256'], o.PLAN_RAW_SHA)
        self.assertEqual(self.manifest['plan_sha256'], o.PLAN_SHA)


class WrapperCouplingTests(unittest.TestCase):
    def setUp(self):
        self.wrapper = load('execute091', EXECUTE)
        self.plan = json.loads((BUNDLE / 'MATERIALIZATION.json').read_bytes())
        self.overlay_manifest = json.loads((BUNDLE / 'OVERLAY.json').read_bytes())

    def test_copy_cost_matches_the_plan_it_is_admitted_against(self):
        self.assertEqual(self.wrapper.SOURCE_COPY_BYTES, self.plan['copy_bytes']['symlink'])
        small = sum(r['bytes'] for r in self.overlay_manifest['small_sources'].values())
        model = next(r for r in self.overlay_manifest['reuse_dependencies'].values()
                     if r['kind'] == 'file')
        self.assertEqual(self.wrapper.SOURCE_COPY_BYTES, small + model['bytes'])

    def test_the_forward_window_outlives_the_workers_own_lifetime(self):
        self.assertEqual(self.wrapper.SOURCE_COPY_BYTES > 0, True)
        self.assertGreaterEqual(self.wrapper.FORWARD_WINDOW_SECONDS, 900)
        self.assertLess(self.wrapper.FORWARD_WINDOW_SECONDS, 3000)

    def test_the_wrapper_expects_the_300_row_receipt(self):
        source = EXECUTE.read_text(encoding='utf-8')
        self.assertIn("confirmed_queries'] == receipt['confirmed_chunks'] == 300", source)
        self.assertNotIn("== 114", source)
        self.assertEqual(self.wrapper.SCOPE_SHA, o.SCOPE_SHA)

    def test_the_wrapper_verifies_the_091_helpers(self):
        source = EXECUTE.read_text(encoding='utf-8')
        self.assertIn("student_forward091'", source)
        self.assertNotIn("HELPERS = ROOT / 'research/b2_kaggle_20261026/student_forward073'",
                         source)


if __name__ == '__main__':
    unittest.main()
