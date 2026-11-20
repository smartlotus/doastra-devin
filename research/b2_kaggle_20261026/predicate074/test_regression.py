"""Source-bound offline tests. No MuJoCo import, model, network or physics calls."""
import ast
from dataclasses import asdict
import difflib
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from diagnostic_overlay import diagnostic, python_value

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.b2_kaggle_20261026.predicate_core import predicates, FIELDS

SOURCE = ROOT / 'research/b2_kaggle_20261026/hold006'
ARCHIVE = ROOT / 'reports/b2_kaggle_20261026/renewal069/collect002'
REPORT = ROOT / 'reports/b2_kaggle_20261026/predicate074'
paths = {
    'worker': SOURCE / 'worker.py',
    'env': SOURCE / 'native_bundle/lab/src/manipulation_lab/env.py',
    'cloud_raw': SOURCE / 'native_bundle/lab/src/manipulation_lab/cloud_raw.py',
    'specs': SOURCE / 'native_bundle/lab/src/manipulation_lab/specs.py',
    'predicate': ROOT / 'research/b2_kaggle_20261026/predicate_core.py',
    'initial': ARCHIVE / '06_INITIAL.json',
    'proposal': ARCHIVE / '05_PROPOSALS.jsonl',
    'unknown': ARCHIVE / '03_UNKNOWN.json',
    'process': ARCHIVE / '02_SCIENCE_PROCESS.json',
}


def function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


spec_namespace = {}
exec(compile(paths['specs'].read_text(encoding='utf-8-sig'), str(paths['specs']), 'exec'), spec_namespace)
Truth, Spec = spec_namespace['Truth'], spec_namespace['TaskSpec']
spec = Spec()
old = function(paths['worker'], 'diagnostic', dict(asdict=asdict, predicates=predicates, FIELDS=FIELDS))
truth_method = function(paths['env'], 'truth', dict(Truth=Truth))
append = function(paths['cloud_raw'], 'append_state', dict(asdict=asdict))
initial = json.loads(paths['initial'].read_text())
proposal = json.loads(paths['proposal'].read_text())
before = proposal['before']


def proposed_source():
    original = paths['worker'].read_text(encoding='utf-8-sig')
    helper = Path(__file__).with_name('diagnostic_overlay.py').read_text(encoding='utf-8')
    node = next(n for n in ast.parse(helper).body if isinstance(n, ast.FunctionDef) and n.name == 'python_value')
    return original.replace('def diagnostic(history, spec):',
        ast.get_source_segment(helper, node) + '\n\n\ndef diagnostic(history, spec):').replace(
        "v.tolist() if hasattr(v, 'tolist') else v", 'python_value(v)')


def native_shaped_initial():
    # Reconstitute ONLY archived frame0 with actual source's tuple construction.
    # This mock is not a simulator or an observed post-step state.
    data = SimpleNamespace(contact=[], qvel=np.zeros(6),
        xpos=np.array([initial['object_pose'][:3]]),
        xquat=np.array([initial['object_pose'][3:], initial['ee_pose'][3:]]),
        site_xpos=np.array([initial['ee_pose'][:3]]), qpos=np.array([0., 0., 0., 0., 0., 0.8]))
    env = SimpleNamespace(np=np, data=data, object_dadr=0, cube_body=0, body=1,
        site=0, goal_body=0, model=SimpleNamespace(body_pos=np.array([initial['goal_pose'][:3]])),
        spec=spec, fixed_geoms=set(), moving_geoms=set(), table_geom=10, qadr=list(range(6)), step_count=0)
    shaped = asdict(truth_method(env))
    # Use every archived non-pose value verbatim; mock velocity/contact is not evidence.
    shaped.update({key: before[key] for key in FIELDS[3:]})
    env.truth = lambda: Truth(**shaped)
    history = {}
    append(history, env, {})
    return history


class Regression(unittest.TestCase):
    def test_exact_patch_proposal_functions(self):
        nodes = [node for node in ast.parse(proposed_source()).body
                 if isinstance(node, ast.FunctionDef) and node.name in ('python_value', 'diagnostic')]
        namespace = dict(asdict=asdict, predicates=predicates, FIELDS=FIELDS)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<proposed worker>', 'exec'), namespace)
        self.assertEqual(namespace['diagnostic'](native_shaped_initial(), spec)['status'], 'VALID')
        bad = native_shaped_initial()
        bad['object_pose'][0] = [np.float64('nan'), 0., 0.]
        with self.assertRaisesRegex(ValueError, 'MISSING_NONFINITE_TRUTH'):
            namespace['diagnostic'](bad, spec)

    def test_archived_values_match_source_shaped_frame0(self):
        history = native_shaped_initial()
        for key in FIELDS:
            self.assertEqual(python_value(history[key][0]), before[key])
        self.assertIs(type(history['object_pose'][0][0]), np.float64)

    def test_original_rejects_finite_archived_frame0(self):
        with self.assertRaisesRegex(ValueError, 'MISSING_NONFINITE_TRUTH'):
            old(native_shaped_initial(), spec)

    def test_overlay_accepts_same_finite_frame0(self):
        value = diagnostic(native_shaped_initial(), spec, predicates, FIELDS)
        self.assertEqual(value['status'], 'VALID')
        self.assertFalse(value['full_success'])
        self.assertEqual(value['steps'], 0)

    def test_json_roundtrip_masks_original_failure(self):
        history = native_shaped_initial()
        self.assertEqual(old(json.loads(json.dumps(history)), spec)['status'], 'VALID')

    def test_fake_array_container_masks_original_failure(self):
        history = native_shaped_initial()
        for key in FIELDS[:3]:
            history[key][0] = np.asarray(history[key][0])
        self.assertEqual(old(history, spec)['status'], 'VALID')

    def test_nonfinite_injection_remains_unknown(self):
        for bad in [float('nan'), float('inf'), -float('inf'), np.float64('nan')]:
            history = native_shaped_initial()
            history['object_pose'][0] = [bad, 0., 0.]
            with self.assertRaisesRegex(ValueError, 'MISSING_NONFINITE_TRUTH'):
                diagnostic(history, spec, predicates, FIELDS)

    def test_invalid_types_are_not_coerced(self):
        for bad in ['0.2', True, None]:
            history = native_shaped_initial()
            history['object_pose'][0] = [bad, 0., 0.]
            with self.assertRaisesRegex(ValueError, 'MISSING_NONFINITE_TRUTH'):
                diagnostic(history, spec, predicates, FIELDS)

    def test_missing_field_still_fails(self):
        history = native_shaped_initial()
        del history['goal_pose']
        with self.assertRaises(KeyError):
            diagnostic(history, spec, predicates, FIELDS)

    def test_original_run_remains_closed(self):
        unknown = json.loads(paths['unknown'].read_text())
        self.assertEqual(unknown['committed'], 0)
        self.assertEqual(len(unknown['not_run']), 7)
        self.assertEqual(unknown['calls']['confirmed']['accepted_controls'], 1)
        self.assertIn('UNKNOWN_NO_REPLAY_BATCH_CLOSED', paths['worker'].read_text())


if __name__ == '__main__':
    hashes_before = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Regression))
    hashes_after = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    assert hashes_before == hashes_after
    # Reviewable patch only. Never apply to the frozen source/run.
    original = paths['worker'].read_text(encoding='utf-8-sig')
    revised = proposed_source()
    assert original != revised
    (REPORT / 'worker_proposal.patch').write_text(''.join(difflib.unified_diff(
        original.splitlines(keepends=True), revised.splitlines(keepends=True),
        fromfile='hold006/worker.py (frozen reference; DO NOT APPLY IN PLACE)',
        tofile='NEW_REVISION/worker.py (proposal only)')), encoding='utf-8')
    report = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
        errors=len(result.errors), failures=len(result.failures), numpy_version=np.__version__,
        source_hashes=hashes_before, source_unchanged=hashes_before == hashes_after,
        sources={key: str(path.relative_to(ROOT)) for key, path in paths.items()},
        native_calls=0, model_calls=0, network_calls=0,
        conclusion='Finite archived frame0 with source-native tuple types deterministically fails old adapter; recursive conversion fixes it.',
        limitation='No archived post-step truth. Actual post-step finiteness is unresolved; injected NaN/Inf tests are synthetic, not observations.',
        original_run='UNKNOWN_NO_REPLAY; 0 committed, 1 accepted control, 7 not run')
    (REPORT / 'REGRESSION.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    sys.exit(0 if result.wasSuccessful() else 1)
