"""CPU tests for the G05-F dispatch repairs.

Two defects surfaced on the first real G05-F dispatch and are pinned here:

1. ``TeacherRollout.episode`` built a job-shaped dict and passed it to
   ``g03_runner.build_job``, which consumes the registered quality unit and
   crashed with ``KeyError: 'serving_variant'`` on the first teacher episode.
2. The closure repair changed the protocol digest while the four training
   runs stayed frozen under the original digest, so ``candidate_checkpoints``
   needs the operational-amendment resolution with strict pin verification.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g05_eval  # noqa: E402
from research.deployment_efficiency.g03_runner import build_job  # noqa: E402
from research.deployment_efficiency.g05_rollout import conditions  # noqa: E402

PROTOCOL_PATH = ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TeacherJobContract(unittest.TestCase):
    """The teacher path must emit exactly the RC0-verified G03 job contract."""

    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(PROTOCOL_PATH.read_text(encoding='utf-8-sig'))
        cls.units = g05_eval.build_units(cls.protocol, 'testdigest0000')

    def test_every_teacher_unit_builds_a_job(self):
        rows = conditions()
        teacher = [u for u in self.units if u['role'] == 'baseline']
        self.assertEqual(len(teacher), 125)
        for unit in teacher:
            job = build_job(unit, rows, 1000)
            self.assertEqual(job['variant'], 'diffusion')
            self.assertEqual(job['serving_variant_registered'], 'diffusion')
            self.assertEqual(job['seed'], unit['reset_seed'])
            self.assertEqual(job['inference_seed'], unit['inference_seed'])
            self.assertEqual(job['condition']['id'], unit['condition'])
            self.assertEqual(job['max_steps'], 1000)

    def test_job_condition_rows_match_g05_conditions(self):
        rows = conditions()
        for name in ('home', 'joint_x_m020', 'joint_y_p020'):
            unit = next(u for u in self.units if u['condition'] == name)
            job = build_job(unit, rows, 1000)
            self.assertEqual(job['condition']['id'], name)


class AmendmentResolution(unittest.TestCase):
    """Candidate resolution via the operational amendment: pin or refuse."""

    def _write_amendment(self, root, candidates):
        doc = {'schema': 'g05-operational-amendment-v1',
               'original_digest': '65eab85e9e4a',
               'candidates': candidates}
        path = Path(root) / 'amendment.json'
        path.write_text(json.dumps(doc), encoding='utf-8')
        return path

    def _fake_run(self, root, name, identity_hash):
        run = Path(root) / name
        run.mkdir(parents=True)
        result = {'schema': 'g05-training-result-v1', 'identity_hash': identity_hash,
                  'best': {'checkpoint': str(run / 'checkpoints' / 'step_005000')}}
        (run / 'RESULT.json').write_text(json.dumps(result), encoding='utf-8')
        return run

    def test_no_amendment_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / 'absent.json'
            self.assertIsNone(g05_eval.amended_candidate_run(
                'BC_ONLY', 5101, root=tmp, amendment_path=missing))

    def test_pinned_run_resolves(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._fake_run(tmp, 'runs/g05_bc_only_seed5101_65eab85e9e4a',
                                 'idhash5101')
            path = self._write_amendment(tmp, {
                'BC_ONLY_seed5101': {
                    'run': 'runs/g05_bc_only_seed5101_65eab85e9e4a',
                    'identity_hash': 'idhash5101',
                    'result_sha256': sha256(run / 'RESULT.json'),
                    'trained_under_digest': '65eab85e9e4a'}})
            resolved = g05_eval.amended_candidate_run(
                'BC_ONLY', 5101, root=tmp, amendment_path=path)
            self.assertEqual(Path(resolved), run)

    def test_identity_mismatch_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._fake_run(tmp, 'runs/g05_bc_only_seed5101_65eab85e9e4a',
                                 'actual_hash')
            path = self._write_amendment(tmp, {
                'BC_ONLY_seed5101': {
                    'run': 'runs/g05_bc_only_seed5101_65eab85e9e4a',
                    'identity_hash': 'tampered_hash',
                    'result_sha256': sha256(run / 'RESULT.json'),
                    'trained_under_digest': '65eab85e9e4a'}})
            with self.assertRaises(SystemExit):
                g05_eval.amended_candidate_run('BC_ONLY', 5101, root=tmp,
                                               amendment_path=path)

    def test_result_drift_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._fake_run(tmp, 'runs/g05_bc_only_seed5101_65eab85e9e4a',
                                 'idhash5101')
            path = self._write_amendment(tmp, {
                'BC_ONLY_seed5101': {
                    'run': 'runs/g05_bc_only_seed5101_65eab85e9e4a',
                    'identity_hash': 'idhash5101',
                    'result_sha256': '0' * 64,
                    'trained_under_digest': '65eab85e9e4a'}})
            with self.assertRaises(SystemExit):
                g05_eval.amended_candidate_run('BC_ONLY', 5101, root=tmp,
                                               amendment_path=path)

    def test_unbound_entry_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._fake_run(tmp, 'runs/g05_bc_only_seed5101_65eab85e9e4a',
                                 'idhash5101')
            path = self._write_amendment(tmp, {
                'BC_ONLY_seed5101': {
                    'run': 'runs/g05_bc_only_seed5101_65eab85e9e4a',
                    'identity_hash': 'idhash5101',
                    'result_sha256': sha256(run / 'RESULT.json'),
                    'trained_under_digest': 'someotherdigest'}})
            with self.assertRaises(SystemExit):
                g05_eval.amended_candidate_run('BC_ONLY', 5101, root=tmp,
                                               amendment_path=path)

    def test_missing_candidate_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_amendment(tmp, {})
            with self.assertRaises(SystemExit):
                g05_eval.amended_candidate_run('BC_ONLY', 5101, root=tmp,
                                               amendment_path=path)


if __name__ == '__main__':
    unittest.main()
