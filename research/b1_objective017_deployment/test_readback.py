"""Synthetic receipt rejection tests; no model calls or scientific results."""
import copy
import json
from pathlib import Path
import unittest
from research.b1_objective017_deployment.readback import audit_documents
from research.b1_objective_pair_20261028.pair import paired_decision


class ReadbackTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads(Path('reports/project_status_20261028/b1_objective017/CONTRACT_CANDIDATE.json').read_bytes())
        self.anchors = json.loads(Path('.runtime/b1_exposure_screen_20261025/SCHEDULE.json').read_bytes())['anchors']
        self.targets = {(a['episode_id'], a['frame']): [0., 0., 0., 0.] for a in self.anchors}
        self.docs = {'CHILD_EXIT.json': {'returncode': 0, 'timed_out': False, 'forced_kill': False},
                     'SUPERVISOR_INTENT.json': {'seconds': 570, 'shutdown_grace': 30, 'automatic_replay': False},
                     'result/INTENT.json': {}}
        rows = {}
        for i, arm in enumerate(('uniform', 'dx4')):
            self.docs[f'result/{arm}_RESTORE_START.json'] = {'arm': arm, 'attempt': i + 1}
            self.docs[f'result/{arm}_INITIAL.json'] = {'restored': {'fixture': True}, 'runtime': {'fixture': True}, 'multiplier': 1 if i == 0 else 4}
            self.docs[f'result/{arm}_FINAL.pt'] = 'synthetic member presence only'
            for step in range(1, 1001):
                prefix = f'result/{arm}_update_{step:04d}'
                self.docs[prefix + '_START.json'] = {'arm': arm, 'step': step}
                self.docs[prefix + '_RETURN.json'] = {'arm': arm, 'step': step, 'loss': 0.}
            rows[arm] = []
            for n, anchor in enumerate(self.anchors):
                prefix = f'result/{arm}_anchor_{n:04d}'
                self.docs[prefix + '_START.json'] = {'arm': arm, 'index': n}
                row = {**anchor, 'prediction': [0., 0., 0., 0.], 'target': [0., 0., 0., 0.]}
                self.docs[prefix + '.json'] = row
                rows[arm].append(row)
        self.docs['result/TERMINAL.json'] = {'status': 'COMPLETE_PAIRED_TRAINING_FIT_ONLY',
            'updates': {'uniform': 1000, 'dx4': 1000}, 'update_attempts': 2000,
            'prediction_attempts': 1816, 'prediction_returns': 1816, 'restores': 2,
            'automatic_replay': False, 'active_arm': None,
            'result': paired_decision(rows, self.anchors, self.contract)}

    def check(self):
        return audit_documents(self.docs, set(self.docs), self.anchors, self.targets, self.contract)

    def test_synthetic_complete_does_not_claim_provider_acceptance(self):
        self.assertFalse(self.check()['provider_identity_verified'])

    def test_missing_update_rejected(self):
        del self.docs['result/dx4_update_1000_RETURN.json']
        with self.assertRaises((KeyError, ValueError)):
            self.check()

    def test_extra_operation_rejected(self):
        self.docs['result/dx4_update_1001_RETURN.json'] = {}
        with self.assertRaises(ValueError):
            self.check()

    def test_forged_target_rejected(self):
        self.docs['result/dx4_anchor_0000.json']['target'] = [1., 0., 0., 0.]
        with self.assertRaises(ValueError):
            self.check()

    def test_restoration_mismatch_rejected(self):
        self.docs['result/dx4_INITIAL.json']['restored'] = {'different': True}
        with self.assertRaises(ValueError):
            self.check()

    def test_forged_decision_rejected(self):
        self.docs['result/TERMINAL.json']['result']['decision'] = 'FORGED'
        with self.assertRaises(ValueError):
            self.check()


if __name__ == '__main__':
    unittest.main()
