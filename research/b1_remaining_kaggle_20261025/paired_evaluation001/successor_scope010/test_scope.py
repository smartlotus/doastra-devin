"""Real matrix verifier, fixture model identities; no provider or model calls."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from ..job_prepare004.test_block_job import build, registration, reseal
from ..job_prepare004 import block_job
from .scope import build_successor, verify_successor, UNKNOWN_KEY, REMAINING_KEYS


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.parent = build(registration_=registration())
        self.path = Path(self.tmp.name) / 'terminal.json'
        self.terminal = dict(job_id=self.parent['job_id'], case_keys=list(block_job.block_case_keys()),
            native_outcomes=[dict(case_id=UNKNOWN_KEY, state='ATTEMPT_RESERVED_NO_REPLAY',
                status='TECHNICAL_UNKNOWN', reason='MISSING_WORKER_TERMINAL', reserved_native_seconds=250)],
            receipts=dict(cases={k: dict(started=k == UNKNOWN_KEY, finished=k == UNKNOWN_KEY,
                                         durable=k == UNKNOWN_KEY) for k in block_job.block_case_keys()}))

    def child(self):
        self.path.write_text(json.dumps(self.terminal), encoding='utf8')
        return build_successor(self.parent, registration(), self.path,
            production_sources={'fixture.fixed_provider': 'fixture-new-source'},
            staging_sha256='fixture-new-staging', cost_evidence_sha256='fixture-cost-ledger')

    def test_retains_unknown_full_matrix_and_cost(self):
        before = deepcopy(self.parent)
        child = self.child()
        self.assertEqual(self.parent, before)
        self.assertNotEqual(child['job_id'], self.parent['job_id'])
        self.assertEqual(len(child['matrix_blueprint']['cases']), 360)
        self.assertEqual(verify_successor(child, registration()), list(REMAINING_KEYS))
        self.assertIsNone(child['successor_scope']['cumulative_diagnostic_queries_exact'])

    def test_wrong_parent_rejected(self):
        self.terminal['job_id'] = 'different'
        with self.assertRaisesRegex(ValueError, 'another parent'):
            self.child()

    def test_unresolved_remaining_rejected(self):
        self.terminal['receipts']['cases'][REMAINING_KEYS[0]]['started'] = True
        with self.assertRaisesRegex(ValueError, 'already attempted'):
            self.child()

    def test_missing_exposure_rejected(self):
        del self.terminal['receipts']['cases'][REMAINING_KEYS[0]]
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.child()

    def test_refund_rejected_even_after_reseal(self):
        child = self.child()
        child['matrix_blueprint']['budget']['historical_native_seconds'] -= 250
        self.reseal(child)
        with self.assertRaisesRegex(ValueError, 'refunded'):
            verify_successor(child, registration())

    def test_replacement_root_rejected(self):
        child = self.child()
        child['successor_scope']['execution_case_keys'][0] = 'dose120_seed886101_root941002'
        self.reseal(child)
        with self.assertRaisesRegex(ValueError, 'replacement'):
            verify_successor(child, registration())

    @staticmethod
    def reseal(child):
        matrix = child['matrix_blueprint']
        matrix['contract_id'] = block_job.digest({k: v for k, v in matrix.items() if k != 'contract_id'})
        reseal(child)


if __name__ == '__main__':
    unittest.main()
