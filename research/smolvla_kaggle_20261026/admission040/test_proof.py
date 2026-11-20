from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock
from . import proof


class ProofTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=proof.ROOT/'reports/smolvla_kaggle_20261026/admission040')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.snapshot = self.root/'dummy.json'
        self.snapshot.write_text('{"fixture":"not-a-credential"}')
        self.credentials = NS(valid=True, expiry=datetime.fromtimestamp(9000, timezone.utc), refresh=Mock())
        self.client = NS(session=NS(session=NS(credentials=self.credentials), close=Mock()),
            list_assignments=Mock(return_value=[NS(endpoint='fixture')]),
            get_consumption_user_info=Mock(return_value=NS(paid_compute_units_balance=0.05, consumption_rate_hourly=0)))
        self.factory = NS(account=Mock(return_value=self.client), route_label=lambda:'DIRECT')

    def test_proof_actual_factory_shape_and_one_get(self):
        value = proof.prove(self.snapshot, self.root/'proof.json', factory=self.factory, clock=lambda:1000)
        self.assertEqual(value['status'], 'EXACT_SNAPSHOT_FACTORY_GET_PASS')
        self.assertEqual(value['account_GETs'], 1)
        self.assertEqual(value['cold_refresh_attempts'], 0)
        self.client.get_consumption_user_info.assert_not_called()
        self.factory.account.assert_called_once_with(self.snapshot.resolve(), allow_post=False)
        self.assertEqual(json.loads((self.root/'proof.json').read_bytes()), value)
        with self.assertRaises(FileExistsError):
            proof.prove(self.snapshot, self.root/'proof.json', factory=self.factory)
        self.assertEqual(self.factory.account.call_count, 1)

    def test_account_balance_does_not_certify_l4(self):
        value = proof.observe(self.snapshot, factory=self.factory, clock=lambda:1000)
        self.assertEqual(value['status'], 'READONLY_ACCOUNT_OBSERVED')
        self.assertEqual(value['paid_compute_units_balance'], 0.05)
        self.assertEqual(value['L4_available'], 'NOT_PROVEN_BY_ACCOUNT_INVENTORY')
        self.assertEqual(value['account_GETs'], 2)

    def test_expired_proof_refuses_get_and_refresh(self):
        self.credentials.expiry = datetime.fromtimestamp(2000, timezone.utc)
        original = self.credentials.refresh
        value = proof.observe(self.snapshot, proof=True, factory=self.factory, clock=lambda:1000)
        self.assertEqual(value['status'], 'FAILED_NO_AUTOMATIC_RETRY')
        self.client.list_assignments.assert_not_called()
        original.assert_not_called()

    def test_cold_refresh_blocked_and_error_secret_omitted(self):
        original = self.credentials.refresh
        self.client.list_assignments.side_effect = lambda:self.credentials.refresh('secret')
        value = proof.observe(self.snapshot, proof=True, factory=self.factory, clock=lambda:1000)
        self.assertEqual(value['cold_refresh_attempts'], 1)
        self.assertEqual(value['status'], 'FAILED_NO_AUTOMATIC_RETRY')
        self.assertNotIn('secret', json.dumps(value))
        self.assertIs(self.credentials.refresh, original)
        original.assert_not_called()

    def test_source_drift_rejects_success(self):
        def change():
            self.snapshot.write_text('changed fixture')
            return []
        self.client.list_assignments.side_effect = change
        value = proof.observe(self.snapshot, proof=True, factory=self.factory, clock=lambda:1000)
        self.assertEqual(value['error_type'], 'SnapshotChanged')
        self.assertEqual(value['status'], 'FAILED_NO_AUTOMATIC_RETRY')

    def test_real_script_cli_expired_dummy_reaches_validity_without_network(self):
        # Real installed Google credentials + original SDK factory, fake grant.
        # sitecustomize forbids socket connection so regressions cannot send it.
        import os
        guard = self.root/'sitecustomize.py'
        guard.write_text('import socket\ndef denied(*a, **k):\n raise AssertionError("NETWORK_FORBIDDEN_FIXTURE")\nsocket.socket.connect=denied\nsocket.socket.connect_ex=denied\nsocket.create_connection=denied\n')
        self.snapshot.write_text(json.dumps(dict(type='authorized_user', client_id='fixture-client',
            client_secret='fixture-secret', refresh_token='fixture-refresh', token='fixture-token',
            token_uri='https://oauth2.googleapis.com/token', expiry='2000-01-01T00:00:00Z',
            scopes=['https://www.googleapis.com/auth/colaboratory'])))
        env = dict(os.environ, PYTHONPATH=str(self.root), PYTHONDONTWRITEBYTECODE='1')
        result = subprocess.run(['C:/Users/28389/anaconda3/python.exe', '-B', str(Path(proof.__file__)),
            'account', '--snapshot', str(self.snapshot)], cwd=self.root, env=env,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 1, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value['error_type'], 'RuntimeError', value)
        self.assertEqual(value['stage'], 'SNAPSHOT_VALIDITY_CHECK')
        self.assertEqual(value['account_GETs'], 0)
        self.assertEqual(value['cold_refresh_attempts'], 0)
        self.assertNotIn('ModuleNotFoundError', result.stdout+result.stderr)


if __name__ == '__main__':
    unittest.main()
