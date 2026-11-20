import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from . import host
from research.act_time_20261021.formal_ledger import durable_new


class ReconnectTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name);self.run=root/'run';self.private=root/'private'
        durable_new(self.run/'BINDING.json',dict(endpoint='owned',notebook_uuid='uuid'))
        self.journal=self.private/'kernel_entry_v5'
        for name,value in [('KERNEL_SELECTED.json',dict(kernel_id='original')),
                ('ENTRY_GATE_PASS.json',dict(kernel_id='original',print_returned=True)),
                ('KERNEL_CREATE_INTENT.json',dict(maximum_POST_calls=1))]:
            durable_new(self.journal/name,value)
        self.before={p.name:p.read_bytes() for p in self.journal.iterdir()}
        self.live=object.__new__(host.Live)
        self.live.binding=dict(run_dir=str(self.run),private_dir=str(self.private))
        self.session=SimpleNamespace(endpoint='owned',url='https://fixture.invalid',token='fixture')
        self.channel=SimpleNamespace(connection_ready=Mock(),kernel_socket=SimpleNamespace(sock=SimpleNamespace(connected=True)))
        self.channel.connection_ready.wait.return_value=True
        self.runtime=SimpleNamespace(kernel_client=SimpleNamespace(_manager=SimpleNamespace(client=self.channel)),stop=Mock())
        self.api=Mock();response=Mock();response.json.return_value=[dict(id='original')]
        self.api.request.return_value=response;self.response=response
        self.factory=Mock(return_value=self.runtime)
        for target,value in [('plain_session',lambda:self.api),('runtime',self.factory)]:
            p=patch.object(host.existing.base.transport,target,value);p.start();self.addCleanup(p.stop)
        p=patch('sdk_websocket.load_websocket',return_value=SimpleNamespace(WebSocketApp=Mock()))
        p.start();self.addCleanup(p.stop)

    def test_original_journal_reused_without_create_or_payload(self):
        self.assertIs(self.live.closeout_runtime(self.session),self.runtime)
        self.assertEqual([c.args[0] for c in self.api.request.call_args_list],['GET'])
        self.assertEqual(self.factory.call_args.kwargs['kernel_id'],'original')
        self.assertEqual({p.name:p.read_bytes() for p in self.journal.iterdir()},self.before)
        guarded=self.factory.call_args.kwargs['http_session']
        with self.assertRaisesRegex(ValueError,'mutation'):guarded.request('POST','https://fixture.invalid/api/kernels')
        self.assertEqual(self.api.request.call_count,1)

    def test_missing_original_kernel_never_creates_replacement(self):
        self.response.json.return_value=[dict(id='other')]
        with self.assertRaisesRegex(ValueError,'no replacement'):self.live.closeout_runtime(self.session)
        self.factory.assert_not_called()

    def test_foreign_endpoint_rejected_before_http(self):
        self.session.endpoint='foreign'
        with self.assertRaisesRegex(ValueError,'endpoint'):self.live.closeout_runtime(self.session)
        self.api.request.assert_not_called()

    def test_failed_readiness_closes_connection(self):
        self.channel.connection_ready.wait.return_value=False
        with self.assertRaisesRegex(RuntimeError,'not confirmed'):self.live.closeout_runtime(self.session)
        self.runtime.stop.assert_called_once()

    def test_mismatched_entry_proof_rejected_before_http(self):
        (self.journal/'ENTRY_GATE_PASS.json').write_text('{"kernel_id":"other","print_returned":true}')
        with self.assertRaisesRegex(ValueError,'entry'):self.live.closeout_runtime(self.session)
        self.api.request.assert_not_called()
