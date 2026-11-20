import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from research.act_time_formal_archive_20261024 import test_closeout_reconnect as original_tests
from . import host, test_group_probe


class SuffixReconnectTests(original_tests.ReconnectTests):
    def setUp(self):
        super().setUp()
        binding = self.live.binding
        self.live = object.__new__(host.Live)
        self.live.binding = binding


class FailureIntegrationTests(test_group_probe.GroupProbeTests):
    def test_fresh_uuid_reconnect_and_group_proof_without_kernel_creation(self):
        calls = []
        runtime = SimpleNamespace(
            execute_code=lambda *a, **k: calls.append('probe') or
                [dict(output_type='stream', text=test_group_probe.MARKER)],
            stop=lambda: calls.append('stop'))
        adapters = SimpleNamespace(client=object(),
            runtime=Mock(side_effect=AssertionError('Kernel creation is forbidden')),
            closeout_runtime=lambda session: calls.append(('reconnect', session)) or runtime)
        def lookup(client, owned, binding, consume):
            calls.append('same_uuid_get')
            consume('original_kernel_session')
        with patch.object(host, 'original_proxy', side_effect=lookup):
            host.probe_failed_bootstrap(adapters, {}, self.binding, self.context, self.run, self.private)
        self.assertEqual(calls, ['same_uuid_get', ('reconnect', 'original_kernel_session'), 'probe', 'stop'])
        adapters.runtime.assert_not_called()
        self.assertTrue(host.safe_release(self.run, self.binding))

    def test_probe_failure_closes_connection_and_does_not_authorize_release(self):
        runtime = SimpleNamespace(execute_code=lambda *a, **k: [], stop=Mock())
        adapters = SimpleNamespace(client=object(), closeout_runtime=lambda s: runtime)
        with patch.object(host, 'original_proxy', side_effect=lambda a, o, b, f: f('session')):
            with self.assertRaisesRegex(ValueError, 'closure'):
                host.probe_failed_bootstrap(adapters, {}, self.binding, self.context, self.run, self.private)
        runtime.stop.assert_called_once()
        self.assertFalse(host.safe_release(self.run, self.binding))

    def test_unknown_uuid_never_reconnects(self):
        adapters = SimpleNamespace(client=object(), closeout_runtime=Mock())
        with patch.object(host, 'original_proxy', side_effect=ValueError('Original UUID absent')):
            with self.assertRaises(ValueError):
                host.probe_failed_bootstrap(adapters, {}, self.binding, self.context, self.run, self.private)
        adapters.closeout_runtime.assert_not_called()
