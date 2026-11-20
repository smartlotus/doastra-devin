import json
import unittest
from unittest import mock

from research.kaggle_adapter_20261024 import cdp_stop_route as route


class FakeBridge:
    """Scripted bridge: readyState/auth page/session-id all configurable."""

    def __init__(self, ready='complete', authenticated=True, fetch_http=401, targets=None,
                 session_id_in_page=None, ui_result=None):
        self._ready = ready
        self._authenticated = authenticated
        self._fetch_http = fetch_http
        self._targets = targets if targets is not None else [
            {'type': 'page', 'url': 'https://www.kaggle.com/code/lotus30/some', 'targetId': 'T1'}]
        self._session_id_in_page = session_id_in_page
        self._ui_result = ui_result or {'clicked': False, 'reason': 'test'}
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def call(self, method, params=None, session_id=None, timeout=None):
        self.calls.append((method, params))
        if method == 'Target.getTargets':
            return {'targetInfos': self._targets}
        if method == 'Target.attachToTarget':
            return {'sessionId': 'S1'}
        if method == 'Target.createTarget':
            return {'targetId': 'NEW'}
        if method == 'Target.closeTarget':
            return {}
        if method == 'Page.navigate':
            return {}
        if method == 'Runtime.evaluate':
            expression = params['expression']
            if 'document.readyState' in expression:
                if self._ready == 'complete':
                    return {'result': {'value': json.dumps(
                        {'ready': 'complete', 'href': 'https://www.kaggle.com/code/lotus30/x'})}}
                return {'result': {'value': json.dumps(
                    {'ready': 'loading', 'href': 'about:blank'})}}
            if 'kernelSessionId' in expression:
                return {'result': {'value': str(self._session_id_in_page)
                        if self._session_id_in_page else None}}
            if 'active events' in expression:
                return {'result': {'value': json.dumps(self._ui_result)}}
            if '/api/v1/kernels/status' in expression:
                if self._authenticated:
                    page = {'url': 'https://www.kaggle.com/code/lotus30/act-formal36-expanded-036',
                            'title': 'ACT Formal36 Expanded 036', 'body_has_owner': True,
                            'fetch_http': self._fetch_http}
                else:
                    page = {'url': 'https://www.kaggle.com/account/login',
                            'title': 'Kaggle: Sign In', 'body_has_owner': False,
                            'fetch_http': self._fetch_http}
                return {'result': {'value': json.dumps(page)}}
            raise AssertionError('unexpected expression: ' + expression[:60])
        raise AssertionError('unexpected method: ' + method)


class StopRouteTests(unittest.TestCase):

    def test_verify_success_existing_tab(self):
        fake = FakeBridge(authenticated=True, fetch_http=401)
        with mock.patch.object(route, 'Bridge', return_value=fake):
            # context manager protocol comes from the instance methods above
            observation = route.verify_stop_route('lotus30/probe-1', 'abc123')
        self.assertEqual(observation['control'], 'chrome-cdp-remote-debugging')
        self.assertEqual(observation['bound_ref'], 'lotus30/probe-1')
        self.assertEqual(observation['bound_notebook_sha256'], 'abc123')
        self.assertTrue(observation['auth_body_has_owner'])
        self.assertEqual(observation['auth_fetch_diagnostics'], 401)
        self.assertTrue(observation['temporary_tab'])

    def test_verify_refuses_signin_redirect(self):
        fake = FakeBridge(authenticated=False)
        with mock.patch.object(route, 'Bridge', return_value=fake):
            with self.assertRaises(route.ControlUnavailable):
                route.verify_stop_route('lotus30/probe-1', 'abc123')

    def test_verify_refuses_when_no_kaggle_target_and_no_auth(self):
        fake = FakeBridge(targets=[{'type': 'page', 'url': 'https://example.com/', 'targetId': 'X'}],
                          authenticated=False)
        with mock.patch.object(route, 'Bridge', return_value=fake):
            with mock.patch.object(route, '_wait_page_ready',
                                   side_effect=route.ControlUnavailable('not ready')):
                with self.assertRaises(route.ControlUnavailable):
                    route.probe_control()

    def test_verify_refuses_page_never_ready(self):
        fake = FakeBridge(ready='loading')
        with mock.patch.object(route, 'Bridge', return_value=fake), \
                mock.patch.object(route, '_wait_page_ready',
                                  side_effect=route.ControlUnavailable('not ready')):
            with self.assertRaises(route.ControlUnavailable):
                route.probe_control()

    def test_stop_session_prefers_api_cancel_with_live_session_id(self):
        fake = FakeBridge(session_id_in_page=424242)
        cancel = mock.Mock(return_value={'operation': 'CancelKernelSession',
                                         'kernel_session_id': 424242})
        with mock.patch.object(route, 'Bridge', return_value=fake), \
                mock.patch('research.kaggle_adapter_20261024.release.'
                           'cancel_exact_session', cancel), \
                mock.patch('research.kaggle_adapter_20261024.account.'
                           'authenticated_api', mock.Mock()):
            receipt = route.stop_session('lotus30/probe-1')
        self.assertEqual(receipt['kernel_session_id'], 424242)
        self.assertFalse(receipt['ui_fallback_used'])
        cancel.assert_called_once()
        self.assertEqual(cancel.call_args[0][1], 424242)

    def test_stop_session_falls_back_to_ui_without_session_id(self):
        fake = FakeBridge(session_id_in_page=None, ui_result={'clicked': True})
        with mock.patch.object(route, 'Bridge', return_value=fake):
            receipt = route.stop_session('lotus30/probe-1')
        self.assertIsNone(receipt['kernel_session_id'])
        self.assertTrue(receipt['ui_fallback_used'])
        self.assertEqual(receipt['ui_stop_observation'], {'clicked': True})

    def test_bridge_fatal_is_control_unavailable(self):
        import io
        proc = mock.Mock()
        proc.stdin = io.StringIO()
        proc.stdout = io.StringIO('{"fatal":"DevToolsActivePort missing"}\n')
        bridge = route.Bridge.__new__(route.Bridge)
        bridge._proc = proc
        bridge._next_id = 0
        with self.assertRaises(route.ControlUnavailable):
            bridge.call('Target.getTargets')


if __name__ == '__main__':
    unittest.main()
