import ssl
import unittest
from unittest.mock import patch
from urllib.request import Request
from urllib.error import URLError

from research.pi0_modelscope_env_20261028 import https_transport as h


class _Opener:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def open(self, request, timeout):
        self.calls.append((request, timeout))
        if self.error:
            raise self.error
        return 'response'


class HttpsTransportTests(unittest.TestCase):
    def test_tls12_fallback_keeps_direct_proxy_handler_and_timeout(self):
        first = _Opener(ssl.SSLError('WRONG_VERSION_NUMBER'))
        second = _Opener()
        request = Request('https://example.test/file')
        with patch.object(h, 'time') as clock, patch.object(h, 'build_opener', side_effect=[first, second]) as build:
            clock.monotonic.side_effect = [100, 102]
            self.assertEqual(h.open_direct(request, 7), 'response')
        self.assertEqual(first.calls, [(request, 7)])
        self.assertEqual(second.calls, [(request, 5)])
        self.assertEqual(build.call_count, 2)
        self.assertEqual(len(build.call_args_list[0].args), 1)
        self.assertEqual(len(build.call_args_list[1].args), 2)
        context = build.call_args_list[1].args[1]._context
        self.assertEqual(context.minimum_version, ssl.TLSVersion.TLSv1_2)
        self.assertEqual(context.maximum_version, ssl.TLSVersion.TLSv1_2)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    def test_urllib_wrapped_negotiation_error_retries_once(self):
        first = _Opener(URLError(ssl.SSLError('WRONG_VERSION_NUMBER')))
        with patch.object(h, 'build_opener', side_effect=[first, _Opener()]) as build:
            self.assertEqual(h.open_direct(Request('https://example.test/file'), 3), 'response')
        self.assertEqual(build.call_count, 2)

    def test_certificate_and_other_ssl_errors_never_retry(self):
        for reason in [ssl.SSLCertVerificationError('certificate verify failed'),
                       ssl.SSLError('unexpected EOF'), OSError('DNS failed')]:
            with self.subTest(reason=reason), patch.object(h, 'build_opener', return_value=_Opener(URLError(reason))) as build:
                with self.assertRaises(URLError):
                    h.open_direct(Request('https://example.test/file'), 3)
                self.assertEqual(build.call_count, 1)

    def test_exhausted_time_does_not_start_second_connection(self):
        with patch.object(h, 'time') as clock, patch.object(h, 'build_opener', return_value=_Opener(ssl.SSLError('WRONG_VERSION_NUMBER'))) as build:
            clock.monotonic.side_effect = [0, 3]
            with self.assertRaises(TimeoutError):
                h.open_direct(Request('https://example.test/file'), 3)
            self.assertEqual(build.call_count, 1)

    def test_non_tls_failure_is_not_retried(self):
        first = _Opener(OSError('route failed'))
        with patch.object(h, 'build_opener', return_value=first) as build:
            with self.assertRaises(OSError):
                h.open_direct(Request('https://example.test/file'), 3)
        self.assertEqual(build.call_count, 1)


if __name__ == '__main__':
    unittest.main()
