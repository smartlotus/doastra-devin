import importlib.util
from pathlib import Path
import unittest
from urllib.error import HTTPError

SPEC = importlib.util.spec_from_file_location("network_probe", Path(__file__).with_name("network_probe.py"))
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class Response:
    status = 206
    headers = {"Content-Length": "4", "Content-Range": "bytes 0-3/100", "ETag": "e1", "Content-Type": "application/json"}
    def __enter__(self): return self
    def __exit__(self, *_): return False
    def read1(self, _): return b"test"
    def geturl(self): return 'https://example.test/a'


class NetworkProbeTests(unittest.TestCase):
    def test_probe_records_range_and_eta(self):
        seen = {}
        def fake(request, timeout):
            seen["range"] = request.headers["Range"]
            seen["timeout"] = timeout
            return Response()
        old = probe.urlopen
        probe.urlopen = fake
        try:
            row = probe.probe({"name": "fixture", "url": "https://example.test/a", "required": True}, timeout=1, sample_bytes=4)
            summary = probe.run([{"name": "fixture", "url": "https://example.test/a", "required": True}], timeout=1, sample_bytes=4)
        finally:
            probe.urlopen = old
        self.assertEqual(seen, {"range": "bytes=0-3", "timeout": 1})
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["content_range"]["total"], 100)
        self.assertEqual(summary["status"], "DIAGNOSTIC_ONLY")

    def test_artifact_gate_accepts_exact_bytes_with_or_without_range(self):
        from unittest.mock import patch
        source = dict(name='weight', url='https://example.test/x', kind='artifact', expected_size=100)
        with patch.object(probe, 'urlopen', return_value=Response()):
            result = probe.run([source], sample_bytes=4)
        self.assertEqual(result['status'], 'PASS')
        self.assertTrue(result['sources'][0]['range_supported'])
        response = Response(); response.headers = {'Content-Length': '100'}; response.status = 200
        with patch.object(probe, 'urlopen', return_value=response):
            result = probe.run([source], sample_bytes=4)
        self.assertEqual(result['status'], 'PASS')
        self.assertFalse(result['sources'][0]['range_supported'])
        for headers, status in [({'Content-Length': '99'}, 200),
                                ({'Content-Range': 'bytes 0-3/99'}, 206),
                                ({'Content-Range': 'bytes 0-3/100', 'Content-Type': 'text/html'}, 206)]:
            response = Response(); response.headers = headers; response.status = status
            with patch.object(probe, 'urlopen', return_value=response):
                self.assertEqual(probe.run([source], sample_bytes=4)['status'], 'BLOCKED')

    def test_bounds_and_empty_input_refused(self):
        for sources in [[], [dict(name='x',url='http://bad')],
                        [dict(name='x',url='https://example.test/x',kind='artifact')]]:
            with self.assertRaises(ValueError): probe.run(sources)

    def test_http_error_is_evidence_and_blocks_required_source(self):
        def fake(*_, **__): raise HTTPError("https://example.test", 503, "busy", {}, None)
        old = probe.urlopen; probe.urlopen = fake
        try:
            result = probe.run([{"name": "fixture", "url": "https://example.test/a", "required": True}], timeout=1, sample_bytes=4)
        finally:
            probe.urlopen = old
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["sources"][0]["http_status"], 503)


if __name__ == "__main__": unittest.main()
