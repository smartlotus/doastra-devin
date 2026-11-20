import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import requests

from research.act_cloud_first import drive_export


def response(status, received=None, payload=None):
    result = requests.Response()
    result.status_code = status
    if received is not None:
        result.headers["Range"] = f"bytes=0-{received}"
    result._content = json.dumps(payload).encode()
    result._content_consumed = True
    return result


class ActDriveUploadTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.archive = Path(directory) / "archive.tar.gz"
        self.archive.write_bytes(b"abcdefghij")
        self.drive = drive_export.DriveSession({})
        self.enterContext(patch.object(drive_export, "CHUNK", 4))
        self.enterContext(patch.object(drive_export.time, "sleep"))

    def test_partial_acknowledgement_and_network_error_resume_at_confirmed_offset(self):
        metadata = {"id": "test-object"}
        self.drive.request = Mock(side_effect=[
            response(308, received=1),
            requests.HTTPError(response=response(503)),
            response(308, received=3),
            response(308, received=7),
            response(200, payload=metadata),
        ])

        self.assertEqual(self.drive.resume_upload("session", self.archive, 10), metadata)
        requests_sent = [(call.kwargs["headers"]["Content-Range"], call.kwargs["data"])
                         for call in self.drive.request.call_args_list]
        self.assertEqual(requests_sent, [
            ("bytes 0-3/10", b"abcd"),
            ("bytes 2-5/10", b"cdef"),
            ("bytes */10", b""),
            ("bytes 4-7/10", b"efgh"),
            ("bytes 8-9/10", b"ij"),
        ])

    def test_acknowledgement_cannot_skip_unsent_bytes(self):
        self.drive.request = Mock(return_value=response(308, received=5))

        with self.assertRaisesRegex(RuntimeError, "Inconsistent Drive upload acknowledgement"):
            self.drive.resume_upload("session", self.archive, 10)
        self.drive.request.assert_called_once()
