"""Fake provider round trip for the hosted legacy archive."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from research.ab_a import a02_legacy_hosted as hosted


TOKEN = 'fixture-token-should-never-appear'
PRIVATE = b'opaque-checkpoint-marker-never-in-receipt'
SESSION = 'https://www.googleapis.com/upload/drive/v3/files?upload_id=private-session'


def fixture():
    runs, bodies = [], {}
    for attempt, (kernel, source_sha) in hosted.SOURCES.items():
        run_id = f'ab_a_a02_native_qualification_20261110_{attempt:03d}'
        files = []
        contents = {
            f'{run_id}/ATTEMPT.json': json.dumps(dict(run_id=run_id, automatic_replay=False)).encode(),
            f'{run_id}/CHECKPOINT.json': json.dumps(hosted.CHECKPOINT).encode(),
            f'{run_id}/checkpoint.pkl': PRIVATE+str(attempt).encode(),
            'NATIVE_PHASE1_STDOUT.txt': b'',
        }
        for name, data in contents.items():
            url = f'https://storage.googleapis.com/fixture/{attempt}/{name}?signature=private-source'
            files.append(dict(name=name, url=url, sha256=hashlib.sha256(data).hexdigest()))
            bodies[url] = data
        runs.append(dict(run_id=run_id, kernel_id=kernel, version=1, source_sha256=source_sha,
                         ref=f'lotus30/doastra-ab-a-native-qualification-20261110-{attempt:03d}',
                         checkpoint=dict(hosted.CHECKPOINT), files=files))
    spec = dict(run_id=hosted.RUN_ID, folder_id='fixtureFolderId', drive_file_id='fixtureObjectId',
                drive_access_token=TOKEN, drive_expiry_epoch=time.time()+120, legacy_runs=runs)
    return spec, bodies


class Response(io.BytesIO):
    def __init__(self, status, data=b'', **headers):
        super().__init__(data)
        self.status, self.headers = status, headers


class FakeOpener:
    def __init__(self, spec, bodies):
        self.spec, self.bodies = spec, bodies
        self.session = SESSION
        self.metadata = None
        self.uploaded = None
        self.creates = 0
        self.readbacks = 0

    def open(self, request, timeout):
        url = request.full_url
        if url in self.bodies:
            self.assert_no_authorization(request)
            body = self.bodies[url]
            return Response(200, body, **{'Content-Length': str(len(body))})
        endpoint = urlsplit(url)
        if request.method == 'POST':
            self.creates += 1
            self.metadata = json.loads(request.data)
            return Response(200, Location=self.session)
        if request.method == 'PUT':
            self.assert_no_authorization(request)
            self.uploaded = request.data
            return Response(200, json.dumps(dict(id=self.spec['drive_file_id'])).encode())
        if endpoint.path.endswith(self.spec['folder_id']):
            return Response(200, json.dumps(dict(id=self.spec['folder_id'], trashed=False,
                                               capabilities=dict(canAddChildren=True))).encode())
        if endpoint.path.endswith(self.spec['drive_file_id']):
            if self.uploaded is None:
                return Response(404)
            if endpoint.query == 'alt=media':
                self.readbacks += 1
                return Response(200, self.uploaded)
            meta = dict(self.metadata, size=str(len(self.uploaded)), trashed=False,
                        sha256Checksum=hashlib.sha256(self.uploaded).hexdigest())
            return Response(200, json.dumps(meta).encode())
        raise AssertionError('unexpected request')

    @staticmethod
    def assert_no_authorization(request):
        if request.get_header('Authorization') is not None:
            raise AssertionError('credentials sent to capability URL')


class LegacyHostedTests(unittest.TestCase):
    def setUp(self):
        self.real_temporary = tempfile.TemporaryDirectory
        root = Path(__file__).resolve().parents[2]
        self.workspace = patch.object(hosted.tempfile, 'TemporaryDirectory',
            side_effect=lambda **kwargs: self.real_temporary(dir=root, **kwargs))
        self.workspace.start()
        self.addCleanup(self.workspace.stop)

    def test_main_outputs_only_receipt_and_reconciles_existing_object(self):
        spec, bodies = fixture()
        opener = FakeOpener(spec, bodies)
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {'AB_A_LEGACY_HOSTED_SPEC': json.dumps(spec)}), \
                patch.object(hosted.signal, 'signal'), patch.object(hosted.signal, 'alarm', create=True), \
                patch.object(hosted.signal, 'SIGALRM', 14, create=True), \
                patch.object(hosted.transport, 'build_opener', return_value=opener), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            self.assertEqual(hosted.main(), 0)
            self.assertNotIn('AB_A_LEGACY_HOSTED_SPEC', os.environ)
        output = stdout.getvalue()
        self.assertEqual(stderr.getvalue(), '')
        for private in (TOKEN, 'private-source', 'private-session', PRIVATE.decode()):
            self.assertNotIn(private, output)
        marker, body = output.split(' ', 1)
        receipt = json.loads(body)
        self.assertEqual(marker, 'AB_A_LEGACY_HOSTED_RECEIPT')
        self.assertEqual(receipt['legacy_controls_preserved'], 64)
        self.assertEqual(receipt['scientific_calls'], 0)
        self.assertEqual(receipt['archive']['sha256'], hashlib.sha256(opener.uploaded).hexdigest())
        self.assertEqual(len(receipt['archive']['files']), 16)
        self.assertEqual(opener.metadata['id'], spec['drive_file_id'])
        self.assertEqual(hosted.transfer(hosted.parse_spec(json.dumps(spec)), opener), receipt)
        self.assertEqual((opener.creates, opener.readbacks), (1, 2))

    def test_refuses_invalid_source_identity_and_checkpoint_before_upload(self):
        spec, bodies = fixture()
        spec['legacy_runs'][0]['version'] = 2
        with self.assertRaisesRegex(hosted.transport.TransferError, 'identity_mismatch'):
            hosted.parse_spec(json.dumps(spec))
        spec['legacy_runs'][0]['version'] = 1
        checkpoint = spec['legacy_runs'][0]['files'][1]
        del checkpoint['sha256']
        bodies[checkpoint['url']] = json.dumps(dict(hosted.CHECKPOINT, next_control=15)).encode()
        opener = FakeOpener(spec, bodies)
        with self.assertRaisesRegex(hosted.transport.TransferError, 'checkpoint_identity_mismatch'):
            hosted.transfer(hosted.parse_spec(json.dumps(spec)), opener)
        self.assertEqual(opener.creates, 0)

    def test_rejects_upload_session_off_drive(self):
        spec, bodies = fixture()
        opener = FakeOpener(spec, bodies)
        opener.session = 'https://storage.googleapis.com/upload/drive/v3/files?upload_id=evil'
        with self.assertRaisesRegex(hosted.transport.TransferError, 'invalid_legacy_upload_session'):
            hosted.transfer(hosted.parse_spec(json.dumps(spec)), opener)
        self.assertIsNone(opener.uploaded)


if __name__ == '__main__':
    unittest.main()
