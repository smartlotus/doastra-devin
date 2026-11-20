"""Recovery retains the original archive/session and never calls native work."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research/ab_a_next'), str(ROOT.parents[1]/'research/act_cloud_first')]
import native_live_cloud as cloud


class Reply:
    def __init__(self, value=None, headers=None):
        self.value, self.headers = value, headers or {}
    def __enter__(self): return self
    def __exit__(self, *_): return False
    def json(self): return self.value


class Drive:
    def __init__(self):
        self.metadata = None
        self.creates = 0
        self.locations = []
        self.fail = None
        self.body = None
        self.readbacks = 0
    def request(self, method, url, **kwargs):
        if method == 'GET':
            if self.metadata is None:
                response = requests.Response();response.status_code = 404
                raise requests.HTTPError(response=response)
            return Reply(self.metadata)
        assert method == 'POST'
        self.creates += 1
        self.pending = kwargs['json']
        if self.fail == 'create_uncertain':
            raise requests.ConnectionError('fixture')
        return Reply(headers={'Location': 'https://www.googleapis.com/upload/fixture-session'})
    def resume_upload(self, location, path, size):
        self.locations.append(location)
        self.body = path.read_bytes()
        assert len(self.body) == size
        if self.fail == 'partial':
            raise requests.ConnectionError('fixture')
        self.metadata = dict(self.pending, size=str(size), shared=False, trashed=False)
        if self.fail == 'completed_uncertain':
            raise requests.ConnectionError('fixture')
        return self.metadata
    def readback_sha(self, file_id):
        assert file_id == self.metadata['id']
        self.readbacks += 1
        return len(self.body), hashlib.sha256(self.body).hexdigest()


class NativeArchiveRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT/'.ops/local')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.evidence = self.root/'evidence';self.evidence.mkdir()
        (self.evidence/'state.json').write_text('{"fixture":true}')
        self.spec = dict(run_id='native-fixture', binding='a'*64, folder_id='folder',
                         archive_id='original-file-id', evidence_cap_bytes=64*1024**2)
        self.credential = dict(client_id='fixture-client', refresh_token='fixture-refresh')
        self.drive = Drive()
    def archive(self):
        return cloud.archive(self.evidence, self.spec, self.drive, self.credential)
    def test_partial_upload_resumes_same_session_and_frozen_bytes(self):
        self.drive.fail = 'partial'
        with self.assertRaises(requests.ConnectionError): self.archive()
        first = self.drive.body
        protected = (self.root/'native-fixture_UPLOAD_SESSION.enc').read_bytes()
        self.assertNotIn(b'www.googleapis.com', protected)
        self.assertNotIn(b'fixture-refresh', protected)
        self.drive.fail = None
        result = self.archive()
        self.assertEqual(first, self.drive.body)
        self.assertEqual(self.drive.creates, 1)
        self.assertEqual(self.drive.locations, [self.drive.locations[0]]*2)
        self.assertEqual(result['uploaded']['file_id'], 'original-file-id')
        self.assertEqual(result['uploaded']['provider_readback'], 'FULL_BYTE_SHA256_PASS')
        self.assertEqual(self.drive.readbacks, 1)
    def test_completed_uncertain_upload_is_accepted_without_another_put(self):
        self.drive.fail = 'completed_uncertain'
        with self.assertRaises(requests.ConnectionError): self.archive()
        result = self.archive()
        self.assertEqual(self.drive.creates, 1)
        self.assertEqual(len(self.drive.locations), 1)
        self.assertEqual(self.drive.readbacks, 1)
        self.assertEqual(result['uploaded']['sha256'], hashlib.sha256(self.drive.body).hexdigest())
    def test_uncertain_create_and_changed_archive_are_not_automatically_replayed(self):
        self.drive.fail = 'create_uncertain'
        with self.assertRaises(requests.ConnectionError): self.archive()
        self.drive.fail = None
        with self.assertRaisesRegex(ValueError, 'uncertain upload-session'): self.archive()
        self.assertEqual(self.drive.creates, 1)
        intent = json.loads((self.root/'NATIVE_LIVE_ARCHIVE_INTENT.json').read_bytes())
        (self.root/intent['archive']['name']).write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'frozen archive'): self.archive()
        self.assertEqual(self.drive.creates, 1)


class WorkerStorageTests(unittest.TestCase):
    def test_records_preserved_reserve_before_allowing_native_workers(self):
        reserve = 12*1024**3
        for working_free in (reserve-1, reserve):
            with self.subTest(working_free=working_free), tempfile.TemporaryDirectory(dir=ROOT/'.ops/local') as directory:
                evidence = Path(directory)/'evidence'
                scratch = Path(directory)/'scratch'
                evidence.mkdir()
                scratch.mkdir()
                with patch.object(cloud.shutil, 'disk_usage', side_effect=[
                        SimpleNamespace(free=working_free), SimpleNamespace(free=reserve+1)]):
                    if working_free < reserve:
                        with self.assertRaisesRegex(ValueError, 'reserve blocks native workers'):
                            cloud.require_worker_storage(evidence, scratch, reserve)
                    else:
                        cloud.require_worker_storage(evidence, scratch, reserve)
                proof = json.loads((evidence/'WORKER_STORAGE.json').read_bytes())
                self.assertEqual(proof, dict(working_free_bytes=working_free, scratch_free_bytes=reserve+1,
                    required_working_free_bytes=reserve, shared_filesystem=True))


class HistoricalCutTests(unittest.TestCase):
    def test_second_cut_must_use_its_own_frozen_reference(self):
        path = ROOT/'plans/20261112_ab_a_next/native_live_003/SPEC.json'
        spec = json.loads(path.read_bytes())
        cloud.validate(spec)
        spec['live_control']['head'] = 6102

        def rebind():
            spec.pop('binding', None)
            body = json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            spec['binding'] = hashlib.sha256(body).hexdigest()

        rebind()
        with self.assertRaisesRegex(ValueError, 'reference and historical live cut'):
            cloud.validate(spec)
        member, = (row for row in spec['reference_archive']['files']
                   if row['name']=='cases/unit_015/A2_BRANCH_a04-train-02-t007_COMPLETE_NEW_PREFIX.jsonl.gz')
        spec['reference_archive']['reference_member'] = member
        rebind()
        cloud.validate(spec)
        self.assertEqual(cloud.live_cut(spec), dict(root_id='a04-train-02', head=6102,
            cut_id='a04-train-02-t007', control=7, source_id='fte6102'))


if __name__ == '__main__': unittest.main()
