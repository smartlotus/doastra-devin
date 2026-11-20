"""Small retained fixtures exercise real fetch, hash verification and hydration."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import unittest
from unittest.mock import patch
import uuid

import restore_original_inputs as adapter

PROJECT = Path(__file__).resolve().parents[3]
SAVED = PROJECT / 'reports/smolvla_kaggle_20261026/clean_restore001'
PACKET = adapter.load('tested_packet', PROJECT / 'research/smolvla_kaggle_20261026/packet.py')
ENTRY = adapter.load('tested_entry', SAVED / 'resume_entry.py')
STORAGE = adapter.load('tested_storage', SAVED / 'api_storage.py')
TRANSPORT = adapter.load('tested_transport', SAVED / 'drive_transport.py')
FIXTURES = PROJECT / 'reports/project_status_20261028/smol_resume019/fixtures'


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.root = FIXTURES / uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.calls = 0
        manifest = []
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode='w') as archive:
            for index in range(79):
                name = 'inputs/source/fixture/%02d' % index
                data = ('input%d' % index).encode()
                row = dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                manifest.append(row)
                info = tarfile.TarInfo(name); info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            data = b'{"status":"PREPARED","used":{}}'
            info = tarfile.TarInfo('runs/cloud/BUDGET.json'); info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        self.media = stream.getvalue()
        self.binding = dict(file_id='fixture-source', bytes=len(self.media), sha256=hashlib.sha256(self.media).hexdigest())
        budget = dict(status='PAUSED', phase='base', step=0, pending=None, session_open=False,
                      used={'episodes_committed':7}, spent_s={'evaluation':2474.890274448})
        values = {'INPUT_MANIFEST.json':manifest, 'INPUT_BINDINGS.json':{'source':self.binding},
                  'runs/cloud/BUDGET.json':budget, 'runs/cloud/evaluation/0/18103000.json':{'success':False}}
        for name, value in values.items():
            path = self.root / name; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding='utf8')
        closure = {name:dict(bytes=(self.root/name).stat().st_size, sha256=PACKET.sha(self.root/name)) for name in values}
        (self.root/'CONTINUATION_MANIFEST.json').write_text(json.dumps({'files':closure}), encoding='utf8')
        self.original_budget = (self.root/'runs/cloud/BUDGET.json').read_bytes()

    def factory(self, root):
        self.calls += 1
        outer = self
        class Response:
            def iter_content(self, size):
                yield outer.media
            def close(self): pass
        api = TRANSPORT.DriveAPI(None, session=object())
        api.request = lambda *args, **kwargs: Response()
        store = STORAGE.Storage.__new__(STORAGE.Storage)
        store.root, store.api = root, api
        return store

    def run_restore(self):
        with patch.dict(adapter.SOURCE, self.binding, clear=True):
            return adapter.restore(self.root, PACKET, ENTRY, self.factory)

    def test_actual_fetch_and_hydrate_preserve_accepted_state(self):
        result = self.run_restore()
        self.assertEqual(result['inputs_restored'], 79)
        self.assertEqual(self.calls, 1)
        self.assertEqual((self.root/'runs/cloud/BUDGET.json').read_bytes(), self.original_budget)
        self.assertFalse(result['worker_started'])
        self.assertTrue((self.root/'durable/input_source_inputs.tar.json').is_file())
        with self.assertRaisesRegex(ValueError, 'unhydrated'):
            self.run_restore()
        self.assertEqual(self.calls, 1)

    def test_corrupt_download_rejected_before_hydration(self):
        self.media = bytes([self.media[0] ^ 1]) + self.media[1:]
        with self.assertRaisesRegex(TRANSPORT.TransportError, 'SHA256 mismatch'):
            self.run_restore()
        self.assertFalse((self.root/'inputs').exists())
        self.assertTrue((self.root/'source_inputs.tar.pending').exists())
        self.assertEqual((self.root/'runs/cloud/BUDGET.json').read_bytes(), self.original_budget)

    def test_changed_accepted_record_rejected_before_fetch(self):
        (self.root/'runs/cloud/evaluation/0/18103000.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'integrity/owner'):
            self.run_restore()
        self.assertEqual(self.calls, 0)

    def test_wrong_source_identity_rejected_before_fetch(self):
        with self.assertRaisesRegex(ValueError, 'source binding'):
            adapter.restore(self.root, PACKET, ENTRY, self.factory)
        self.assertEqual(self.calls, 0)

    def test_verified_existing_archive_reused_without_fetch(self):
        (self.root/'source_inputs.tar').write_bytes(self.media)
        result = self.run_restore()
        self.assertEqual(result['inputs_restored'], 79)
        self.assertEqual(self.calls, 0)
        self.assertIsNone(result['download_receipt'])


if __name__ == '__main__':
    unittest.main()
