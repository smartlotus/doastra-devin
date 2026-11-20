import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from . import recovery_readonly as r


class API:
    def __init__(self, rows, body=b'original', truncated=False):
        self.rows, self.body, self.calls = rows, body, []
        self.truncated = truncated

    def metadata(self, file_id):
        self.calls.append(('GET', file_id))
        if file_id == r.PARENT:
            return dict(id=r.PARENT, mimeType='application/vnd.google-apps.folder', appProperties={'doastra_line':'mainline'})
        return next(row for row in self.rows if row['id'] == file_id)

    def request(self, method, url, **kwargs):
        self.calls.append((method, url))
        value = dict(files=self.rows)
        if self.truncated:
            value['nextPageToken'] = 'private-not-reproduced'
        raw = json.dumps(value).encode()
        return types.SimpleNamespace(iter_content=lambda _: [raw], close=lambda: None)

    def verify_bytes(self, file_id, checksum, size, output):
        self.calls.append(('GET', file_id))
        if hashlib.sha256(self.body).hexdigest() != checksum:
            raise ValueError('Bad bytes')
        output.write(self.body)
        return len(self.body)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=r.REPORT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        _, self.expected = r.identities()
        generation = next(iter(self.expected))
        checksum = hashlib.sha256(b'original').hexdigest()
        self.row = dict(id='fixed-original-id', name=generation+'-'+checksum,
            size='8', parents=[r.PARENT], mimeType='application/octet-stream',
            appProperties={'doastra_line':'mainline', 'sha256':checksum, 'ignored':'secret'})

    def test_one_bounded_listing_then_exact_original_get(self):
        api = API([self.row])
        store = types.SimpleNamespace(api=api)
        result = r.list_once(store, self.root)
        self.assertEqual(len(api.calls), 2)
        self.assertEqual(len(result['candidates']), 1)
        self.assertNotIn('secret', json.dumps(result))
        target = self.root / 'fetch'
        target.mkdir()
        fetched = r.fetch_one(store, self.root/'LISTING.json', self.row['id'], target)
        self.assertEqual((target/'ORIGINAL.bin').read_bytes(), b'original')
        self.assertIsNone(fetched['next_legal_case'])
        self.assertTrue(all(method == 'GET' for method, _ in api.calls))

    def test_empty_and_truncated_never_clear_exposure(self):
        api = API([], truncated=True)
        result = r.list_once(types.SimpleNamespace(api=api), self.root)
        self.assertFalse(result['listing_complete'])
        self.assertEqual(result['candidates'], [])
        self.assertIsNone(result['next_legal_case'])
        self.assertNotIn('private-not-reproduced', json.dumps(result))
        self.assertEqual(len(api.calls), 2)

    def test_matching_foreign_parent_rejected(self):
        self.row['parents'] = ['foreign']
        with self.assertRaises(ValueError):
            r.checked_row(self.row, self.expected)

    def test_unlisted_id_and_changed_metadata_rejected(self):
        store = types.SimpleNamespace(api=API([self.row]))
        r.list_once(store, self.root)
        target = self.root/'fetch'
        target.mkdir()
        with self.assertRaises(ValueError):
            r.fetch_one(store, self.root/'LISTING.json', 'unlisted-id', target)
        self.row['size'] = '9'
        with self.assertRaises(ValueError):
            r.fetch_one(store, self.root/'LISTING.json', self.row['id'], target)

    def test_exact_original_transport_import_without_auth(self):
        store = r.make_store(self.root/'nonexistent-access.json', self.root)
        self.addCleanup(store.api.session.close)
        self.assertFalse((self.root/'unused_store').exists())


if __name__ == '__main__':
    unittest.main()
