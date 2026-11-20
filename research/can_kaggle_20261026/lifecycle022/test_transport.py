import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest

from research.can_kaggle_20261026.lifecycle022 import transport as t

REPORT = Path('reports/can_kaggle_20261026/lifecycle022')


class API:
    def __init__(self, value, contract):
        self.raw = json.dumps(value).encode()
        self.digest = hashlib.sha256(self.raw).hexdigest()
        self.rows = [dict(id='fixture', name=t.generation(contract, 'stop')+'-'+self.digest,
                         size=len(self.raw), parents=['fixture_parent'],
                         appProperties=dict(sha256=self.digest, doastra_line='can'))]
    def request(self, *a, **kw):
        outer = self
        class Reply:
            def json(self): return dict(files=outer.rows)
            def close(self): pass
        return Reply()
    def verify_bytes(self, identity, digest, size, stream):
        stream.write(self.raw)
        return len(self.raw)


class Drive:
    parent_id = 'fixture_parent'
    def __init__(self): self.puts = 0
    def token_ready(self, until): self.until = until
    def put(self, path, generation, deadline):
        self.puts += 1
        return dict(tier=t.PROVIDER_TIER, provider_readback=True,
                    sha256=t.sha(path), bytes=Path(path).stat().st_size,
                    parent_id=self.parent_id, file_id='SYNTHETIC_ONLY')


class Tests(unittest.TestCase):
    def setUp(self):
        REPORT.mkdir(parents=True, exist_ok=True)
        self.base = Path(tempfile.mkdtemp(prefix='synthetic_', dir=REPORT))
        (self.base/'SYNTHETIC_ONLY').write_text('No provider or credential used')
        (self.base/'NATIVE_CONTRACT.json').write_text('{}')
        self.h = t.sha(self.base/'NATIVE_CONTRACT.json')
    def test_actual_stop_readback_scope_and_duplicate(self):
        api = API(dict(action='STOP', contract_sha256=self.h), self.h)
        self.assertTrue(t.poll_stop(api, 'fixture_parent', self.h, self.base))
        self.assertTrue((self.base/'STOP').exists())
        api.rows *= 2
        with self.assertRaises(ValueError): t.poll_stop(api, 'fixture_parent', self.h, self.base)
    def test_foreign_and_corrupted_stop_rejected(self):
        api = API(dict(action='STOP', contract_sha256='f'*64), self.h)
        with self.assertRaises(ValueError): t.poll_stop(api, 'fixture_parent', self.h, self.base)
        api.raw += b' '
        with self.assertRaises(ValueError): t.poll_stop(api, 'fixture_parent', self.h, self.base)
        self.assertFalse((self.base/'STOP').exists())
    def fixture(self, confirmed):
        (self.base/'run').mkdir()
        (self.base/'run/calls.db').write_bytes(b'raw fixture bytes')
        (self.base/'owned_process021').mkdir()
        t.save(self.base/'owned_process021/WORKER_EXIT.json', dict(owned_exit_confirmed=confirmed))
    def test_unconfirmed_exit_refuses_upload(self):
        self.fixture(False)
        drive = Drive()
        with self.assertRaises(ValueError):
            t.finalize(drive, self.base, self.h, self.base/'raw.tar', time.time()+30)
        self.assertEqual(drive.puts, 0)
    def test_full_archive_and_receipt_required(self):
        self.fixture(True)
        drive = Drive()
        result = t.finalize(drive, self.base, self.h, self.base/'raw.tar', time.time()+30)
        self.assertIn('run/calls.db', result['files'])
        self.assertFalse(result['resource_release_verified'])
        with self.assertRaises(ValueError):
            t.finalize(drive, self.base, self.h, self.base/'raw.tar', time.time()+30)
        self.assertEqual(drive.puts, 1)
    def test_original_public_drive_put_schema(self):
        from extensions.can_r2.min_path_drive_v2 import PublicDrive
        self.fixture(True)
        client = PublicDrive.__new__(PublicDrive)
        client.parent_id = 'fixture_parent'
        client.token_ready = Drive().token_ready  # synthetic expiry boundary only
        def command(args, deadline):
            path = Path(args[args.index('--source')+1])
            return dict(tier=t.PROVIDER_TIER, line='can', parent_id=client.parent_id,
                        file_id='SYNTHETIC_ONLY', bytes=path.stat().st_size, sha256=t.sha(path))
        client.command = command
        result = t.finalize(client, self.base, self.h, self.base/'raw.tar', time.time()+30)
        self.assertEqual(result['receipt']['status'], 'PROVIDER_API_COMMITTED')
    def test_bad_receipt_never_marks_finalized(self):
        self.fixture(True)
        class BadDrive(Drive):
            def put(self, *args): return dict(provider_readback=True)
        with self.assertRaises(ValueError):
            t.finalize(BadDrive(), self.base, self.h, self.base/'raw.tar', time.time()+30)
        self.assertFalse((self.base/'FINAL_READBACK_022.json').exists())


if __name__ == '__main__': unittest.main(verbosity=2)
