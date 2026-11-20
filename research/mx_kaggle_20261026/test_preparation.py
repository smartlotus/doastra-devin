import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from . import recovery
from .contents_adapter import PrivateContents

ROOT = Path(__file__).resolve().parents[2]
PACKET = ROOT / '.runtime/mx_kaggle_20261025/mounted007/cold'


class PreparationTests(unittest.TestCase):
    def setUp(self):
        # All fixtures remain in the department-owned report tree.
        root = ROOT / 'reports/mx_kaggle_20261026/fixtures'
        root.mkdir(parents=True, exist_ok=True)
        self.base = Path(tempfile.mkdtemp(dir=root))

    def test_real_capsule_restore(self):
        archive = self.base / 'capsule.tar'
        result = recovery.build(PACKET, archive)
        self.assertEqual(result['formal_updates'], 500)
        self.assertEqual(result['formal_episodes'], 24)
        dest = self.base / 'restored'
        self.assertEqual(recovery.restore(archive, dest, result['sha256']), result)
        with self.assertRaises(FileExistsError):
            recovery.restore(archive, dest, result['sha256'])
        with self.assertRaises(ValueError):
            recovery.restore(archive, self.base / 'other', '0' * 64)

    def test_reject_extra_secret(self):
        archive = self.base / 'capsule.tar'; recovery.build(PACKET, archive)
        with tarfile.open(archive, 'a') as out:
            info = tarfile.TarInfo('private/access.json'); info.size = 2
            out.addfile(info, io.BytesIO(b'{}'))
        with self.assertRaises(ValueError): recovery.inspect(archive)

    def test_reject_corrupt_plan_and_unsafe_path(self):
        with self.assertRaises(ValueError): recovery.manifest(b'{}')
        for path in ('../private', '/absolute', 'a\\b', 'C:/x', './x'):
            with self.assertRaises(ValueError): recovery.name(path)

    def test_contents_exact_roundtrip_and_no_overwrite(self):
        storage = {}; adapter = PrivateContents('/private', storage.__getitem__, storage.__setitem__)
        source = self.base / 'candidate.json'
        source.write_text(json.dumps(dict(access_token='FIXTURE_ONLY', expires_at_epoch=1, scopes=[])))
        adapter.upload(source, '/private/candidate.json')
        target = self.base / 'readback.json'; adapter.download('/private/candidate.json', target)
        self.assertEqual(source.read_bytes(), target.read_bytes())
        with self.assertRaises(FileExistsError): adapter.download('/private/candidate.json', target)
        with self.assertRaises(ValueError): adapter.download('/public/candidate.json', target)

    def test_master_and_mismatch_rejected(self):
        writes = []
        adapter = PrivateContents('/private', lambda p: b'{}', lambda p, raw: writes.append(raw))
        source = self.base / 'candidate.json'; source.write_text('{"nested":{"refresh_token":"FIXTURE"}}')
        with self.assertRaises(ValueError): adapter.upload(source, '/private/candidate.json')
        self.assertEqual(writes, [])
        source.write_text('{"request_id":"fixture"}')
        with self.assertRaises(ValueError): adapter.upload(source, '/private/request.json')
        self.assertEqual(len(writes), 1)

    def test_ambiguous_mutation_not_retried(self):
        writes = []
        def fail(path, raw):
            writes.append(path); raise TimeoutError('fixture')
        adapter = PrivateContents('/private', lambda p: b'{}', fail)
        source = self.base / 'request.json'; source.write_text('{}')
        with self.assertRaises(TimeoutError): adapter.upload(source, '/private/request.json')
        self.assertEqual(len(writes), 1)


if __name__ == '__main__': unittest.main()
