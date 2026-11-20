"""Local development verification; no worker, native runtime or providers."""
import io
import json
from pathlib import Path
import unittest
import zipfile
from . import assets

ARCHIVE = assets.OUT / 'engineering_assets001.zip'


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with zipfile.ZipFile(ARCHIVE) as z:
            cls.payloads = {n: z.read(n) for n in z.namelist()}
        cls.names = set(cls.payloads) - {'MANIFEST.json'}

    def test_real_archive(self):
        result = assets.verify(ARCHIVE)
        self.assertEqual(result['qualified'], 11)
        self.assertFalse(result['resume_allowed'])
        self.assertEqual(result['unknown'], 1)

    def test_corrupt_asset(self):
        data = dict(self.payloads)
        name = next(n for n in data if n.endswith('.npz'))
        data[name] = data[name] + b'corrupt'
        with self.assertRaisesRegex(ValueError, 'Payload identity'):
            assets.check_contents(data.__getitem__, self.names)

    def test_changed_terminal(self):
        data = dict(self.payloads)
        data[assets.FINAL] = b'{"no_auto_successor": false}'
        with self.assertRaisesRegex(ValueError, 'Historical input identity'):
            assets.check_contents(data.__getitem__, self.names)

    def test_missing_asset(self):
        with self.assertRaisesRegex(ValueError, 'Missing or unregistered'):
            assets.check_contents(self.payloads.__getitem__, self.names - {assets.RUN + '/BUDGET.json'})

    def test_extra_member(self):
        with self.assertRaisesRegex(ValueError, 'Missing or unregistered'):
            assets.check_contents(self.payloads.__getitem__, self.names | {'extra'})

    def test_path_escape(self):
        for name in ('../escape', '/absolute', 'C:/path', 'x\\y', 'a/../b'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                assets.safe_name(name)
        with self.assertRaises(ValueError):
            assets.output_path(assets.ROOT / 'runs/forbidden')

    def test_manifest_cannot_grant_launch(self):
        data = dict(self.payloads)
        manifest = assets.decode(data['MANIFEST.json'])
        manifest['launch_ready'] = True
        data['MANIFEST.json'] = json.dumps(manifest).encode()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as z:
            for name, payload in data.items():
                z.writestr(name, payload)
        buffer.seek(0)
        with zipfile.ZipFile(buffer) as z, self.assertRaisesRegex(ValueError, 'Manifest declaration'):
            assets.inspect_zip(z)

    def test_existing_restore_refused(self):
        with self.assertRaises(FileExistsError):
            assets.restore(ARCHIVE, assets.OUT / 'restored001')

    def test_restored_exact_readback(self):
        dest = assets.OUT / 'restored001'
        for name in self.names:
            self.assertEqual(assets.sha((dest / name).read_bytes()), assets.sha(self.payloads[name]))


if __name__ == '__main__':
    unittest.main()
