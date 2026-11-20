"""Asset integrity tests; no installs or scientific calls."""
import json
from pathlib import Path
import tempfile
import unittest
from .environment import sha, verify_assets


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.runtime')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'wheels').mkdir()
        self.assets = []
        for name in ('linux_requirements.lock', 'wheels/fixture.whl'):
            p = self.root / name
            p.write_bytes(b'fixture')
            self.assets.append(dict(relative_path=name, size_bytes=p.stat().st_size, sha256=sha(p)))

    def manifest(self):
        p = self.root / 'manifest.json'
        p.write_text(json.dumps({'assets': self.assets}))
        return sha(p)

    def test_valid_then_corrupt_wheel_rejected(self):
        pinned = self.manifest()
        self.assertEqual(verify_assets(self.root, pinned), 2)
        (self.root / 'wheels/fixture.whl').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'differs'):
            verify_assets(self.root, pinned)

    def test_changed_manifest_rejected(self):
        pinned = self.manifest()
        self.assets.pop()
        self.manifest()
        with self.assertRaisesRegex(ValueError, 'manifest differs'):
            verify_assets(self.root, pinned)

    def test_traversal_and_duplicates_rejected(self):
        for bad in ('../outside', '/outside', 'C:/outside', 'wheels/fixture.whl'):
            with self.subTest(bad=bad):
                self.assets.append(dict(self.assets[-1], relative_path=bad))
                pinned = self.manifest()
                with self.assertRaisesRegex(ValueError, 'Unsafe or duplicate'):
                    verify_assets(self.root, pinned)
                self.assets.pop()


if __name__ == '__main__':
    unittest.main()
