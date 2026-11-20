"""Execute the generated bootstrap prefix with a synthetic, marked tiny archive."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time
import unittest
from .notebook import notebook


class BootstrapTest(unittest.TestCase):
    def check_prefix(self, parent_exists):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            mount = root/'input'; mount.mkdir()
            original = root/'original.bin'; original.write_bytes(b'synthetic original')
            raw = b'synthetic member, not scientific data'
            archive = mount/'source052.bin'
            with tarfile.open(archive, 'w') as tar:
                member = tarfile.TarInfo('fixture.txt'); member.size = len(raw)
                tar.addfile(member, io.BytesIO(raw))
            binding = dict(access=dict(expires_at_epoch=time.time()+3600),
                original039_archive_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                archive_bytes=archive.stat().st_size,
                archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                members={'fixture.txt':hashlib.sha256(raw).hexdigest()})
            (mount/'BINDING.json').write_bytes(json.dumps(binding,indent=2).encode())
            target = root/'temp'/'contact052_source'
            if parent_exists: target.parent.mkdir()
            source = ''.join(notebook(binding)['cells'][0]['source'])
            source = source.split("body='import json,sys;",1)[0]
            source = source.replace('/kaggle/input/datasets/lotus30/act-contact-source052', mount.as_posix())
            source = source.replace('/kaggle/input/datasets/lotus30/act-feedback-source039/source026.bin', original.as_posix())
            source = source.replace('/kaggle/temp/contact052_source',target.as_posix())
            exec(compile(source,'generated-bootstrap','exec'),{})
            self.assertEqual((target/'fixture.txt').read_bytes(),raw)
            self.assertEqual(json.loads((target/'DEPLOY_BINDING.json').read_bytes()),binding)
            with self.assertRaises(FileExistsError): exec(compile(source,'duplicate-bootstrap','exec'),{})

    def test_absent_parent(self): self.check_prefix(False)
    def test_existing_parent(self): self.check_prefix(True)


if __name__ == '__main__': unittest.main()
