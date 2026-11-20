import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch
from . import root

class DeploymentTest(unittest.TestCase):
    def test_package_configuration_and_bytes(self):
        _,m=root.configured()
        m.boundary()
        for name,item in root.payload().items():
            self.assertEqual(item['text'].encode(),(root.ROOT/name).read_bytes())
            self.assertEqual(hashlib.sha256(item['text'].encode()).hexdigest(),item['sha256'])

    def test_actual_generated_prefix(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            p=Path(d); mount=p/'input';mount.mkdir()
            original=p/'original.bin';original.write_bytes(b'synthetic original')
            raw=b'synthetic fixture'
            archive=mount/'source052.bin'
            with tarfile.open(archive,'w') as tar:
                info=tarfile.TarInfo('fixture.txt');info.size=len(raw)
                tar.addfile(info,io.BytesIO(raw))
            sha=lambda x:hashlib.sha256(x).hexdigest()
            binding=dict(access=dict(expires_at_epoch=time.time()+3600),original039_archive_sha256=sha(original.read_bytes()),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive.read_bytes()),members={'fixture.txt':sha(raw)})
            (mount/'BINDING.json').write_bytes(json.dumps(binding,indent=2).encode())
            access=dict(expires_at_epoch=time.time()+3600,synthetic=True)
            text=''.join(root.notebook(binding,access)['cells'][0]['source'])
            self.assertIn('contact_deploy062.entry',text)
            text=text.split("body='import json,sys;",1)[0]
            target=p/'temp'/'contact052_source'
            text=text.replace('/kaggle/input/datasets/lotus30/act-contact-source052',mount.as_posix()).replace('/kaggle/input/datasets/lotus30/act-feedback-source039/source026.bin',original.as_posix()).replace('/kaggle/temp/contact052_source',target.as_posix())
            exec(compile(text,'generated062','exec'),{})
            for name in root.OVERLAY:self.assertEqual((target/name).read_bytes(),(root.ROOT/name).read_bytes())
            self.assertEqual(json.loads((target/'DEPLOY_BINDING.json').read_bytes())['access'],access)
            with self.assertRaises(FileExistsError):exec(compile(text,'duplicate062','exec'),{})

if __name__=='__main__':unittest.main()
