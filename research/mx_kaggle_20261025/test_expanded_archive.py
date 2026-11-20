import copy
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import Mock,patch

from . import expanded_archive as module


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]/'.runtime/mx_kaggle_20261025'
        self.temp=tempfile.TemporaryDirectory(dir=root);self.root=Path(self.temp.name)
        self.mount=self.root/'mount';self.mount.mkdir();self.original=self.root/'original.tar'
        self.data={'empty':b'','wheels/'+('long-name-'*16)+'.whl':bytes(range(256))*7,'manifest.json':b'{}'}
        with tarfile.open(self.original,'w',format=tarfile.PAX_FORMAT) as archive:
            for name,raw in self.data.items():
                info=tarfile.TarInfo(name);info.size=len(raw);info.mtime=123.125
                archive.addfile(info,io.BytesIO(raw));path=self.mount/name;path.parent.mkdir(exist_ok=True);path.write_bytes(raw)
        self.ref=dict(bytes=self.original.stat().st_size,sha256=module.sha(self.original))
        self.value=module.layout(self.original,self.ref);self.plan=self.root/'layout.json'
        self.plan.write_text(json.dumps(self.value))

    def tearDown(self):self.temp.cleanup()

    def test_exact_tar_reconstructed_including_pax_and_padding(self):
        target=self.root/'rebuilt.tar'
        self.assertEqual(module.rebuild(self.mount,self.plan,module.sha(self.plan),target),self.ref)
        self.assertEqual(target.read_bytes(),self.original.read_bytes())
        with self.assertRaises(FileExistsError):module.rebuild(self.mount,self.plan,module.sha(self.plan),target)

    def test_corrupt_mount_preserves_partial_and_refuses_replay(self):
        (self.mount/'manifest.json').write_bytes(b'xx');target=self.root/'bad.tar'
        with self.assertRaises(ValueError):module.rebuild(self.mount,self.plan,module.sha(self.plan),target)
        self.assertFalse(target.exists());self.assertTrue(self.root.joinpath('bad.tar.partial').exists())
        with self.assertRaises(FileExistsError):module.rebuild(self.mount,self.plan,module.sha(self.plan),target)

    def test_layout_binding_and_framing_corruption(self):
        with self.assertRaises(ValueError):module.rebuild(self.mount,self.plan,'0'*64,self.root/'bad.tar')
        bad=copy.deepcopy(self.value);bad['tail_base64']='AAAA'
        with self.assertRaises(ValueError):module.replay(bad,lambda name:(self.mount/name).open('rb'),lambda block:None)

    def test_duplicates_and_extra_member_bytes_refused(self):
        bad=copy.deepcopy(self.value);bad['files'].append(bad['files'][0])
        with self.assertRaises(ValueError):module.replay(bad,lambda name:(self.mount/name).open('rb'),lambda block:None)
        (self.mount/'manifest.json').write_bytes(b'{}extra')
        with self.assertRaises(ValueError):module.replay(self.value,lambda name:(self.mount/name).open('rb'),lambda block:None)

    def test_publication_race_preserves_other_target_and_partial(self):
        target=self.root/'race.tar';real_link=module.os.link
        def conflicting_link(source,destination):
            destination.write_bytes(b'other owner')
            return real_link(source,destination)
        with patch.object(module.os,'link',side_effect=conflicting_link):
            with self.assertRaises(FileExistsError):module.rebuild(self.mount,self.plan,module.sha(self.plan),target)
        self.assertEqual(target.read_bytes(),b'other owner')
        self.assertEqual(module.sha(self.root/'race.tar.partial'),self.ref['sha256'])

    def test_low_space_refuses_before_partial(self):
        target=self.root/'low.tar'
        with patch.object(module.shutil,'disk_usage',return_value=Mock(free=0)):
            with self.assertRaises(ValueError):module.rebuild(self.mount,self.plan,module.sha(self.plan),target)
        self.assertFalse((self.root/'low.tar.partial').exists())


if __name__=='__main__':unittest.main()
