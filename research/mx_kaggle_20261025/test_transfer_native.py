"""Exercise one-create and immutable full-byte readback without a provider."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import transfer_native as module


class TransferTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]/'.runtime/mx_kaggle_20261025'
        self.temp=tempfile.TemporaryDirectory(dir=root)
        self.root=Path(self.temp.name);self.attempt=self.root/'source';self.attempt.mkdir()
        self.source=self.attempt/'native.tar';self.source.write_bytes(b'actual tiny archive fixture')
        self.ref=dict(bytes=self.source.stat().st_size,sha256=module.sha(self.source))
        module.save(self.attempt/'READBACK.json',dict(status='ORIGINAL_NATIVE_ARCHIVE_FULL_BYTES_VERIFIED',
            file_id=module.FILE_ID,**self.ref))
        self.base=self.root/'upload'
        self.patches=[patch.object(module,'ROOT',self.root),patch.object(module,'ATTEMPT',self.attempt),
            patch.object(module,'BASE',self.base),patch.object(module,'ARCHIVES',{'native':self.ref}),
            patch.object(module,'metadata',return_value=dict(private=True,version=1)),
            patch.object(module,'indexed_files',side_effect=self.index)]
        for item in self.patches:item.start()
        self.api=Mock();self.api.dataset_create_new.side_effect=self.created
        self.api.dataset_download_file.side_effect=self.download
        self.old_temp=tempfile.tempdir;self.old_retry=self.api.with_retry

    def tearDown(self):
        for item in reversed(self.patches):item.stop()
        self.temp.cleanup()

    def created(self,*args,**kwargs):
        self.assertEqual(tempfile.tempdir,str((self.base/'temporary').resolve()))
        self.assertFalse(kwargs['public'])
        self.assertTrue((self.base/'INTENT.json').is_file())
        def create_dataset():pass
        self.api.with_retry(create_dataset)
        self.old_retry.assert_called_with(create_dataset,max_retries=1)
        result=Mock();result.to_dict.return_value={'status':'ready'};return result

    def index(self,*args):
        return {k:v['bytes'] for k,v in module.read(self.base/'INTENT.json')['files'].items()}

    def download(self,ref,name,**kwargs):
        self.assertEqual(ref,module.REF+'/1')
        (Path(kwargs['path'])/name).write_bytes((self.base/'packet'/name).read_bytes())

    def test_create_once_restores_globals(self):
        module.create(self.api)
        self.assertIs(self.api.with_retry,self.old_retry)
        self.assertEqual(tempfile.tempdir,self.old_temp)
        with self.assertRaises(FileExistsError):module.create(self.api)
        self.assertEqual(self.api.dataset_create_new.call_count,1)

    def test_unknown_create_never_replayed(self):
        self.api.dataset_create_new.side_effect=TimeoutError('unknown')
        with self.assertRaises(TimeoutError):module.create(self.api)
        self.assertEqual(module.read(self.base/'CREATE_ERROR.json')['status'],'UNKNOWN_RECONCILE_ONLY')
        with self.assertRaises(FileExistsError):module.create(self.api)
        self.assertEqual(self.api.dataset_create_new.call_count,1)
        self.assertIs(self.api.with_retry,self.old_retry)
        self.assertEqual(tempfile.tempdir,self.old_temp)

    def test_pending_index_does_not_download(self):
        module.create(self.api)
        with patch.object(module,'indexed_files',return_value={}):
            self.assertEqual(module.reconcile(self.api)['status'],'INDEX_PENDING_NO_GPU')
        self.api.dataset_download_file.assert_not_called()

    def test_full_readback_reused_and_corruption_rejected(self):
        module.create(self.api);result=module.reconcile(self.api)
        self.assertEqual(result['status'],'PRIVATE_NATIVE_VERSION1_INDEX_AND_BYTES_VERIFIED')
        self.assertEqual(module.reconcile(self.api),result)
        self.assertEqual(self.api.dataset_download_file.call_count,2)
        (self.root/result['readback']/module.NAME).write_bytes(b'corrupt')
        with self.assertRaises(ValueError):module.reconcile(self.api)
        self.assertEqual(self.api.dataset_download_file.call_count,2)

    def test_wrong_provider_bytes_rejected(self):
        module.create(self.api)
        self.api.dataset_download_file.side_effect=lambda ref,name,**kw: (Path(kw['path'])/name).write_bytes(b'wrong')
        with self.assertRaises(ValueError):module.reconcile(self.api)
        self.assertFalse((self.base/'READBACK.json').exists())

    def test_version_change_rejected(self):
        module.create(self.api)
        with patch.object(module,'metadata',side_effect=[dict(private=True,version=1),dict(private=True,version=2)]):
            with self.assertRaises(ValueError):module.reconcile(self.api)
        self.assertFalse((self.base/'READBACK.json').exists())


if __name__=='__main__':unittest.main()
