import shutil
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import Mock,patch

from . import transfer_data as module


class DataTransferTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=module.ROOT/'.runtime/mx_kaggle_20261025')
        self.root=Path(self.temp.name);self.source=self.root/'source';self.source.mkdir();self.base=self.root/'upload'
        (self.source/'dataset.tar').write_bytes(b'original training data')
        (self.source/'descriptor.json').write_bytes(b'{"original":"descriptor"}')
        self.refs={name:dict(bytes=(self.source/source).stat().st_size,sha256=module.sha(self.source/source))
            for name,source in [(module.NAME,'dataset.tar'),('descriptor.json','descriptor.json')]}
        self.patches=[patch.object(module,'ROOT',self.root),patch.object(module,'SOURCE',self.source),
            patch.object(module,'BASE',self.base),patch.object(module,'expected',return_value=self.refs),
            patch.object(module,'metadata',return_value=dict(private=True,version=1)),
            patch.object(module,'indexed_files',return_value={k:v['bytes'] for k,v in self.refs.items()})]
        for p in self.patches:p.start()
        self.api=Mock();self.original=self.api.with_retry;self.tempdir=tempfile.tempdir
        self.api.dataset_create_new.side_effect=self.created
        self.api.dataset_download_file.side_effect=self.download

    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()

    def created(self,*args,**kwargs):
        self.assertFalse(kwargs['public']);self.assertTrue((self.base/'INTENT.json').exists())
        self.assertEqual(tempfile.tempdir,str((self.base/'temporary').resolve()))
        def create_dataset():pass
        self.api.with_retry(create_dataset);self.original.assert_called_with(create_dataset,max_retries=1)
        return Mock(to_dict=lambda:dict(status='Ok'))

    def download(self,ref,name,**kw):
        self.assertEqual(ref,module.REF+'/1')
        shutil.copyfile(self.base/'packet'/name,Path(kw['path'])/name)

    def test_one_create_and_retained_full_readback(self):
        module.create(self.api)
        self.assertIs(self.api.with_retry,self.original);self.assertEqual(tempfile.tempdir,self.tempdir)
        with self.assertRaises(FileExistsError):module.create(self.api)
        result=module.reconcile(self.api)
        self.assertEqual(result,module.reconcile(self.api));self.assertEqual(self.api.dataset_download_file.call_count,2)
        self.assertEqual(self.api.dataset_create_new.call_count,1)

    def test_unknown_create_cannot_replay(self):
        self.api.dataset_create_new.side_effect=TimeoutError()
        with self.assertRaises(TimeoutError):module.create(self.api)
        with self.assertRaises(FileExistsError):module.create(self.api)
        self.assertEqual(module.read(self.base/'CREATE_ERROR.json')['status'],'UNKNOWN_RECONCILE_ONLY')
        self.assertIs(self.api.with_retry,self.original);self.assertEqual(tempfile.tempdir,self.tempdir)

    def test_pending_index_and_low_disk_never_download(self):
        module.create(self.api)
        with patch.object(module,'indexed_files',return_value={}):
            self.assertEqual(module.reconcile(self.api)['status'],'INDEX_PENDING_NO_GPU')
        with patch.object(module.shutil,'disk_usage',return_value=Mock(free=0)):
            with self.assertRaises(ValueError):module.reconcile(self.api)
        self.api.dataset_download_file.assert_not_called()

    def test_changed_source_and_download_rejected(self):
        (self.source/'descriptor.json').write_bytes(b'changed')
        with self.assertRaises(ValueError):module.create(self.api)
        self.api.dataset_create_new.assert_not_called()

    def test_changed_provider_bytes_rejected(self):
        module.create(self.api)
        self.api.dataset_download_file.side_effect=lambda ref,name,**kw:(Path(kw['path'])/name).write_bytes(b'bad')
        with self.assertRaises(ValueError):module.reconcile(self.api)
        self.assertFalse((self.base/'READBACK.json').exists())

    def test_privacy_change_rejected_after_readback(self):
        module.create(self.api)
        with patch.object(module,'metadata',side_effect=[dict(private=True,version=1),dict(private=False,version=1)]):
            with self.assertRaises(ValueError):module.reconcile(self.api)
        self.assertFalse((self.base/'READBACK.json').exists())

    def test_zip_full_member_readback_without_extraction(self):
        module.create(self.api)
        def download(ref,name,**kw):
            with zipfile.ZipFile(Path(kw['path'])/(name+'.zip'),'w',compression=zipfile.ZIP_DEFLATED) as archive:
                archive.write(self.base/'packet'/name,name)
        self.api.dataset_download_file.side_effect=download
        result=module.reconcile(self.api)
        self.assertEqual(result,module.reconcile(self.api))
        directory=self.root/result['readback']
        self.assertFalse((directory/module.NAME).exists())
        self.assertEqual(result['containers'][module.NAME]['kind'],'zip')
        self.assertEqual(self.api.dataset_download_file.call_count,2)

    def test_zip_wrong_member_bytes_rejected(self):
        module.create(self.api)
        def download(ref,name,**kw):
            with zipfile.ZipFile(Path(kw['path'])/(name+'.zip'),'w') as archive:
                archive.writestr(name,b'x'*self.refs[name]['bytes'])
        self.api.dataset_download_file.side_effect=download
        with self.assertRaises(ValueError):module.reconcile(self.api)
        self.assertFalse((self.base/'READBACK.json').exists())


if __name__=='__main__':unittest.main()
