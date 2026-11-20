import hashlib
from pathlib import Path
import tempfile
import unittest
import json
import sys
import importlib.util
from unittest.mock import patch
from . import alias_readback as module

REPORT=Path(__file__).resolve().parents[3]/'reports/can_kaggle_20261026/continuation014'


class AliasTests(unittest.TestCase):
    def test_engineering_config_has_exact_single_path_change(self):
        from .prepare_alias_stage import SOURCE, revised_config, MOUNT
        original=json.loads((SOURCE/'CONFIG.json').read_text())
        revised=revised_config(original)
        key='/usr/lib/x86_64-linux-gnu/'+module.ORIGINAL
        self.assertEqual(revised['external_library_paths'][key],MOUNT+'/'+module.REMOTE)
        revised['external_library_paths'][key]=original['external_library_paths'][key]
        self.assertEqual(revised,original)

    def test_generated_worker_accepts_only_pinned_local_config(self):
        stage=Path(__file__).parent/'alias_stage'
        before=list(sys.path)
        try:
            sys.path.insert(0,str(stage))
            spec=importlib.util.spec_from_file_location('can_alias_worker_fixture',stage/'worker.py')
            worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
            self.assertEqual(worker.mounted(stage/'CONFIG.json'),(stage/'CONFIG.json').resolve())
            with patch.object(worker,'sha',return_value='0'*64):
                with self.assertRaises(ValueError): worker.mounted(stage/'CONFIG.json')
            with self.assertRaises(ValueError): worker.mounted(stage/'unknown.json')
        finally: sys.path[:]=before

    def expected(self):
        return {module.ORIGINAL:dict(bytes=4,sha256=hashlib.sha256(b'good').hexdigest()),
            'unchanged.bin':dict(bytes=4,sha256=hashlib.sha256(b'good').hexdigest())}

    def test_collision_rejected(self):
        rows=self.expected(); rows[module.REMOTE]=rows[module.ORIGINAL]
        with self.assertRaises(ValueError): module.transport_map(rows)

    def test_unexpected_name_rejected(self):
        with self.assertRaises(ValueError):
            module.verify_index({'libstdc_.so.6.0.33':4,'unchanged.bin':4},self.expected())

    def test_exact_alias_hash_and_partial_no_overwrite(self):
        for corrupt in (False,True):
            with tempfile.TemporaryDirectory(dir=REPORT) as folder:
                destination=Path(folder)/'readback'
                class API:
                    def dataset_download_file(self,ref,name,**kwargs):
                        (Path(kwargs['path'])/name).write_bytes(b'evil' if corrupt else b'good')
                kwargs=dict(describe=lambda api,ref:dict(private=True,version=1),
                    index=lambda api,ref:{module.REMOTE:4,'unchanged.bin':4})
                if corrupt:
                    with self.assertRaises(ValueError): module.download(API(),self.expected(),destination,**kwargs)
                    self.assertFalse((destination/'READBACK_ALIAS014.json').exists())
                    self.assertFalse((destination/'00'/module.ORIGINAL).exists())
                else:
                    receipt=module.download(API(),self.expected(),destination,**kwargs)
                    self.assertEqual((destination/'00'/module.ORIGINAL).read_bytes(),b'good')
                    self.assertEqual(len(receipt['files']),2)
                with self.assertRaises(FileExistsError): module.download(API(),self.expected(),destination,**kwargs)


if __name__=='__main__': unittest.main()
