import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
import uuid
from . import prepare,sandbox

class Bootstrap(unittest.TestCase):
    def setUp(self):
        self.home=sandbox.REPORT/('test-'+uuid.uuid4().hex);self.home.mkdir(parents=True)

    def test_exact_bootstrap_patch_and_scientific_tail(self):prepare.validate()

    def test_notebook_first_cell_creates_absent_temp_before_worker(self):
        self.assertFalse((self.home/'temp').exists())
        self.assertEqual(len(sandbox.outer(self.home)),1)

    def layout(self,bad=None):
        inputs=self.home/'input/cpu';inputs.mkdir(parents=True)
        original=prepare.ROOT/'.runtime/act_eval_suffix_kaggle_20261026/provider_cpu001/layout_revision001/readback'
        proof=json.loads(prepare.READBACK.read_bytes())
        for name in proof['files']:
            target=inputs/name;target.parent.mkdir(parents=True,exist_ok=True)
            if bad=='missing' and name.startswith('packages/'):continue
            if bad=='corrupt' and name.startswith('packages/'):
                target.write_bytes(b'wrong');continue
            os.link(original/name,target)
        if bad=='duplicate':
            other=self.home/'input/duplicate';other.mkdir()
            os.link(original/'python3.13_amd64.changes',other/'python3.13_amd64.changes')
        scope={'Path':Path,'hashlib':hashlib,'json':json,'root':self.home}
        exec(sandbox.mapped(prepare.layout_source(),self.home),scope)
        self.assertEqual(scope['assets'],inputs)

    def test_real_five_files_accept(self):self.layout()
    def test_missing_rejected(self):
        with self.assertRaises(AssertionError):self.layout('missing')
    def test_corrupt_rejected(self):
        with self.assertRaises(AssertionError):self.layout('corrupt')
    def test_duplicate_rejected(self):
        with self.assertRaises(AssertionError):self.layout('duplicate')

    def test_nbformat_and_real_papermill_kernel_selection(self):
        sys.path.insert(0,str(sandbox.REPORT.parent/'revision003/validation_deps'))
        import nbformat
        from papermill.engines import papermill_engines
        nb=nbformat.read(prepare.HERE/'notebook.ipynb',as_version=4);nbformat.validate(nb)
        self.assertEqual(papermill_engines.nb_kernel_name(None,nb,None),'python3')

    def test_original_single_save_values_only_source_and_identity_differ(self):
        from research.b1_remaining_kaggle_20261025.paired_evaluation001.cpu_dispatch001.dispatch import request_values
        old=request_values();new=prepare.request_values('lotus30/b1-cpu004-fixture','B1 CPU004 fixture')
        self.assertEqual({k:v for k,v in old.items() if k not in ('text','slug','new_title')},
                         {k:v for k,v in new.items() if k not in ('text','slug','new_title')})

if __name__=='__main__':unittest.main()
