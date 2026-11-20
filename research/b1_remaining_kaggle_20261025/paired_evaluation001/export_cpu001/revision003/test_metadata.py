import json
from pathlib import Path
import sys
import unittest
import warnings
from unittest.mock import patch
from . import prepare

REPORT=prepare.ROOT/'reports/b1_remaining_kaggle_20261025/paired_evaluation001/export_cpu001/revision003'
sys.path.insert(0,str(REPORT/'validation_deps'))
import nbformat
import papermill
from papermill.engines import papermill_engines


class Metadata(unittest.TestCase):
    def test_exact_source_ast_scope_input_identity(self):
        prepare.validate()

    def test_real_nbformat_and_papermill_selection(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            nb=nbformat.read(prepare.HERE/'notebook.ipynb',as_version=4)
            nbformat.validate(nb)
        self.assertEqual(papermill_engines.nb_kernel_name(None,nb,None),'python3')
        self.assertEqual(papermill_engines.nb_language(None,nb,None),'python')
        old=nbformat.from_dict(json.loads((prepare.OLD/'notebook.ipynb').read_bytes()))
        with self.assertRaisesRegex(ValueError,'No kernel name found'):
            papermill_engines.nb_kernel_name(None,old,None)

    def test_real_papermill_prepare_only_no_execution(self):
        with patch.object(papermill_engines,'execute_notebook_with_engine',side_effect=AssertionError('No code execution')):
            nb=papermill.execute_notebook(str(prepare.HERE/'notebook.ipynb'),
                str(REPORT/'PAPERMILL_PREPARE_ONLY.ipynb'),prepare_only=True,progress_bar=False)
        self.assertTrue(all(c.execution_count is None and c.outputs==[] for c in nb.cells if c.cell_type=='code'))

    def test_original_request_reused_with_new_source_identity(self):
        from research.b1_remaining_kaggle_20261025.paired_evaluation001.cpu_dispatch001.dispatch import request_values
        before=request_values();after=prepare.request_values('lotus30/b1-cpu-export-revision003-fixture','B1 CPU export revision003 fixture')
        self.assertEqual({k:v for k,v in before.items() if k not in ('slug','new_title','text')},
                         {k:v for k,v in after.items() if k not in ('slug','new_title','text')})
        self.assertEqual(after['text'].encode(),(prepare.HERE/'notebook.ipynb').read_bytes())
        with self.assertRaises(ValueError):prepare.request_values('lotus30/b1-final10000-cpu-inference-export001','old')

if __name__=='__main__':unittest.main()
