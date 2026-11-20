import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
from .prepare import ROOT,stage_overlay

class ClosureTests(unittest.TestCase):
    def test_clean_interpreter_imports_overlay_only(self):
        base=ROOT/'reports/act_eval_suffix_kaggle_20261026/prospective_mainline001/fixtures'
        base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            overlay=stage_overlay(Path(tmp))
            code="import sys;sys.path.insert(0,sys.argv[1]);from research.act_eval_suffix_kaggle_20261026.prospective_mainline001 import runtime,owned;assert runtime.__file__.startswith(sys.argv[1]);assert owned.close_child.__code__.co_filename.startswith(sys.argv[1]);print('ISOLATED_OVERLAY_IMPORT_PASS')"
            result=subprocess.run([sys.executable,'-I','-B','-c',code,str(overlay)],cwd=tmp,capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('ISOLATED_OVERLAY_IMPORT_PASS',result.stdout)

if __name__=='__main__':unittest.main()
