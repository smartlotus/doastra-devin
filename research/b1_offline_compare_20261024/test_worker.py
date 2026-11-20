"""No CUDA/model execution: check exclusive intent at the real worker entry."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from .worker import run
from .test_compare import ROOT,INPUT


class WorkerTests(unittest.TestCase):
    def test_unavailable_cuda_records_intent_and_prevents_repeat(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as tmp:
            output=Path(tmp)/'candidate'
            torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))
            with patch.dict('sys.modules',torch=torch),patch(
                    'research.b1_offline_compare_20261024.worker.FreshStudent') as student:
                with self.assertRaisesRegex(RuntimeError,'CUDA_UNAVAILABLE'):run(INPUT,output,None)
                self.assertTrue(output.with_name('candidate.INTENT.json').is_file())
                self.assertFalse(output.exists())
                with self.assertRaises(FileExistsError):run(INPUT,output,None)
                student.assert_not_called()
