import tempfile
from pathlib import Path
import unittest
from .assemble import assemble, ROOT, MODELS


class IncompleteDeploymentTests(unittest.TestCase):
    def test_missing_fourth_model_never_creates_deployment(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as directory:
            target=Path(directory)/'deployment'
            with self.assertRaisesRegex(ValueError,'Four actual final'):
                assemble(target,{m:directory for m in MODELS[:3]})
            self.assertFalse(target.exists())

    def test_four_names_without_actual_metadata_still_refused(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as directory:
            target=Path(directory)/'deployment'
            with self.assertRaises(FileNotFoundError):
                assemble(target,{m:str(Path(directory)/m) for m in MODELS})
            self.assertFalse(target.exists())
