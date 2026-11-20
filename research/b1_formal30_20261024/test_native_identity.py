"""Provenance regression tests; no neural/native calls or scientific roots."""
import json
from pathlib import Path
import tempfile
import unittest
from .native_audit import require_model_identity
from .native_worker import require_checkpoint_source


class IdentityTests(unittest.TestCase):
    def test_scope_cannot_relabel_verified_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime') as folder:
            path=Path(folder)
            (path/'TRAINING_CONTRACT.json').write_text(json.dumps({'checkpoint_sha256':'actual'}))
            require_checkpoint_source(path,{'checkpoint_sha256':'actual'})
            with self.assertRaisesRegex(ValueError,'recovery checkpoint'):
                require_checkpoint_source(path,{'checkpoint_sha256':'another'})

    def test_episode_cannot_relabel_model_stats_or_capsule(self):
        scope=dict(checkpoint_sha256='capsule',model_sha256='weights',stats_sha256='stats')
        row=dict(scope,engineering_checkpoint=False)
        require_model_identity(row,scope)
        for key in scope:
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'provenance'):
                require_model_identity(dict(row,**{key:'other'}),scope)
        for value in (True,None,0):
            with self.subTest(engineering=value),self.assertRaisesRegex(ValueError,'Formal'):
                require_model_identity(dict(row,engineering_checkpoint=value),scope)


if __name__=='__main__':unittest.main()
