import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from .controller import bind


class BindingTests(unittest.TestCase):
    def test_exact_dispatch_keeps_absolute_budget(self):
        with tempfile.TemporaryDirectory(dir='.runtime') as d:
            base = Path(d).resolve()
            raw = json.dumps(dict(stop_new_native_epoch=100., sync_deadline_epoch=140.)).encode()
            (base/'NATIVE_CONTRACT.json').write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            (base/'DISPATCH_RESERVED.json').write_text(json.dumps(dict(
                contract_sha256=digest, deadline_epoch=95., replay=False)))
            with patch('research.can_kaggle_20261026.lifecycle023.lifecycle.run_lifecycle') as run:
                callback = bind(base=base, api=object(), drive=SimpleNamespace(parent_id='can'),
                                exit_deadline_epoch=105., archive=base/'raw.tar')
                args = dict(argv=['/python'], base=base, env={}, deadline_epoch=95.,
                            no_progress_seconds=605, collect_and_finalize=True)
                callback(**args)
                self.assertEqual(run.call_args.kwargs['deadline_epoch'], 95.)
                self.assertEqual(run.call_args.kwargs['exit_deadline_epoch'], 105.)
                self.assertEqual(run.call_args.kwargs['finalize_deadline_epoch'], 140.)
                (base/'NATIVE_CONTRACT.json').write_bytes(raw+b' ')
                with self.assertRaises(ValueError): callback(**args)
                self.assertEqual(run.call_count, 1)

    def test_exit_cannot_extend_sync_budget(self):
        with tempfile.TemporaryDirectory(dir='.runtime') as d:
            base=Path(d)
            (base/'NATIVE_CONTRACT.json').write_text(json.dumps(dict(
                stop_new_native_epoch=100., sync_deadline_epoch=140.)))
            with self.assertRaises(ValueError):
                bind(base=base,api=None,drive=None,exit_deadline_epoch=140.,archive=base/'raw.tar')


if __name__ == '__main__': unittest.main()
