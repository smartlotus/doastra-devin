"""Exercise encoder accounting and same-history checks without neural computation."""
from contextlib import nullcontext
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[4]


class RuntimeTests(unittest.TestCase):
    def fixture(self, folder, *, fail_at=None, varying=False):
        folder = Path(folder)
        output = folder/'output'
        output.mkdir()
        calls = []
        limits = dict(controls=0, physics_steps=0, resets=0, restores=0, teacher_queries=0,
                      teacher_nfe=0, fte_queries=0, optimizer_updates=0, encoder_calls=1524)
        pins = {}
        for name in ('AB_B_BOTTLENECK_INPUT.json', 'model.safetensors', 'features.json'):
            path = folder/name
            path.write_bytes(b'{}')
            pins[name] = path
        archive = folder/'recovery.tar'
        inventory = []
        with tarfile.open(archive, 'w') as tar:
            for index in range(4):
                body = bytes([index])
                name = f'root{index}_RECOVERED.npz'
                info = tarfile.TarInfo(name)
                info.size = 1
                tar.addfile(info, io.BytesIO(body))
                inventory.append(dict(path=name, bytes=1, sha256=__import__('hashlib').sha256(body).hexdigest()))
        proof = lambda p: dict(bytes=p.stat().st_size, sha256=__import__('hashlib').sha256(p.read_bytes()).hexdigest())
        def write(path, value):
            with path.open('x', encoding='utf-8') as f:
                json.dump(value, f)
        def require(condition, message):
            if not condition:
                raise ValueError(message)
        base = ModuleType('cache_runtime_base')
        base.notebook_main = lambda *_: None
        base.proof, base.require, base.write = proof, require, write
        worker = importlib.util.spec_from_file_location('cache_runtime_fixture', HERE/'runtime.py')
        runtime = importlib.util.module_from_spec(worker)
        with patch.dict(sys.modules, cache_runtime_base=base, resource=SimpleNamespace(
                RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=0))):
            worker.loader.exec_module(runtime)
        runtime.find = lambda name, pin: pins[name]
        encoder = SimpleNamespace(state_dict=lambda: {})
        reference = SimpleNamespace(model=SimpleNamespace(rgb_encoder=encoder), pre=None, features=None, device='cpu')
        class Tensor:
            def __getitem__(self, _):
                return self
            def detach(self):
                return self
            def cpu(self):
                return self
            def numpy(self):
                return np.full(266, len(calls) if varying else 1., dtype=np.float32)
        def condition(*_):
            # The reservation must be durable before the call.
            ledger = json.loads((output/'ENCODER_LEDGER.json').read_bytes())
            self.assertEqual(ledger['attempted'], len(calls)+1)
            self.assertFalse(ledger['pending']['returned'])
            calls.append(len(calls)+1)
            if len(calls) == fail_at:
                raise RuntimeError('synthetic failed encoder')
            return Tensor()
        def extract(spec, historical, members, encode, destination, guard):
            self.assertEqual(destination.name, 'CONDITION_CACHE.npz')
            self.assertEqual(len(members), 4)
            for i in range(1522):
                encode([i])
            return dict(status='COMPLETE', total_windows=1522, encoder_calls=1522)
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False),
            set_num_threads=lambda _: None, use_deterministic_algorithms=lambda _: None,
            backends=SimpleNamespace(mkldnn=SimpleNamespace(enabled=False)), inference_mode=nullcontext, __version__='synthetic')
        native = SimpleNamespace(FTE6=lambda *_args, **_kw: reference,
                                 _conditioning=condition, encoder_tensor_digest=lambda _: 'expected')
        spec = dict(contract_id='synthetic', teacher_files={'model.safetensors': {}}, head_files={'features.json': {}},
            encoder_tensor_sha256='expected', historical_manifest_pin={}, historical_manifest={}, limits=limits,
            recovery_source=dict(archive={**proof(archive), 'members': inventory}))
        # Keep numerical work mocked while exercising every counter transition.
        with patch.dict(sys.modules, torch=torch, **{'ab_b.native_policy': native,
                                                   'ab_b.coverage_extract': SimpleNamespace(extract=extract)}), \
                patch.object(runtime.os, 'fsync', lambda *_: None), patch.object(runtime.np if hasattr(runtime, 'np') else np, '__version__', '2.2.6'):
            try:
                runtime.child(spec, folder, archive, output, time.monotonic()+100)
            except Exception as error:
                failure = error
            else:
                failure = None
        ledger = json.loads((output/'ENCODER_LEDGER.json').read_bytes())
        return failure, ledger, output

    def test_all1524_calls_and1522_unique_rows_commit_once(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix='cache-ledger-test-') as folder:
            failure, ledger, output = self.fixture(folder)
            self.assertIsNone(failure)
            self.assertEqual((ledger['attempted'], ledger['returned'], ledger['validated']), (1524, 1524, 1524))
            self.assertEqual((ledger['unique_histories'], ledger['determinism_repeats']), (1522, 2))
            self.assertTrue(ledger['complete'])
            self.assertTrue((output/'CACHE_RECEIPT.json').is_file())
            self.assertTrue((output/'RECOVERY_RESULT.json').is_file())

    def test_failed_forward_retains_unreturned_reservation(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix='cache-ledger-test-') as folder:
            failure, ledger, output = self.fixture(folder, fail_at=5)
            self.assertIsInstance(failure, RuntimeError)
            self.assertEqual((ledger['attempted'], ledger['returned'], ledger['validated']), (5, 4, 4))
            self.assertFalse(ledger['pending']['returned'])
            self.assertFalse((output/'RECOVERY_RESULT.json').exists())

    def test_same_history_variation_rejects_cache(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH, prefix='cache-ledger-test-') as folder:
            failure, ledger, output = self.fixture(folder, varying=True)
            self.assertIsInstance(failure, ValueError)
            self.assertEqual((ledger['attempted'], ledger['returned'], ledger['validated']), (2, 2, 2))
            self.assertFalse((output/'CONDITION_CACHE.npz').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
