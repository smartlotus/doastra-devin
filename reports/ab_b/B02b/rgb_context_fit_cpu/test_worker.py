"""Synthetic qualification of full AdamW/sampler restoration."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from head import CachedActionHead
from worker import train


def same(left, right):
    if torch.is_tensor(left):
        return torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right


class WorkerTests(unittest.TestCase):
    def test_mid_epoch_full_resume_matches_continuous(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(19)
        x = torch.from_numpy(rng.normal(size=(37, 278)).astype('float32'))
        y = torch.from_numpy(rng.uniform(.1, .3, size=(37, 6, 2)).astype('float32'))
        indices = np.arange(37)
        minimum, span = [.05, -.2], [.4, .4]
        binding = dict(role='synthetic-restoration-only', total_updates=6)
        continuous, resumed = (CachedActionHead(minimum, span, 17, context=True) for _ in range(2))
        ledger = lambda: dict(counts=dict(optimizer_updates=0), presentations=0, pending=None)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            a, b, c = (root / name for name in ('continuous', 'paused', 'resumed'))
            for p in (a, b, c):
                p.mkdir()
            first_ledger, second_ledger = ledger(), ledger()
            first = train(continuous, x, y, indices, 77, binding, a, 'synthetic', lambda: None,
                          first_ledger, total=6)
            calls = 0
            def stop_before_four():
                nonlocal calls
                calls += 1
                if calls == 4:
                    raise InterruptedError('synthetic safe-boundary stop')
            with self.assertRaises(InterruptedError):
                train(resumed, x, y, indices, 77, binding, b, 'synthetic', stop_before_four,
                      second_ledger, total=6)
            checkpoint = b / 'synthetic_CURRENT.pt'
            paused = torch.load(checkpoint, map_location='cpu', weights_only=False)
            self.assertEqual((paused['step'], paused['presentations'], paused['cursor']), (3, 48, 16))
            self.assertIsNone(second_ledger['pending'])
            final = train(resumed, x, y, indices, 77, binding, c, 'synthetic', lambda: None,
                          second_ledger, total=6, resume=checkpoint)
            left = torch.load(a / first['checkpoint']['path'], map_location='cpu', weights_only=False)
            right = torch.load(c / final['checkpoint']['path'], map_location='cpu', weights_only=False)
            self.assertTrue(same(left, right))
            self.assertEqual(first_ledger, second_ledger)
            self.assertEqual(first['sampler_batches_sha256'], final['sampler_batches_sha256'])
            with self.assertRaisesRegex(ValueError, 'cumulative ledger'):
                train(resumed, x, y, indices, 77, binding, c, 'invalid_ledger',
                      lambda: None, ledger(), total=6, resume=checkpoint)
            with self.assertRaisesRegex(ValueError, 'binding'):
                train(resumed, x, y, indices, 77, dict(binding, total_updates=7), c, 'invalid',
                      lambda: None, ledger(), total=6, resume=checkpoint)


if __name__ == '__main__':
    unittest.main()
