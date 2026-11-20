"""Bounded synthetic engineering checks; no real caches or optimizer updates."""
import ast
from pathlib import Path
import random
import unittest

import numpy as np
import torch
from torch import nn

from head import CachedActionHead, make_head


def original_factory():
    source = Path(__file__).resolve().parents[4] / "research/ab_b/bottleneck_model.py"
    function = next(node for node in ast.parse(source.read_text(encoding="utf-8")).body
                    if isinstance(node, ast.FunctionDef) and node.name == "make_head")
    namespace = {"nn": nn, "torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["make_head"]


def inputs(batch):
    base = torch.linspace(-1.5, 1.5, batch * 266).reshape(batch, 266)
    context = torch.linspace(0.05, 1, batch * 12).reshape(batch, 12)
    return base, torch.cat((base, context), dim=1)


class HeadTests(unittest.TestCase):
    def test_exact_initial_parity_and_all_original_parameters(self):
        original = original_factory()
        for seed in (0, 17):
            old = original(256, seed)
            snapshot = {key: value.clone() for key, value in old.state_dict().items()}
            baseline = CachedActionHead([-0.3, -0.2], [0.6, 0.7], seed)
            augmented = CachedActionHead([-0.3, -0.2], [0.6, 0.7], seed, context=True,
                                         base_head=old)
            for model in (baseline, augmented):
                self.assertEqual(snapshot.keys(), model.base.state_dict().keys())
                for key, value in snapshot.items():
                    self.assertTrue(torch.equal(value, model.base.state_dict()[key]), key)
            self.assertEqual(torch.count_nonzero(augmented.context_projection.weight).item(), 0)
            self.assertIsNone(augmented.context_projection.bias)
            for batch in (1, 16, 64):
                x, extended = inputs(batch)
                expected = old(x).reshape(batch, 6, 2)
                self.assertTrue(torch.equal(expected, baseline(x)))
                self.assertTrue(torch.equal(expected, augmented(extended)))
                extended[:, 266:] *= -2
                self.assertTrue(torch.equal(expected, augmented(extended)))
            for key, value in old.state_dict().items():
                self.assertTrue(torch.equal(value, snapshot[key]), key)

    def test_context_gradient_influence_and_old_head_isolation(self):
        old = original_factory()(256, 17)
        before = {key: value.clone() for key, value in old.state_dict().items()}
        model = CachedActionHead([0, 0], [1, 1], 17, context=True, base_head=old)
        x, extended = inputs(16)
        initial = model(extended).detach().clone()
        model(extended).square().sum().backward()
        gradient = model.context_projection.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(torch.count_nonzero(gradient).item(), 0)
        with torch.no_grad():
            model.context_projection.weight[0, 0] = 0.5
        changed = model(extended)
        self.assertFalse(torch.equal(initial, changed))
        extended[:, 266:] = 0
        self.assertTrue(torch.equal(initial, model(extended)))
        self.assertTrue(torch.equal(initial, old(x).reshape(16, 6, 2)))
        for key, value in old.state_dict().items():
            self.assertTrue(torch.equal(before[key], value), key)
        self.assertTrue(all(parameter.grad is None for parameter in old.parameters()))
        for old_parameter, new_parameter in zip(old.parameters(), model.base.parameters()):
            self.assertNotEqual(old_parameter.data_ptr(), new_parameter.data_ptr())

    def test_normalization_and_physical_formula(self):
        minimum = torch.tensor([-0.3, 0.1])
        span = torch.tensor([0.6, 0.7])
        model = CachedActionHead(minimum, span, 0)
        x, _ = inputs(16)
        normalized = model(x)
        expected = (normalized + 1) / 2 * span + minimum
        self.assertTrue(torch.equal(model.physical_actions(x), expected))
        self.assertTrue(torch.equal(model.denormalize_actions(normalized), expected))
        torch.testing.assert_close(model.normalize_actions(expected), normalized, atol=2e-7, rtol=2e-6)
        extremes = torch.tensor([-1.0, 1.0]).expand(1, 6, 2)
        self.assertTrue(torch.equal(model.denormalize_actions(extremes),
                                    torch.stack((minimum[0], minimum[1] + span[1])).expand(1, 6, 2)))
        minimum.add_(100)
        span.mul_(0)
        self.assertTrue(torch.equal(model.physical_actions(x), expected))

    def test_reject_malformed_conditions_and_actions(self):
        for context, width in ((False, 266), (True, 278)):
            model = CachedActionHead([0, 0], [1, 1], 0, context=context)
            bad = [torch.zeros(2, size) for size in (265, 267, 277, 279, 278 if not context else 266)]
            bad += [torch.zeros(width), torch.zeros(0, width), torch.zeros(2, 1, width),
                    torch.zeros(2, width, dtype=torch.int64), torch.zeros(2, width, dtype=torch.float64)]
            for value in (float("nan"), float("inf")):
                tensor = torch.zeros(2, width)
                tensor[0, 0] = value
                bad.append(tensor)
            for value in bad:
                with self.assertRaises(ValueError):
                    model(value)
            for function in (model.normalize_actions, model.denormalize_actions):
                for value in (torch.zeros(2, 12), torch.zeros(0, 6, 2),
                              torch.full((2, 6, 2), float("nan")), torch.zeros(2, 6, 2).double()):
                    with self.assertRaises(ValueError):
                        function(value)

    def test_reject_invalid_normalization_and_architecture(self):
        for minimum, span in (([0], [1, 1]), ([0, 0], [1]), ([0, 0], [0, 1]),
                              ([0, 0], [-1, 1]), ([float("nan"), 0], [1, 1]),
                              ([0, 0], [1, float("inf")])):
            with self.assertRaises(ValueError):
                CachedActionHead(minimum, span, 0)
        with self.assertRaises(ValueError):
            CachedActionHead([0, 0], [1, 1], 0, base_head=make_head(384, 0))

    def test_no_global_rng_change(self):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state().clone()
        old = original_factory()(256, 17)
        for context in (False, True):
            for supplied in (None, old):
                model = CachedActionHead([0, 0], [1, 1], 17, context=context, base_head=supplied)
                x, extended = inputs(1)
                model(extended if context else x)
        self.assertEqual(random.getstate(), python_state)
        current = np.random.get_state()
        self.assertEqual(current[0], numpy_state[0])
        np.testing.assert_array_equal(current[1], numpy_state[1])
        self.assertEqual(current[2:], numpy_state[2:])
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
