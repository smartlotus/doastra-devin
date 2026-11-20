"""Tests of the adapter seam; native equivalence is a separate qualification."""
import importlib.util
from pathlib import Path
import types
import unittest

from research.branch2_cubelift.endpoint import build_evaluator

ROOT = Path(__file__).resolve().parents[2]
specfile = ROOT / 'extensions/manipulation_lab/src/manipulation_lab/specs.py'
loader = importlib.util.spec_from_file_location('b2_test_specs', specfile)
specs = importlib.util.module_from_spec(loader)
import sys
sys.modules[loader.name] = specs
loader.loader.exec_module(specs)


class Endpoint(unittest.TestCase):
    def setUp(self):
        # The fake evaluator covers the exact constructor/identity seam without
        # loading torch, MuJoCo, datasets or a checkpoint.
        namespace = {'TaskSpec': specs.TaskSpec, 'identity': lambda spec, render: {'spec': spec.to_dict(), 'render': render}}
        exec('def evaluate(values, goal, action, *, render=True):\n spec=TaskSpec(**values)\n return spec,goal,action,identity(spec,render)\n', namespace)
        self.base = types.SimpleNamespace(TaskSpec=specs.TaskSpec, identity=namespace['identity'], evaluate=namespace['evaluate'])

    def test_same_code_original_namespace_unchanged(self):
        derived = build_evaluator(self.base, binding={'version': 'test'})
        original = self.base.evaluate
        self.assertIs(derived.__code__, original.__code__)
        goal, action = object(), object()
        new, g, a, ident = derived(specs.TaskSpec().to_dict(), goal, action)
        old, _, _, _ = original(specs.TaskSpec().to_dict(), goal, action)
        self.assertEqual(old.task, 'cube_place')
        self.assertEqual(new.task, 'cube_lift')
        self.assertEqual({k: v for k, v in old.to_dict().items() if k != 'task'},
                         {k: v for k, v in new.to_dict().items() if k != 'task'})
        self.assertIs(g, goal)
        self.assertIs(a, action)
        self.assertEqual(ident['b2_endpoint']['changed_field_only'], 'TaskSpec.task')
        self.assertIs(original.__globals__['TaskSpec'], specs.TaskSpec)

    def test_other_task_and_changed_control_contract_rejected(self):
        derived = build_evaluator(self.base, binding={})
        for values in (specs.TaskSpec(task='cube_lift').to_dict(), specs.TaskSpec(max_steps=200).to_dict(),
                       specs.TaskSpec(max_delta=.004).to_dict()):
            with self.assertRaises(ValueError):
                derived(values, None, None)


if __name__ == '__main__':
    unittest.main()
