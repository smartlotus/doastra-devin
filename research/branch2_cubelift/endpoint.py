"""Isolate the existing evaluator's task endpoint without changing old callers.

The evaluator code object, checkpoint payload, TrainSpec, normalization, goal
construction and action execution are reused. Only its TaskSpec constructor in
a private function namespace changes task to cube_lift. No module global or
checkpoint is edited. The new identity explicitly binds this adapter.
"""
from dataclasses import replace
import hashlib
from pathlib import Path
import types


def build_evaluator(base_module, *, binding, preflight=None, should_stop=None):
    source = base_module.evaluate
    original_task_spec = base_module.TaskSpec
    original_identity = base_module.identity

    def lift_spec(**values):
        if values.get('task') != 'cube_place':
            raise ValueError('B2 endpoint is restricted to the registered original CubePlace checkpoints')
        parent = original_task_spec(**values)
        if parent.control_hz != 10 or parent.max_delta != .008 or parent.max_steps != 240:
            raise ValueError('B2 cannot change the registered action/frequency/budget contract')
        return replace(parent, task='cube_lift')

    def identity(spec, render):
        if spec.task != 'cube_lift':
            raise ValueError('B2 task endpoint drift')
        ident = original_identity(spec, render)
        ident['b2_endpoint'] = {'parent_task': 'cube_place', 'endpoint_task': 'cube_lift',
                                'changed_field_only': 'TaskSpec.task',
                                'checkpoint_and_goal_input': 'unchanged', **binding}
        return ident

    namespace = dict(source.__globals__)
    namespace.update(TaskSpec=lift_spec, identity=identity)
    if preflight is not None:
        namespace['preflight'] = preflight
    if should_stop is not None:
        namespace['should_stop'] = should_stop
    derived = types.FunctionType(source.__code__, namespace, source.__name__, source.__defaults__, source.__closure__)
    derived.__kwdefaults__ = dict(source.__kwdefaults__ or {})
    derived.__annotations__ = dict(source.__annotations__)
    return derived


def binding():
    path = Path(__file__).resolve()
    return {'adapter_path': 'research/branch2_cubelift/endpoint.py',
            'adapter_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'implementation': 'same evaluate code object with private endpoint constructor; original module globals untouched'}
