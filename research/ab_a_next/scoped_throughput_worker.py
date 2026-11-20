"""Measure a prospective engineering root with the full native horizon."""

from contextlib import contextmanager
from pathlib import Path
import sys
import time

from qualification_process import publish, require, sha
from native_qualification_worker import external_stop


@contextmanager
def timed_operations(native, journal, totals):
    def measure(name, operation):
        def call(*args, **kwargs):
            started = time.perf_counter()
            returned = False
            try:
                result = operation(*args, **kwargs)
                returned = True
                return result
            finally:
                elapsed = time.perf_counter()-started
                row = totals.setdefault(name, dict(attempts=0, returned=0, seconds=0., max_seconds=0.))
                row['attempts'] += 1
                row['returned'] += returned
                row['seconds'] += elapsed
                row['max_seconds'] = max(row['max_seconds'], elapsed)
                journal.write(dict(kind=name, elapsed_seconds=elapsed, returned=returned))
        return call

    originals = {name: getattr(native, name) for name in ('query', 'step', 'restore_cut_state', 'save_cut')}
    for name, original in originals.items():
        setattr(native, name, measure(name, original))
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(native, name, original)


def run_heads(spec, evidence, native, environment, codec, mj, policy_factory, prepare_history, success, ambient, *, budget=None):
    from ab_a.a04_pair_data import CutSlot, FEATURE_FIELDS
    from native_branch_adapter import Context, run_branch
    from native_checkpoint import make_checkpoint

    if budget is None:
        budget = native.PairBudget(evidence, spec, resume=False)
    recorded = []
    root = spec['engineering_root']
    for order, head in enumerate(spec['head_order']):
        if external_stop(spec, evidence):
            break
        head_dir = evidence/f'head_{head}'
        head_dir.mkdir()
        started = time.perf_counter()
        policy = policy_factory(head)
        model_load_seconds = time.perf_counter()-started
        env = environment(spec['scene'], max_steps=1000)
        original_reset = env.reset

        def checked_reset(*args, **kwargs):
            value = original_reset(*args, **kwargs)
            digest = native.physical_reset_sha(env)
            publish(head_dir/'ROOT_WITNESS.json', dict(native_vector_sha256=digest, expected=root['native_vector_sha256'],
                                                        reset_seed=root['reset_seed'], head=head))
            require(digest == root['native_vector_sha256'], 'GPU root differs from the accepted CPU reset')
            return value

        env.reset = checked_reset
        timing = native.Journal(head_dir/'TIMING.jsonl.gz')
        totals = {}
        try:
            from OpenGL.GL import GL_RENDERER, GL_VENDOR, glGetString
            env.renderer._gl_context.make_current()
            vendor, renderer = ((glGetString(name) or b'').decode() for name in (GL_VENDOR, GL_RENDERER))
            require('NVIDIA' in vendor, 'Qualified NVIDIA EGL vendor unavailable')
            publish(head_dir/'RENDERER.json', dict(vendor=vendor, renderer=renderer))
            root_spec = dict(root_id=root['id'], reset_seed=root['reset_seed'], condition='home',
                             target_offset_xy_m=[0., 0.], head=head, policy_seed=spec['policy_seeds'][str(head)])
            cut_control = spec.get('cut_control',121)
            slot = CutSlot(f"{root['id']}-h{head}-t{cut_control:03d}", root['id'], order, cut_control, head, f'fte-{head}')
            saved, missing = {}, {}
            if env.max_steps != 1000:
                raise ValueError('Frozen full native horizon required')
            with timed_operations(native, timing, totals):
                started = time.perf_counter()
                native.capture_root(spec, head_dir, budget, env, mj, codec, root_spec, (slot,), policy,
                                    spec['head_pins'][f'head_{head}.safetensors']['sha256'], prepare_history,
                                    success, saved, missing)
                parent_seconds = time.perf_counter()-started
                result = dict(head=head, load_seconds=model_load_seconds, parent_seconds=parent_seconds,
                              cut_status='ELIGIBLE' if saved else missing[slot.cut_id], branches=[])
                for arm in spec['arm_order'] if saved else ():
                    if external_stop(spec, evidence):
                        break
                    context = Context(env=env, mj=mj, codec=codec, policy=policy, prepare_history=prepare_history,
                        success=success, stop_requested=lambda _: external_stop(spec, evidence),
                        checkpoint=make_checkpoint(head_dir/f'checkpoint_{arm}', max_bytes=16*1024**2),
                        ambient_rng_getter=ambient, native_module=native, feature_fields=FEATURE_FIELDS)
                    terminal = run_branch(spec, head_dir, budget, saved[slot.cut_id], arm, context)
                    result['branches'].append(terminal)
                    if terminal['status'] in ('TECHNICAL_UNKNOWN', 'PAUSED'):
                        break
            result['timed_operations'] = totals
            publish(head_dir/'HEAD_RESULT.json', result)
            recorded.append(result)
            if any(branch['status'] in ('TECHNICAL_UNKNOWN', 'PAUSED') for branch in result['branches']):
                break
        finally:
            timing.close()
            env.close()
    return dict(heads=recorded, counts=budget.counts.copy(), pending=budget.value['pending'])


def execute(payload, process_directory, *, runner=run_heads):
    import os
    import mujoco
    import numpy as np
    import torch
    from _shared import native_state as codec
    from _shared.native_policy import FTE6
    from _shared.serving import prepare_history
    from ab_a import a04_native_pairs as native
    from ab_a.a03_baseline_qualification import ambient, renderer_environment

    spec = payload['spec']
    evidence = Path(payload['evidence'])
    require(spec['mode'] in ('SCOPED_A2_THROUGHPUT_ENGINEERING','SCOPED_A2_PILOT') and not external_stop(spec, evidence),
            'Exact engineering workload or open STOP scope required')
    require(np.__version__ == '2.2.6' and mujoco.__version__ == '3.3.7' and os.environ.get('MUJOCO_GL') == 'egl'
            and sha(Path(mujoco.__file__).parent/'libmujoco.so.3.3.7') == spec['runtime']['mujoco_library_sha256']
            and sha(Path(spec['env_source'])/'env_gym_ee.py') == spec['runtime']['native_paths']['env']['sha256']
            and torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0), 'Pinned T4 native runtime differs')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    publish(Path(process_directory)/'ACCELERATOR.json', dict(name=torch.cuda.get_device_name(0),
            torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__, mujoco=mujoco.__version__))
    sys.path.insert(0, spec['env_source'])
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    def make_policy(head):
        return FTE6(spec['processors'], spec['heads'], spec['processor_pins'], spec['head_pins'], head, 'cuda:0')

    def success(env):
        return check_xy_pose_match(env.model, env.data, 'T_sign_anchor', 'T_block_anchor',
                                   pos_tol=.015, yaw_tol_deg=5)[0]

    environment = renderer_environment(PushT, mujoco, spec['render_settings'])
    return runner(spec, evidence, native, environment, codec, mujoco, make_policy, prepare_history, success, ambient)
