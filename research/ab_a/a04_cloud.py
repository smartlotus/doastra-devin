"""A04 cloud entry for native restore qualification or paired collection and fitting."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from a02_cloud_native import exact_file, write_json
from a02_cloud_runtime import setup
from a02_interface_cloud import archive_evidence, compact, read, stage_inputs, verify_modules
from a03_mechanism_cloud import guard


RESULT = 'AB_A_PAIR_RESULT.json'
RECEIPT = 'AB_A_PAIR_ARCHIVE_RECEIPT.json'
MAX_ARCHIVE_MEMBERS = 192


def qualify_restore(spec, evidence, env_cls, mj, codec, policies, prepare_history, success):
    from ab_a import a04_native_pairs as native
    from ab_a.interface import PlanSpec
    from ab_a.native_interface import array_sha, identity

    roots, slots, sources = native.validate_spec(spec)
    length = spec['qualification_controls']
    if len(roots) != 1 or len(slots) != 2 or type(length) is not int or not 7 <= length <= 24:
        raise ValueError('A04 qualification needs one training root and a bounded continuation')
    root, slot = roots[0], slots[0]
    policy = policies[root['head']]
    budget = native.PairBudget(evidence, spec)
    saved, missing, traces = {}, {}, []
    env = env_cls(spec['scene'], max_steps=native.NATIVE_HORIZON)
    try:
        native.capture_root(spec, evidence, budget, env, mj, codec, root, slots, policy,
                            sources[root['head']], prepare_history, success, saved, missing)
        cut, meta, _ = saved[slot.cut_id]
        for copy in (0, 1):
            label = f'qualification_copy{copy}'
            journal = native.Journal(evidence/f'{label}.jsonl.gz')
            trace = []
            try:
                current, rng = native.restore_cut_state(spec, budget, env, mj, codec, saved[slot.cut_id], label)
                journal.write(dict(kind='restore', cut_identity=asdict(cut)))
                plan = PlanSpec(**meta['queue']['old'])
                for index in range(length):
                    proposal = None
                    if index > 0 and (index-1) % native.CHUNK == 0:
                        plan = native.query(policy, current, slot.source_id, rng, budget, label,
                                            prepare_history, journal)
                        proposal = plan.actions
                    current, action, terminal = native.step(env, mj, codec, current, plan,
                        'branch_controls', budget, label, success, journal)
                    trace.append(dict(action=action.tolist(), proposal=proposal,
                        observation_sha256=current.observation_sha256,
                        integration_sha256=array_sha(codec.integration(env, mj)), terminal=terminal))
                    if terminal is not None:
                        raise ValueError('A04 restore qualification ended before the fixed prefix')
            finally:
                journal.close()
            traces.append(trace)
        if traces[0] != traces[1] or budget.value['pending'] is not None:
            raise ValueError('A04 NVIDIA restore continuations differ')
        return dict(status='A04_NATIVE_RESTORE_PASS_ENGINEERING_ONLY', cut_identity=asdict(cut),
                    compared_controls=length, trace_sha256=identity(traces[0]), counts=budget.value)
    finally:
        env.close()


def resume_training(spec, evidence):
    """Resume fitting in an existing cloud working directory at a committed update."""
    from ab_a.a04_gate_training import train
    from ab_a.a04_native_pairs import PairBudget

    if spec['mode'] != 'PAIR_COLLECTION_AND_FIT':
        raise ValueError('Training resume requires the exact A04 scientific run')
    if not (evidence/'TRAINING_INPUT.json').is_file():
        raise ValueError('Resume requires the committed training input and optimizer state')
    if read(evidence/'PAIR_LABELS.json')['status'] != 'A04_PAIR_COLLECTION_COMPUTED':
        raise ValueError('Complete paired collection before resuming optimizer updates')
    budget = PairBudget(evidence, spec, resume=True)
    if budget.counts['optimizer_updates'] == 0:
        raise ValueError('No committed training updates are available for resume')
    return train(spec, evidence/'PAIR_LABELS.json', evidence, budget, resume=True)


def worker(spec, evidence, operation='start'):
    if operation == 'resume_training':
        return resume_training(spec, evidence)
    if operation != 'start':
        raise ValueError('Use an explicit A04 start or training resume operation')
    import os
    import sys
    import torch
    import mujoco

    from _shared import native_state as codec
    from _shared.native_policy import FTE6
    from _shared.serving import prepare_history
    from ab_a.a03_baseline_qualification import renderer_environment
    from ab_a.a04_gate_training import train
    from ab_a.a04_native_pairs import PairBudget, run
    from ab_a.native_interface import sha

    if (mujoco.__version__ != '3.3.7' or os.environ.get('MUJOCO_GL') != 'egl'
            or sha(Path(mujoco.__file__).parent/'libmujoco.so.3.3.7') != spec['runtime']['mujoco_library_sha256']
            or sha(Path(spec['env_source'])/'env_gym_ee.py') != spec['runtime']['native_paths']['env']['sha256']
            or spec['device'] != 'cuda:0' or not torch.cuda.is_available()):
        raise ValueError('A04 frozen native CUDA runtime differs')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, spec['env_source'])
    from env_gym_ee import PushT
    from helper import check_xy_pose_match

    def success(env):
        return check_xy_pose_match(env.model, env.data, 'T_sign_anchor', 'T_block_anchor',
                                   pos_tol=.015, yaw_tol_deg=5)[0]

    def environment(*args, **kwargs):
        from OpenGL.GL import GL_RENDERER, GL_VENDOR, glGetString

        env = renderer_environment(PushT, mujoco, spec['render_settings'])(*args, **kwargs)
        env.renderer._gl_context.make_current()
        vendor, renderer = ((glGetString(key) or b'').decode() for key in (GL_VENDOR, GL_RENDERER))
        if 'NVIDIA' not in vendor:
            env.close()
            raise ValueError('A04 qualified NVIDIA EGL renderer is unavailable')
        write_json(evidence/'RENDERER.json', dict(vendor=vendor, renderer=renderer))
        return env

    policies = {}
    for head in sorted({root['head'] for root in spec['roots']}):
        if spec['source_hashes'][str(head)] != spec['head_pins'][f'head_{head}.safetensors']['sha256']:
            raise ValueError('A04 frozen head digest differs')
        policies[head] = FTE6(spec['processors'], spec['heads'], spec['processor_pins'], spec['head_pins'], head, 'cuda:0')
    if spec['mode'] == 'RESTORE_QUALIFICATION':
        result = qualify_restore(spec, evidence, environment, mujoco, codec, policies, prepare_history, success)
    elif spec['mode'] == 'PAIR_COLLECTION_AND_FIT':
        labels = run(spec, evidence, environment, mujoco, codec, policies, prepare_history, success)
        result = dict(status=labels['status'])
        if labels['status'] == 'A04_PAIR_COLLECTION_COMPUTED':
            budget = PairBudget(evidence, spec, resume=True)
            fitted = train(spec, evidence/'PAIR_LABELS.json', evidence, budget)
            result['status'] = fitted['status']
    else:
        raise ValueError('A04 mode differs from the frozen run')
    write_json(evidence/'WORKER_RESULT.json', result)


def cloud_job(spec, source_root):
    working, inputs = Path('/kaggle/working'), Path('/kaggle/input')
    evidence = working/spec['run_id']
    evidence.mkdir()
    started = time.monotonic()
    deadline = started+spec['active_seconds']
    stage = 'setup'
    failure = None

    def timeout(*_):
        raise TimeoutError('A04 cumulative active deadline')

    old = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(spec['active_seconds'])
    try:
        write_json(evidence/'ATTEMPT.json', spec)
        guard(spec, evidence, deadline)
        verify_modules(Path(source_root), spec['modules'])
        with tempfile.TemporaryDirectory(prefix='ab-a-pair-runtime-') as directory:
            python, env, scene_root, teacher_manifest, _ = setup(spec['runtime'], Path(directory))
            library = Path('/usr/local/nvidia/lib64/libEGL_nvidia.so.0')
            if spec['render_vendor'] != 'NVIDIA' or not library.is_file():
                raise ValueError('A04 qualified NVIDIA EGL library is unavailable')
            icd = evidence/'NVIDIA_EGL.json'
            write_json(icd, dict(file_format_version='1.0.0', ICD=dict(library_path=str(library))))
            env['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(icd)
            stage = 'inputs'
            processors, heads = stage_inputs(spec, inputs, evidence, teacher_manifest)
            pins = spec['runtime']['native_paths']
            scene = exact_file(scene_root, pins['scene']['name'], pins['scene']['sha256'])
            env_source = exact_file(scene_root, pins['env']['name'], pins['env']['sha256']).parent
            bound = dict(spec, scene=str(scene), env_source=str(env_source), processors=str(processors),
                         heads=str(heads), deadline_monotonic=deadline-30)
            path = evidence/'WORKER_SPEC.json'
            write_json(path, bound)
            env = {key: value for key, value in env.items() if not key.startswith(('PYTHON', 'KAGGLE'))
                   and key not in {'DOASTRA_GDRIVE_OAUTH_JSON', 'LD_PRELOAD'}}
            bootstrap = ('from pathlib import Path;import sys;sys.path.insert(0,sys.argv[1]);'
                         'from a04_cloud import read,worker;worker(read(Path(sys.argv[2])),Path(sys.argv[3]))')
            stage = 'worker'
            guard(spec, evidence, deadline)
            with (evidence/'WORKER_STDOUT.txt').open('xb') as stdout, (evidence/'WORKER_STDERR.txt').open('xb') as stderr:
                process = subprocess.run([str(python), '-I', '-B', '-c', bootstrap, str(source_root), str(path), str(evidence)],
                    env=env, stdout=stdout, stderr=stderr, timeout=max(1, deadline-time.monotonic()-10))
            write_json(evidence/'WORKER_RETURN.json', dict(returncode=process.returncode))
            if process.returncode:
                raise RuntimeError(f'A04 worker exited {process.returncode}')
    except Exception as error:
        failure = dict(stage=stage, error_type=type(error).__name__, error=str(error)[:1600])
        write_json(evidence/'CLOUD_FAILURE.json', failure)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        result = reconcile(spec, evidence, failure)
        result.update(active_seconds=time.monotonic()-started)
        compact(evidence/RESULT, result)
        archive = archive_evidence(evidence, working, spec['run_id'])
        if len(archive['files']) > MAX_ARCHIVE_MEMBERS:
            raise ValueError('A04 archive member count exceeds the frozen bound')
        compact(working/RESULT, result)
        compact(working/RECEIPT, dict(run_id=spec['run_id'], status='PAIR_ARCHIVED_AWAITING_DRIVE',
            archive=archive, modules=spec['modules'], result_status=result['status'], automatic_replay=False))
    return result


def reconcile(spec, evidence, failure):
    """Keep committed pair rows and explicitly flag any interrupted branch."""
    bound = dict(run_id=spec['run_id'], binding=spec['binding'])
    worker_path = evidence/'WORKER_RESULT.json'
    worker_result = read(worker_path) if worker_path.exists() else {}
    result = dict(**bound, mode=spec['mode'], status=worker_result.get('status', 'A04_INCOMPLETE'),
                  automatic_replay=False, worker=worker_result, cloud_failure=failure)
    budget_path = evidence/'BUDGET.json'
    result['counts'] = read(budget_path) if budget_path.exists() else None
    labels_path, fit_path = evidence/'PAIR_LABELS.json', evidence/'TRAINING_RESULT.json'
    if spec['mode'] == 'PAIR_COLLECTION_AND_FIT':
        saved = read(labels_path) if labels_path.exists() else dict(**bound, status='A04_PAIR_COLLECTION_INCOMPLETE', rows=[])
        if any(saved.get(key) != value for key, value in bound.items()):
            raise ValueError('A04 saved label run differs')
        by_id = {row['slot']['cut_id']: row for row in saved['rows']}
        rows = []
        pending = (result['counts'] or {}).get('pending') or ''
        for slot in spec['slots']:
            row = by_id.get(slot['cut_id'])
            if row is None:
                row = dict(slot=slot, label=None, features=None, cut_identity=None,
                    missing_reasons=['CUT_NOT_RUN'], branches={action: dict(status='NOT_RUN', committed=False,
                        full_success=None, evidence_sha256=None) for action in ('continue', 'replace')})
            if row['slot'] != slot:
                raise ValueError('A04 saved cut order or identity differs')
            for action, branch in row['branches'].items():
                tag = f"{slot['cut_id']}_{action}"
                trace = evidence/f'BRANCH_{tag}.jsonl.gz'
                if branch['status'] == 'NOT_RUN' and (trace.exists() or pending.startswith(tag+':')):
                    branch.update(status='TECHNICAL_UNKNOWN', reason='CLOUD_EXIT_WITHOUT_COMMITTED_BRANCH')
                    row['missing_reasons'].append(f'{action}:TECHNICAL_UNKNOWN')
            rows.append(row)
        result['pair_labels'] = dict(saved, rows=rows)
        result['training'] = read(fit_path) if fit_path.exists() else None
    if failure is not None or (result['counts'] and result['counts']['pending'] is not None):
        result['status'] = 'A04_INCOMPLETE'
    return result
